#!/usr/bin/env python3
"""Measure matched ordinary/soft-core kernels with explicit cost categories.

Run as a module with the arrays extra. Use a separate PYTHONPATH to measure
an installed baseline with exactly the same benchmark program.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter


def provenance():
    import matterweave
    import numpy as np
    runtime=Path(matterweave.__file__).resolve().parent
    cpu=platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu=next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),cpu)
    elif platform.system()=='Darwin':
        cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip()
    return dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
                cpu_model=cpu or 'not reported by operating system',logical_cpus=os.cpu_count(),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
                threads={key:os.environ.get(key) for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS')},
                runtime=str(runtime),module_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(runtime.glob('*.py'))})


def serialize(frame):
    # Explicit output workload: a full position/velocity/force JSON record.
    return json.dumps(dict(step=frame.step,positions=frame.positions.tolist(),
                          velocities=frame.velocities.tolist(),forces=frame.forces.tolist(),
                          potential=frame.potential_energy,pressure=frame.pressure_tensor))


def measure(pair,positions,velocities,box,args):
    from matterweave import State,Cell,evaluate
    from matterweave.array_md import periodic_md
    from matterweave.native import split_potentials
    kwargs=split_potentials([pair])
    state=State(tuple(range(len(positions))),(1.,)*len(positions),tuple(map(tuple,positions)),tuple(map(tuple,velocities)),Cell(box))
    def trajectory(pressure):
        return periodic_md(positions,velocities,box,**kwargs,dt=args.dt,steps=args.steps,pressure=pressure)
    # Warm up imports and dispatch before measuring repeated initialization.
    warm=trajectory(True);next(warm);next(warm);warm.close()
    trials=[]
    for repeat in range(args.repeats):
        row={}
        for pressure in ((False,True) if repeat%2==0 else (True,False)):
            label='pressure' if pressure else 'forces'
            start=perf_counter()
            for _ in range(args.force_calls):evaluate(state,[pair],virial=pressure)
            row['reference_'+label+'_seconds_per_call']=(perf_counter()-start)/args.force_calls
        modes=[(False,False,'integration'),(True,False,'integration_pressure'),(True,True,'integration_pressure_output')]
        if repeat%2:modes.reverse()
        for pressure,output,label in modes:
            frames=trajectory(pressure);start=perf_counter();first=next(frames)
            row[label+'_initialization_seconds']=perf_counter()-start
            start=perf_counter();count=0;size=0
            for frame in frames:
                if output:size+=len(serialize(frame).encode('utf-8'))
                count+=1
            row[label+'_seconds']=perf_counter()-start
            assert count==args.steps
            if output:row['serialized_bytes']=size
        start=perf_counter()
        for _ in range(args.steps):serialize(first)
        row['serialization_only_seconds']=perf_counter()-start
        trials.append(row)
    return dict(trials=trials,medians={key:median(row[key] for row in trials) for key in trials[0]})


def main():
    import numpy as np
    from matterweave import LennardJones,SoftCoreLennardJones,CharmmLennardJones,SoftCoreCharmmLennardJones
    from matterweave.array_md import periodic_md
    from matterweave.native import split_potentials
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--sides',type=int,nargs='+',default=[4,6,8])
    parser.add_argument('--steps',type=int,default=12)
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--force-calls',type=int,default=3)
    parser.add_argument('--dt',type=float,default=.0002)
    args=parser.parse_args()
    if min([args.steps,args.repeats,args.force_calls,*args.sides])<1:parser.error('counts must be positive')
    if min(args.sides)<4:parser.error('side must be at least four for the periodic cutoff')
    if hasattr(os,'sched_getaffinity'):
        try:os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
        except OSError:pass
    args.out.mkdir(parents=True,exist_ok=True)
    report=dict(environment=provenance(),settings=dict(sides=args.sides,steps=args.steps,repeats=args.repeats,force_calls=args.force_calls,dt=args.dt,seed=42,spacing=1.3),
                interpretation='Wall times; reference evaluation rebuilds neighbors. Integration uses the array engine. Pressure and output totals are measured separately; differences are noisy increments, not isolated kernel times. Trial ranges are not confidence intervals. Output is JSON encoding in memory, excluding filesystem latency.',cases=[])
    for side in args.sides:
        positions=np.indices((side,)*3).reshape(3,-1).T*1.3
        velocities=np.random.default_rng(42).normal(0,.05,positions.shape);box=(1.3*side,)*3
        pairs=[('lj',LennardJones(.2,1.1,2.5,skin=.05),SoftCoreLennardJones(.2,1.1,1.,cutoff=2.5,cutoff_mode='energy_shift')),
               ('charmm',CharmmLennardJones(((1,1,.2,1.1,.2,1.1),),inner=1.8,cutoff=2.5,skin=.05),SoftCoreCharmmLennardJones(.2,1.1,1.,inner=1.8,cutoff=2.5))]
        for family,ordinary,softcore in pairs:
            # Validate the actual trajectories before reporting their throughput.
            streams=[periodic_md(positions,velocities,box,**split_potentials([p]),dt=args.dt,steps=args.steps,pressure=True) for p in (ordinary,softcore)]
            errors=dict(positions=0.,velocities=0.,forces=0.,energy=0.,pressure=0.)
            for first,last in zip(*streams):
                for field in ('positions','velocities','forces'):
                    errors[field]=max(errors[field],float(np.max(abs(getattr(first,field)-getattr(last,field)))))
                errors['energy']=max(errors['energy'],abs(first.potential_energy-last.potential_energy))
                errors['pressure']=max(errors['pressure'],float(np.max(abs(np.asarray(first.pressure_tensor)-last.pressure_tensor))))
            assert max(errors.values())<2e-10,errors
            row=dict(family=family,particles=side**3,maximum_absolute_errors=errors)
            for name,pair in (('ordinary',ordinary),('softcore',softcore)):
                row[name]=measure(pair,positions,velocities,box,args)
            report['cases'].append(row)
            (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
            print(json.dumps(dict(family=family,particles=side**3,softcore_pressure_steps_per_second=args.steps/row['softcore']['medians']['integration_pressure_seconds'])),flush=True)


if __name__=='__main__':main()

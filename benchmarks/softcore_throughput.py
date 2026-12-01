#!/usr/bin/env python3
"""Interleaved reference/NumPy timings on a sampled idle CPU.

Run after other local validation jobs finish. Each integration batch replays
the same initial configuration, so duration calibration does not change the
physical segment being compared. JSON output stays in memory.
"""

import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter,process_time,sleep

from benchmarks.reference_throughput import provenance,serialize


def idle_cpu(allow_unmeasured=False):
    path=Path('/proc/stat')
    if not path.is_file() or not hasattr(os,'sched_getaffinity'):
        if not allow_unmeasured:raise ValueError('idle CPU measurement is unavailable; use --allow-unmeasured-idle to record this limitation')
        return dict(measured=False,selected_cpu=None)
    def read():
        result={}
        for line in path.read_text().splitlines():
            fields=line.split()
            if fields and fields[0].startswith('cpu') and fields[0][3:].isdigit():
                values=list(map(int,fields[1:9]));result[int(fields[0][3:])]=(sum(values),values[3]+values[4])
        return result
    first=read();sleep(.5);last=read();busy={}
    for cpu in os.sched_getaffinity(0):
        total=last[cpu][0]-first[cpu][0];idle=last[cpu][1]-first[cpu][1]
        busy[cpu]=100*(1-idle/total) if total else 100.
    selected=min(busy,key=busy.get)
    if busy[selected]>10:raise ValueError('no sufficiently idle CPU: least background utilization is %.1f percent'%busy[selected])
    os.sched_setaffinity(0,{selected})
    return dict(measured=True,interval_seconds=.5,selected_cpu=selected,background_busy_percent=busy[selected],all_allowed_cpu_busy_percent=busy)


def force_trial(state,pair,pressure,seconds):
    from matterweave import evaluate
    count=0;start=perf_counter();cpu=process_time()
    while count<3 or perf_counter()-start<seconds:
        evaluate(state,[pair],virial=pressure);count+=1
    elapsed=perf_counter()-start
    return dict(seconds=elapsed,process_cpu_seconds=process_time()-cpu,calls=count,rate=count/elapsed)


def integration_trial(positions,velocities,box,pair,args,output=False):
    from matterweave.array_md import periodic_md
    from matterweave.native import split_potentials
    elapsed=0.;cpu_elapsed=0.;steps=0;initialization=0.;batches=0;size=0
    while elapsed<args.seconds or not batches:
        frames=periodic_md(positions,velocities,box,**split_potentials([pair]),dt=.0002,steps=args.batch_steps,pressure=True)
        start=perf_counter();first=next(frames);initialization+=perf_counter()-start
        start=perf_counter();cpu=process_time()
        for frame in frames:
            if output:size+=len(serialize(frame).encode('utf-8'))
            steps+=1
        elapsed+=perf_counter()-start;cpu_elapsed+=process_time()-cpu;batches+=1
    result=dict(seconds=elapsed,process_cpu_seconds=cpu_elapsed,steps=steps,rate=steps/elapsed,batches=batches,
                initialization_seconds_per_batch=initialization/batches,serialized_bytes=size)
    if output:
        count=0;start=perf_counter()
        while perf_counter()-start<args.seconds or not count:serialize(first);count+=1
        result['serialization_only_seconds_per_frame']=(perf_counter()-start)/count
    return result


def validate(state,reference,accelerated,large):
    import numpy as np
    from math import fsum,hypot
    from matterweave import evaluate
    result=evaluate(state,[accelerated],virial=True)
    if not large:
        baseline=evaluate(state,[reference],virial=True)
        errors=dict(energy=abs(result.energy-baseline.energy),forces=float(np.max(abs(np.asarray(result.forces)-baseline.forces))),virial=float(np.max(abs(np.asarray(result.virial)-baseline.virial))))
        for name,error in errors.items():
            scale=abs(baseline.energy) if name=='energy' else float(np.max(abs(np.asarray(getattr(baseline,name)))))
            if error>2e-10+3e-12*scale:raise AssertionError((name,error,scale))
        return dict(scope='full reference energy, forces and virial',errors=errors)
    # Larger controls avoid a long full rational evaluation. Three selected
    # owners independently sum every neighbor's reference radial force.
    maximum=0.
    for owner in (0,len(state.ids)//2,len(state.ids)-1):
        terms=[[],[],[]]
        edge,edge_force=reference.radial(reference.cutoff)
        for partner in range(len(state.ids)):
            if partner==owner:continue
            delta=state.displacement(owner,partner);distance=hypot(*delta)
            if distance>=reference.cutoff:continue
            _,radial=reference.radial(distance)
            if reference.cutoff_mode=='force_shift':radial-=edge_force
            for axis in range(3):terms[axis].append(radial*delta[axis]/distance)
        expected=np.asarray([fsum(values) for values in terms])
        maximum=max(maximum,float(np.max(abs(expected-result.forces[owner]))))
    if maximum>2e-10:raise AssertionError(('large-system selected-owner forces',maximum))
    return dict(scope='three owners, all their reference radial neighbors; no full reference throughput',maximum_force_error=maximum)


def main():
    import numpy as np
    from matterweave import Cell,LennardJones,NumpySoftCoreLennardJones,SoftCoreLennardJones,State,evaluate
    from matterweave.array_md import periodic_md
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--seconds',type=float,default=.5);parser.add_argument('--repeats',type=int,default=7)
    parser.add_argument('--batch-steps',type=int,default=12)
    parser.add_argument('--sides',type=int,nargs='+',default=[4,6,8])
    parser.add_argument('--large-sides',type=int,nargs='*',default=[12,16])
    parser.add_argument('--activations',type=float,nargs='+',default=[.25,.7,1.])
    parser.add_argument('--allow-unmeasured-idle',action='store_true');args=parser.parse_args()
    if args.smoke:args.seconds=.01;args.repeats=2;args.batch_steps=2;args.sides=[4];args.large_sides=[];args.activations=[.7]
    if args.seconds<=0 or min(args.repeats,args.batch_steps,*args.sides,*args.large_sides)<1:parser.error('timing durations and counts must be positive')
    if min([*args.sides,*args.large_sides])<4:parser.error('sides must be at least four for the cutoff')
    args.out.mkdir(parents=True,exist_ok=True);quiet=idle_cpu(args.allow_unmeasured_idle)
    report=dict(environment=provenance(),idle_probe=quiet,started_utc=datetime.now(timezone.utc).isoformat(),
                program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                settings=dict(seconds=args.seconds,repeats=args.repeats,batch_steps=args.batch_steps,sides=args.sides,
                              large_sides=args.large_sides,activations=args.activations,order_seed=20261201,
                              input_seed=42,spacing=1.3,position_jitter=.03,dt=.0002,smoke=args.smoke),
                interpretation='Interleaved paired trials; medians and trial ranges, not confidence intervals. Fixed-state force calls use the same coordinates. Integration replays identical fixed-length batches to meet a minimum timed duration; initialization is excluded and separately recorded. Output encodes JSON in memory, excluding disk latency. Larger systems have NumPy-only timings and selected-owner force controls. The operator must finish other local validation jobs before this run; the idle probe does not prove the entire host is idle.',cases=[])
    report['environment']['load_average_start']=list(os.getloadavg()) if hasattr(os,'getloadavg') else None
    selected=quiet.get('selected_cpu')
    if selected is not None:
        frequency=Path('/sys/devices/system/cpu')/('cpu'+str(selected))/'cpufreq'
        report['environment']['cpu_frequency']={name:(frequency/name).read_text().strip() for name in ('scaling_governor','scaling_min_freq','scaling_max_freq','scaling_cur_freq') if (frequency/name).is_file()}
    order_rng=Random(20261201)
    for side in [*args.sides,*args.large_sides]:
        n=side**3;rng=np.random.default_rng(42)
        positions=np.indices((side,)*3).reshape(3,-1).T*1.3+rng.uniform(-.03,.03,(n,3))
        velocities=rng.normal(0,.05,positions.shape);box=(1.3*side,)*3
        state=State(range(n),(1.,)*n,positions,velocities,Cell(box));large=side in args.large_sides
        for activation in args.activations:
            reference=SoftCoreLennardJones(.2,1.1,activation,cutoff=2.5,cutoff_mode='energy_shift')
            accelerated=NumpySoftCoreLennardJones(.2,1.1,activation,cutoff=2.5,cutoff_mode='energy_shift')
            validation=validate(state,reference,accelerated,large)
            variants={'numpy':accelerated} if large else {'reference':reference,'numpy':accelerated}
            for pair in variants.values():
                evaluate(state,[pair],virial=True)
                warm=periodic_md(positions,velocities,box,potentials=[pair],steps=1,dt=.0002,pressure=True);list(warm)
            for operation,pressure in (('force',False),('force',True),('integration',True),('output',True)):
                available=dict(variants)
                if operation=='integration' and activation==1.:
                    available['ordinary_array']=LennardJones(.2,1.1,2.5,skin=.05)
                trials=[]
                for repeat in range(args.repeats):
                    order=list(available) if operation!='output' else ['numpy'];order_rng.shuffle(order)
                    trial=dict(order=order)
                    for name in order:
                        if operation=='force':value=force_trial(state,available[name],pressure,args.seconds)
                        else:value=integration_trial(positions,velocities,box,available[name],args,output=operation=='output')
                        trial[name]=value
                    trials.append(trial)
                names=['numpy'] if operation=='output' else list(available)
                summary={name:dict(rate=median(t[name]['rate'] for t in trials),minimum=min(t[name]['rate'] for t in trials),maximum=max(t[name]['rate'] for t in trials)) for name in names}
                if 'reference' in names:summary['paired_speedup']=median(t['numpy']['rate']/t['reference']['rate'] for t in trials)
                case=dict(particles=n,activation=activation,operation=operation,pressure=pressure,
                          validation=validation,trials=trials,summary=summary)
                report['cases'].append(case)
                (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
                print(json.dumps(dict(particles=n,activation=activation,operation=operation,pressure=pressure,summary=summary)),flush=True)
    report['completed_utc']=datetime.now(timezone.utc).isoformat()
    (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()

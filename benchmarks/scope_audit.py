#!/usr/bin/env python3
"""Audit shipped examples, public exports, MBAR convergence, dimensional cell work and matched limits.

Run from the source checkout with the arrays extra for all example checks.
Optional performance measurements compare
ordinary and activation-one soft-core LJ laws at matched shifted energies.
This tool records findings without modifying production implementations.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import re
from statistics import median
from time import perf_counter


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def inventory(root):
    import matterweave as m
    from matterweave.native import STYLES
    from matterweave.runfile import read_run
    examples=[]
    for path in sorted((root/'examples').glob('*.json')):
        try:read_run(path);examples.append(dict(path=str(path.relative_to(root)),ok=True))
        except Exception as exc:examples.append(dict(path=str(path.relative_to(root)),ok=False,error=type(exc).__name__+': '+str(exc)))
    broken=[];documents=[root/'README.md',*sorted((root/'docs').glob('*.md'))]
    for path in documents:
        source=path.read_text();clean=re.sub(r'```.*?```','',source,flags=re.S);clean=re.sub(r'`[^`]*`','',clean)
        for target in re.findall(r'\]\(([^\s)]+)\)',clean):
            if '://' in target or target.startswith(('#','mailto:')):continue
            local=target.split('#')[0]
            if local and not (path.parent/local).exists():broken.append(dict(path=str(path.relative_to(root)),target=target))
    return dict(modules=len(list((root/'matterweave').glob('*.py'))),styles=len(STYLES),exports=len(m.__all__),missing_exports=[name for name in m.__all__ if not hasattr(m,name)],duplicate_exports=[name for name,n in Counter(m.__all__).items() if n>1],registry_classes_not_exported=sorted(set(cls.__name__ for cls in STYLES.values())-set(m.__all__)),examples=len(examples),example_passed=sum(row['ok'] for row in examples),example_failures=[row for row in examples if not row['ok']],documents=len(documents),broken_local_links=broken)


def mbar_cases():
    from matterweave import multistate_free_energy,bennett_free_energy
    records=[]
    for first,last in ((1000.,-800.),(10.,-2.)):
        matrix=((0.,0.),(first,last));result=multistate_free_energy(matrix,(1,1));expected=(first+last)/2;bar=bennett_free_energy((first,),(-last,),1.)
        records.append(dict(matrix=matrix,counts=(1,1),mbar=result.reduced_free_energies[1],analytic=expected,bar=bar,absolute_error=abs(result.reduced_free_energies[1]-expected),iterations=result.iterations,update_residual=result.residual,tolerance=1e-10))
    return records


def virial_cases():
    from dataclasses import replace
    from decimal import Decimal,localcontext
    from fractions import Fraction as Q
    from matterweave import (SoftCoreLennardJones,SoftCoreClass2LennardJones,
        SoftCoreCharmmLennardJones,SoftCoreCoulomb,SoftCoreEwaldReal,
        SoftCoreMorse,GapsysLennardJones,GapsysClass2LennardJones,
        GapsysCoulomb,RadialMixture,PeriodicImages,State,Cell,evaluate,pressure_tensor)
    from matterweave.native import potential_spec
    r=1e150;sigma=1e100;q3=(Q(sigma)/Q(r))**3;six=q3*q3;w12=float(24*(2*six*six-six));w9=float(18*(q3**3-six))
    cases=[(SoftCoreLennardJones(1.,sigma,1.,cutoff=1.5*r),r,w12),
        (SoftCoreClass2LennardJones(1.,sigma,1.,cutoff=1.5*r),r,w9),
        (SoftCoreCharmmLennardJones(1.,sigma,1.,inner=1.1*r,cutoff=1.5*r),r,w12),
        (GapsysLennardJones(epsilon=1.,sigma=sigma,activation=0.,cutoff=1.5*r),r,w12),
        (GapsysClass2LennardJones(epsilon=1.,sigma=sigma,activation=0.,cutoff=1.5*r),r,w9)]
    r=1e200;cases.extend(((SoftCoreCoulomb(1.,cutoff=1.5*r),r,float(1/Q(r))),
        (SoftCoreEwaldReal(1.,screening=0.,cutoff=1.5*r),r,float(1/Q(r))),
        (GapsysCoulomb(0.,cutoff=1.5*r),r,float(1/Q(r)))))
    p=SoftCoreMorse(depth=1e-200,alpha=1e-200,length=0.,activation=1.,cutoff=1.5*r)
    with localcontext() as ctx:
        ctx.prec=120;x=Decimal(p.alpha)*Decimal(r);t=(-x).exp();work=float(2*Decimal(p.depth)*x*t*(t-1))
    cases.append((p,r,work));leaf,distance,expected=cases[0];cases.extend(((RadialMixture(((1,1,leaf),)),distance,expected),(PeriodicImages(leaf),distance,expected)))
    records=[]
    for p,r,expected in cases:
        s=State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((4*r,1e-100,1e-100),periodic=(False,)*3),charges=(1.,1.));a=evaluate(s,[p],virial=True);h=1e-4;energies=[]
        for sign in (-1,1):
            factor=1+sign*h;cell=Cell((s.cell.lengths[0]*factor,*s.cell.lengths[1:]),periodic=(False,)*3);current=replace(s,positions=((0.,0.,0.),(r*factor,0.,0.)),cell=cell);energies.append(evaluate(current,[p]).energy)
        finite_difference=-(energies[1]-energies[0])/(2*h)
        records.append(dict(model=potential_spec(p),distance=r,energy=a.energy,force=a.forces[1][0],virial=a.virial[0],expected_xx_virial=expected,affine_energy_difference=finite_difference,affine_relative_error=abs(finite_difference/expected-1),pxx=pressure_tensor(s,a).xx,expected_pxx=expected/s.cell.volume,finite_cell_work_lost=a.virial[0]==0. and expected!=0.))
    return records


def performance(out,*,steps=3,repeats=3):
    import os
    import numpy as np
    from matterweave import LennardJones,SoftCoreLennardJones,CharmmLennardJones,SoftCoreCharmmLennardJones
    from matterweave.array_md import periodic_md
    from matterweave.native import split_potentials
    if hasattr(os,'sched_getaffinity'):
        try:os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
        except OSError:pass
    environment=dict(python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,openblas_threads=os.environ.get('OPENBLAS_NUM_THREADS'),omp_threads=os.environ.get('OMP_NUM_THREADS'),steps=steps,repeats=repeats,dt=.0002,pressure=True,initialization_excluded=True,scope='single-host measurements; matched activation-one limits; no LAMMPS throughput comparison')
    records=[]
    for side in (4,6,8):
        positions=np.indices((side,)*3).reshape(3,-1).T*1.3;velocities=np.random.default_rng(42).normal(0,.05,positions.shape);box=(1.3*side,)*3
        pairs=(('lj',LennardJones(.2,1.1,2.5,skin=.05),SoftCoreLennardJones(.2,1.1,1.,cutoff=2.5,cutoff_mode='energy_shift')),('charmm',CharmmLennardJones(((1,1,.2,1.1,.2,1.1),),inner=1.8,cutoff=2.5,skin=.05),SoftCoreCharmmLennardJones(.2,1.1,1.,inner=1.8,cutoff=2.5)))
        for label,ordinary,soft in pairs:
            trials={'ordinary':[],'softcore':[]};sample={}
            for repeat in range(repeats):
                order=(('ordinary',ordinary),('softcore',soft)) if repeat%2==0 else (('softcore',soft),('ordinary',ordinary))
                for name,pair in order:
                    frames=periodic_md(positions,velocities,box,**split_potentials([pair]),dt=.0002,steps=steps,pressure=True);next(frames);start=perf_counter();values=list(frames);elapsed=perf_counter()-start;trials[name].append(elapsed)
                    if repeat==0:sample[name]=values
            errors=dict(position=0.,velocity=0.,force=0.,energy=0.,pressure=0.)
            for a,b in zip(sample['ordinary'],sample['softcore']):
                errors['position']=max(errors['position'],float(np.max(abs(a.positions-b.positions))));errors['velocity']=max(errors['velocity'],float(np.max(abs(a.velocities-b.velocities))));errors['force']=max(errors['force'],float(np.max(abs(a.forces-b.forces))));errors['energy']=max(errors['energy'],abs(a.potential_energy-b.potential_energy));errors['pressure']=max(errors['pressure'],float(np.max(abs(np.asarray(a.pressure_tensor)-b.pressure_tensor))))
            if max(errors.values())>2e-10:raise AssertionError(('matched activation-one limit',label,side,errors))
            record=dict(family=label,particles=side**3,trials_seconds=trials,ordinary_steps_per_second=steps/median(trials['ordinary']),softcore_steps_per_second=steps/median(trials['softcore']),softcore_time_ratio=median(trials['softcore'])/median(trials['ordinary']),maximum_absolute_errors=errors);records.append(record);write(out/'performance.json',dict(environment=environment,cases=records));print(json.dumps(record),flush=True)
    return dict(environment=environment,cases=records)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True,type=Path);parser.add_argument('--performance',action='store_true');parser.add_argument('--steps',type=int,default=3);parser.add_argument('--repeats',type=int,default=3);args=parser.parse_args()
    if args.steps<1 or args.repeats<1:parser.error('steps and repeats must be positive')
    root=Path(__file__).resolve().parents[1];args.out.mkdir(parents=True,exist_ok=True);record=dict(python=platform.python_version(),inventory=inventory(root),mbar=mbar_cases(),virial=virial_cases(),module_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((root/'matterweave').glob('*.py'))});write(args.out/'audit.json',record)
    if args.performance:performance(args.out,steps=args.steps,repeats=args.repeats)
    print(json.dumps(dict(examples_passed=record['inventory']['example_passed'],mbar_errors=[row['absolute_error'] for row in record['mbar']],lost_virial_cases=sum(row['finite_cell_work_lost'] for row in record['virial']))),flush=True)


if __name__=='__main__':main()

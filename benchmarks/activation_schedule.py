"""Actual adapt/fep activation paths, held-update trajectories and physical restart."""

import argparse
from dataclasses import replace
from fractions import Fraction
import hashlib
from itertools import combinations_with_replacement,product
import json
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import ActivationSchedule,RadialMixture,Cell
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from benchmarks.cell_deformation import native_controls
from tests.test_berendsen_pressure import system
from tests.test_activation_schedule import models,POINTS


def configuration(p,first='*',second='*'):
    name=type(p).__name__;end=f'{p.cutoff:.17g}';extra=[]
    if name in ('SoftCoreLennardJones','SoftCoreClass2LennardJones'):
        style='lj/cut/soft' if name=='SoftCoreLennardJones' else 'lj/class2/soft';settings=f'{p.exponent:.17g} {p.softness:.17g} {end}';coeff=f'{p.epsilon:.17g} {p.sigma:.17g} {p.activation:.17g}'
    elif name=='SoftCoreCharmmLennardJones':
        style='lj/charmm/coul/long/soft';settings=f'{p.exponent:.17g} {p.softness:.17g} 2 {p.inner:.17g} {end} {end}';coeff=f'{p.epsilon:.17g} {p.sigma:.17g} {p.activation:.17g}';extra=['kspace_style zero 1e-13','kspace_modify gewald .8']
    elif name in ('SoftCoreCoulomb','SoftCoreEwaldReal'):
        style='coul/cut/soft' if name=='SoftCoreCoulomb' else 'coul/long/soft';settings=f'{p.exponent:.17g} {p.softness:.17g} {end}';coeff=f'{p.activation:.17g}';extra=[] if name=='SoftCoreCoulomb' else ['kspace_style zero 1e-13',f'kspace_modify gewald {p.screening:.17g}']
    elif name=='GapsysCoulomb':style='coul/cut/soft/gapsys';settings=f'{p.radius_scale:.17g} {p.charge_scale:.17g} {end}';coeff=f'{p.activation:.17g}'
    elif name=='SoftCoreMorse':style='morse/soft';settings=f'{p.exponent} {p.transition_activation:.17g} {end}';coeff=f'{p.depth:.17g} {p.alpha:.17g} {p.length:.17g} {p.activation:.17g}'
    else:style='lj/cut/soft/gapsys' if name=='GapsysLennardJones' else 'lj/class2/soft/gapsys';settings=f'{p.smoothing:.17g} {end}';coeff=f'{p.epsilon:.17g} {p.sigma:.17g} {p.activation:.17g}'
    return style,'pair_style '+style+' '+settings,f'pair_coeff {first} {second} '+coeff,extra


def expression(points):
    pieces=[]
    for (first,left),(last,right) in zip(points,points[1:]):pieces.append(f'(step>={first})*(step<{last})*({left:.17g}+({right:.17g}-{left:.17g})*(step-{first})/{last-first})')
    pieces.append(f'(step>={points[-1][0]})*{points[-1][1]:.17g}');return '+'.join(pieces)


def compare(args,name,p,points,*,tilted=False,every=1,after=False,typed=False,split=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(system(),types=(1,2,3,4),charges=(.3,-.2,.1,-.4) if getattr(p,'uses_charges',False) else (0.,)*4,cell=Cell((8.,9.,10.),(.6,-.3,.4) if tilted else (0.,)*3));write_data(root/'system.data',s,{});style,settings,coeff,extra=configuration(p);coefficients=[coeff];base=p
    if typed:
        pairs=[];coefficients=[]
        for a,b in combinations_with_replacement(range(1,5),2):
            change=dict(epsilon=p.epsilon*(1+.1*(a+b)),sigma=p.sigma*(1+.02*(a+b))) if hasattr(p,'epsilon') else dict(depth=p.depth*(1+.1*(a+b))) if hasattr(p,'depth') else {};child=replace(p,**change);pairs.append((a,b,child));coefficients.append(configuration(child,a,b)[2])
        base=RadialMixture(tuple(pairs))
    path=ActivationSchedule(base,points,every,after);commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data',settings,*coefficients,*extra,'variable activation equal "'+expression(points)+'"',f'fix path all adapt/fep {every} pair {style} lambda * * v_activation after '+('yes' if after else 'no'),'neighbor .1 nsq','fix motion all nve','timestep .001','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz v_activation','thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g']+(['run 5','run 7'] if split else ['run 12']);thermo=run_source(args,root,commands,11);raw=dump_rows(root/'owners.dump',4);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[path],dt=.001,steps=12,pressure=True));maximum=np.zeros(6)
    if not split and (len(thermo)!=len(frames) or len(raw)!=len(frames)):raise AssertionError('adapt/fep source frame count')
    if split:
        source=[row for row in thermo if row[0]==5];native=frames[5]
        if len(source)!=2 or abs(source[0][1]-native.potential_energy)>1e-12 or abs(source[1][1]-source[0][1])<1e-5:raise AssertionError('source setup must resample off-grid activation')
    else:
        for f,row,a in zip(frames,thermo,raw):maximum=np.maximum(maximum,(np.max(abs(a[:,1:4]-f.positions)),np.max(abs(a[:,4:7]-f.velocities)),np.max(abs(a[:,7:10]-f.forces)),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.asarray(f.pressure_tensor)-row[4:10]))))
        if max(maximum)>3e-7:raise AssertionError(('adapt/fep path',name,maximum))
        continuation(root/'phase.npz',frames,mid=5)
    (root/'source.json').write_text(json.dumps(dict(thermo=thermo,owners=[v.tolist() for v in raw]),indent=2)+'\n');(root/'native.json').write_text(json.dumps([dict(step=f.step,positions=f.positions.tolist(),velocities=f.velocities.tolist(),forces=f.forces.tolist(),energy=f.potential_energy,kinetic=f.kinetic_energy,pressure=f.pressure_tensor,activation=path.activation_at(f.step)) for f in frames],indent=2)+'\n');(root/'model.json').write_text(json.dumps(potential_spec(path),indent=2)+'\n');record=dict(case=name,kernel=type(p).__name__,tilted=tilted,every=every,after=after,typed=typed,source_setup_audit=split,source_frames=len(thermo),exact_checkpoint=not split,**dict(zip(('position_error','velocity_error','force_error','energy_error','kinetic_error','pressure_error'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(179);records=[]
    for i in range(96):
        first=rng.uniform(0,1);last=rng.uniform(0,1);stop=rng.randrange(1,2**63);step=rng.randrange(stop);every=rng.randrange(1,200);p=ActivationSchedule(models()[0],((0,first),(stop,last)),every);sample=step//every*every;expected=float(((stop-sample)*Fraction(first)+sample*Fraction(last))/stop)
        if p.activation_at(step)!=expected:raise AssertionError('exact rational activation interpolation')
        records.append(dict(case=i,stop=stop,step=step,every=every,activation=expected,exact=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[];paths=(POINTS,((0,0.),(12,1.)))
    for i,(p,tilted,every,after,points) in enumerate(product(models(),(False,True),(0,1,3),(False,True),paths)):source.append(compare(args,'source-'+str(i),p,points,tilted=tilted,every=every,after=after))
    for i,(p,tilted) in enumerate(product(models(),(False,True))):source.append(compare(args,'typed-'+str(i),p,POINTS,tilted=tilted,every=3,after=True,typed=True))
    audits=[compare(args,'setup-audit',models()[0],POINTS,every=3,split=True)];native=[]
    for after in (False,True):
        out=args.out;args.out=out/('native-after-'+str(after));args.out.mkdir();native.extend(native_controls(args,control=ActivationSchedule(models()[0],POINTS,every=3,after=after)));args.out=out
    result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,audits=audits,independent=independent(),native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(v['source_frames'] for v in source),independent_controls=len(result['independent']),native_controls=len(native))),flush=True)


if __name__=='__main__':main()

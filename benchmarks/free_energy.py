"""Source compute-fep observations, immutable trajectories and analytic partition sums."""

import argparse
from dataclasses import replace,asdict
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import Cell,State,SoftCoreLennardJones,SoftCoreCoulomb,SoftCoreMorse,energy_perturbation,free_energy_difference
from matterweave.array_md import periodic_md
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from tests.test_berendsen_pressure import system


def source_control(args,name,s,kind,delta,temperature,weighted,shift):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s,{})
    common=dict(cutoff=3.5,cutoff_mode=shift)
    if kind=='lj':
        p=SoftCoreLennardJones(.2,1.1,.3,**common);q=replace(p,activation=p.activation+delta);style='lj/cut/soft 2 .5 3.5';coefficient='.2 1.1 .3';perturb='pair lj/cut/soft lambda * * v_change';charges=None
    elif kind=='morse':
        p=SoftCoreMorse(.2,1.3,1.1,.3,**common);q=replace(p,alpha=p.alpha+delta);style='morse/soft 4 .9 3.5';coefficient='.2 1.3 1.1 .3';perturb='pair morse/soft alpha * * v_change';charges=None
    else:
        p=SoftCoreCoulomb(activation=.3,softness=.5,**common);q=p;style='coul/cut/soft 2 .5 3.5';coefficient='.3';perturb='atom charge 2 v_change';charges=tuple(value+delta if i==1 else value for i,value in enumerate(s.charges))
    commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style '+style,'pair_coeff * * '+coefficient,'neighbor .1 nsq']+(['pair_modify shift yes'] if shift=='energy_shift' else [])+[f'variable change equal {delta:.17g}',f'compute difference all fep {temperature:.17g} {perturb} volume '+('yes' if weighted else 'no'),'fix motion all nve','timestep .002','thermo_style custom step pe c_difference[1] c_difference[2] c_difference[3]','thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 4'];thermo=run_source(args,root,commands,5);raw=dump_rows(root/'owners.dump',4);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[p],dt=.002,steps=4,pressure=True));records=[];errors=np.zeros(5)
    if len(thermo)!=5 or len(raw)!=5:raise AssertionError('source FEP frame count')
    for f,row,owners in zip(frames,thermo,raw):
        state=replace(s,positions=tuple(map(tuple,f.positions)),velocities=tuple(map(tuple,f.velocities)));before=repr(state);observation=energy_perturbation(state,[p],[q],temperature,volume_weighted=weighted,perturbed_charges=charges);assert repr(state)==before;expected=(observation.delta_energy,observation.boltzmann_factor,observation.volume);relative=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(expected,row[2:]));errors=np.maximum(errors,(np.max(abs(owners[:,1:4]-f.positions)),np.max(abs(owners[:,4:7]-f.velocities)),np.max(abs(owners[:,7:10]-f.forces)),abs(f.potential_energy-row[1]),relative));records.append(asdict(observation))
    if max(errors)>8e-12:raise AssertionError(('source FEP mismatch',name,errors))
    continuation(root/'phase.npz',frames,mid=2);(root/'observations.json').write_text(json.dumps(records,indent=2)+'\n');record=dict(case=name,kind=kind,delta=delta,temperature=temperature,volume_weighted=weighted,cutoff_mode=shift,cell_lengths=s.cell.lengths,cell_tilts=s.cell.tilts,source_frames=5,position_error=float(errors[0]),velocity_error=float(errors[1]),force_error=float(errors[2]),energy_error=float(errors[3]),relative_observation_error=float(errors[4]),exact_checkpoint=True);print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(171);records=[]
    for i in range(96):
        first=tuple(rng.uniform(-3.,3.) for _ in range(4));second=tuple(rng.uniform(-3.,3.) for _ in range(4));temperature=rng.uniform(.1,3.)
        with localcontext() as ctx:
            ctx.prec=150;D=Decimal;t=D(temperature);weights=tuple(float((-D(value)/t).exp()) for value in first);deltas=tuple(b-a for a,b in zip(first,second));partition=sum(D(w)*(-D(d)/t).exp() for w,d in zip(weights,deltas))/sum(map(D,weights));expected=float(-t*partition.ln())
        actual=free_energy_difference(deltas,temperature,weights=weights);error=abs(actual-expected)
        if error>2e-15:raise AssertionError(('independent partition sum',i,error))
        records.append(dict(reference=first,perturbed=second,temperature=temperature,expected=expected,actual=actual,error=error))
    return records


def audits(args):
    records=[]
    for name,volume in (('volume-underflow',True),('common-background',False)):
        root=args.out/name;root.mkdir(exist_ok=True)
        if volume:
            s=State((0,1),(1.,1.),((0.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2,Cell((1e100,)*3));first=[SoftCoreMorse(1000.,0.,1.,1.,cutoff=3.5)];second=[];styles=['pair_style morse/soft 4 .9 3.5','pair_coeff * * 1000 0 1 1'];perturb='pair morse/soft d0 * * v_change';delta=-1000.
        else:
            s=replace(system(),types=(1,)*4,masses=(1.,)*4);p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5);constant=SoftCoreMorse(1e300,0.,1.,1.,cutoff=3.5);first=[constant,p];second=[constant,replace(p,activation=.4)];styles=['pair_style hybrid/overlay morse/soft 4 .9 3.5 lj/cut/soft 2 .5 3.5','pair_coeff * * morse/soft 1e300 0 1 1','pair_coeff * * lj/cut/soft .2 1.1 .3'];perturb='pair lj/cut/soft lambda * * v_change';delta=.1
        write_data(root/'system.data',s,{});commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data',*styles,'neighbor .1 nsq',f'variable change equal {delta:.17g}',f'compute difference all fep 1 {perturb} volume '+('yes' if volume else 'no'),'thermo_style custom step pe c_difference[1] c_difference[2] c_difference[3]','thermo_modify norm no format float %.17g','run 0'];thermo=run_source(args,root,commands,5);observation=energy_perturbation(s,first,second,1.,volume_weighted=volume);source=thermo[-1]
        if volume:assert source[3]==0. and observation.boltzmann_factor>0.
        else:assert source[2]==0. and observation.delta_energy!=0.
        record=dict(case=name,source=source,native=asdict(observation),native_factor=observation.boltzmann_factor);(root/'verification.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[];base=replace(system(),charges=(.3,-.2,.1,-.4))
    for i,(skew,weighted,shift,temperature,kind,delta) in enumerate(product((False,True),(False,True),('none','energy_shift'),(.7,2.),('lj','morse','coul'),(.01,.1,-.02))):
        if kind=='coul' and shift!='none':continue
        s=replace(base,cell=Cell((8.,9.,10.),(.6,-.3,.4) if skew else (0.,)*3));source.append(source_control(args,'source-'+str(i),s,kind,delta,temperature,weighted,shift))
    result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=independent(),audits=audits(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(v['source_frames'] for v in source),independent_controls=len(result['independent']),source_audits=len(result['audits']))),flush=True)


if __name__=='__main__':main()

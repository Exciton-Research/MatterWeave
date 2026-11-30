"""Source test-area observations, geometric differences and analytic surface work."""

import argparse
from dataclasses import replace
from fractions import Fraction
import hashlib
from itertools import product
import json
from math import sqrt
from pathlib import Path

import numpy as np

from matterweave import Cell,State,HarmonicBonds,SoftCoreLennardJones,SoftCoreMorse,SoftCoreCoulomb,test_area_perturbation,test_area_tension,evaluate
from matterweave.array_md import periodic_md
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from tests.test_berendsen_pressure import system


def compare(args,name,s,kind,plane,scale,temperature,shift,*,audit=False):
    root=args.out/name;root.mkdir();common=dict(cutoff=3.5,cutoff_mode=shift);bonds=((0,1),(1,2),(2,3));write_data(root/'system.data',s,dict(bonds=tuple((*row,1) for row in bonds)) if kind=='bonded' else {})
    if kind in ('lj','bonded'):
        p=SoftCoreLennardJones(.2,1.1,.3,**common);models=[p];style='lj/cut/soft 2 .5 3.5';coeff='.2 1.1 .3'
        if kind=='bonded':models.append(HarmonicBonds(bonds,1.7,1.1))
    elif kind=='morse':p=SoftCoreMorse(.2,1.3,1.1,.3,**common);models=[p];style='morse/soft 4 .9 3.5';coeff='.2 1.3 1.1 .3'
    else:p=SoftCoreCoulomb(activation=.3,softness=.5,**common);models=[p];style='coul/cut/soft 2 .5 3.5';coeff='.3'
    commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0']+(['bond_style harmonic'] if kind=='bonded' else [])+['read_data system.data']+(['bond_coeff * .85 1.1','special_bonds lj/coul 1 1 1'] if kind=='bonded' else [])+['pair_style '+style,'pair_coeff * * '+coeff,'neighbor .1 nsq']+(['pair_modify shift yes'] if shift=='energy_shift' else [])+[f'compute area all fep/ta {temperature:.17g} {plane} {scale:.17g}','fix motion all nve','timestep .002','thermo_style custom step pe c_area[1] c_area[2] c_area[3]','thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run '+('0' if audit else '4')];source=run_source(args,root,commands,5);owners=dump_rows(root/'owners.dump',len(s.ids));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=models,dt=.002,steps=0 if audit else 4,pressure=True));records=[];errors=np.zeros(5)
    for f,row,raw in zip(frames,source,owners):
        state=replace(s,positions=tuple(map(tuple,f.positions)),velocities=tuple(map(tuple,f.velocities)),step=f.step);before=repr(state);observation=test_area_perturbation(state,models,temperature,plane=plane,scale_factor=scale);assert before==repr(state);expected=(observation.delta_energy,observation.boltzmann_factor,observation.delta_area);errors=np.maximum(errors,(np.max(abs(f.positions-raw[:,1:4])),np.max(abs(f.velocities-raw[:,4:7])),np.max(abs(f.forces-raw[:,7:10])),abs(f.potential_energy-row[1]),max(abs(a-b) for a,b in zip(expected,row[2:]))));records.append(dict(delta_energy=observation.delta_energy,log_factor=observation.log_factor,area=observation.area,delta_area=observation.delta_area,perturbed_positions=observation.state.positions,perturbed_cell=dict(lengths=observation.state.cell.lengths,tilts=observation.state.cell.tilts)))
        if audit:
            source_cell=Cell(observation.state.cell.lengths,state.cell.tilts);positions=tuple(source_cell.cartesian(state.cell.fractional(value)) for value in state.positions);proof=evaluate(replace(state,positions=positions,cell=source_cell),models).energy-evaluate(state,models).energy;assert abs(proof-row[2])<1e-14;assert abs(observation.delta_energy-row[2])>1e-9;records[-1]['source_fixed_tilt_energy_proof']=proof
    if not audit:
        if len(source)!=5 or len(owners)!=5 or max(errors)>8e-12:raise AssertionError(('source test area',name,errors))
        continuation(root/'phase.npz',frames,mid=2)
    (root/'observations.json').write_text(json.dumps(records,indent=2)+'\n');result=dict(case=name,kind=kind,plane=plane,scale_factor=scale,temperature=temperature,cutoff_mode=shift,cell_lengths=s.cell.lengths,cell_tilts=s.cell.tilts,source_frames=len(source),source_audit=audit,exact_checkpoint=not audit,position_error=float(errors[0]),velocity_error=float(errors[1]),force_error=float(errors[2]),energy_error=float(errors[3]),observation_error=float(errors[4]));print(json.dumps(result),flush=True);return result


def independent():
    records=[]
    for plane,scale,position,temperature in product(('xy','xz','yz'),(.8,.995,1.005,1.2),((1.,0.,0.),(1.,.5,0.),(.5,.2,.3)),(.1,1.,3.)):
        state=State((0,1),(1.,1.),((0.,)*3,position),((0.,)*3,)*2,Cell((8.,9.,10.)));p=HarmonicBonds(((0,1),),2.,0.);observation=test_area_perturbation(state,[p],temperature,plane=plane,scale_factor=scale);normal=next(axis for axis in 'xyz' if axis not in plane);factors=tuple(1/scale if axis==normal else sqrt(scale) for axis in 'xyz');expected=sum((value*factor)**2-value**2 for value,factor in zip(position,factors));error=abs(expected-observation.delta_energy)
        if error>1e-15:raise AssertionError(('analytic test area',plane,scale,position,error))
        tension=test_area_tension((observation.delta_energy,)*3,temperature,observation.delta_area);assert abs(tension-observation.delta_energy/observation.delta_area)<2e-16;records.append(dict(plane=plane,scale_factor=scale,position=position,temperature=temperature,expected_delta=expected,native_delta=observation.delta_energy,error=error))
    return records


def skin_audit(args):
    root=args.out/'skin-audit';root.mkdir();s=State((0,1),(1.,1.),((0.,0.,0.),(4.,0.,0.)),((0.,)*3,)*2,Cell((10.,11.,12.)));p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5);write_data(root/'system.data',s,{});commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style lj/cut/soft 2 .5 3.5','pair_coeff * * .2 1.1 .3','neighbor .1 nsq','compute area all fep/ta .7 xy .5','thermo_style custom step pe c_area[1] c_area[2] c_area[3]','thermo_modify norm no format float %.17g','run 0'];source=run_source(args,root,commands,5)[-1];native=test_area_perturbation(s,[p],.7,scale_factor=.5);assert source[2]==0. and native.delta_energy!=0.;result=dict(source=source,native_delta=native.delta_energy,reason='source retains original neighbor candidates during a large perturbation');(root/'verification.json').write_text(json.dumps(result,indent=2)+'\n');return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True);base=replace(system(),charges=(.3,-.2,.1,-.4));source=[]
    for i,(kind,plane,scale,temperature,shift) in enumerate(product(('lj','morse','coul','bonded'),('xy','xz','yz'),(.995,1.005),(.7,2.),('none','energy_shift'))):
        if kind=='coul' and shift!='none':continue
        source.append(compare(args,'source-'+str(i),base,kind,plane,scale,temperature,shift))
    audits=[]
    for plane in ('xy','xz','yz'):audits.append(compare(args,'tilted-'+plane,replace(base,cell=Cell((8.,9.,10.),(.6,-.3,.4))),'lj',plane,1.005,.7,'none',audit=True))
    result=dict(source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,audits=audits,skin_audit=skin_audit(args),independent=independent());(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(v['source_frames'] for v in source),source_audits=len(audits)+1,independent_controls=len(result['independent']))),flush=True)


if __name__=='__main__':main()

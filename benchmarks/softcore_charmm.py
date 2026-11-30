"""CHARMM energy-switched soft-core LJ source trajectories, activation derivatives and finite cores."""

import argparse
from dataclasses import replace
import hashlib
from itertools import combinations_with_replacement,product
import json
from math import isfinite
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import CharmmDihedrals,SoftCoreCharmmLennardJones,RadialMixture,PeriodicImages,SpecialBonds,State,Cell,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from benchmarks.cell_deformation import native_controls
from tests.test_berendsen_pressure import system
from tests.test_softcore_charmm import oracle,range_controls


def compare(args,name,s,p,*,typed=False,steps=12,dt=.001,replicated=False,audit=False,weighted=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));bonds=((0,1),(1,2),(2,3));write_data(root/'system.data',s,dict(bonds=tuple((*row,1) for row in bonds)) if weighted else {})
    if typed:
        pairs=tuple((a,b,replace(p,epsilon=p.epsilon*(1+.1*(a+b)),sigma=p.sigma*(1+.02*(a+b)),activation=p.activation*(.6+.04*(a+b)))) for a,b in combinations_with_replacement(range(1,5),2));model=RadialMixture(pairs);coefficients=[f'pair_coeff {a} {b} {child.epsilon:.17g} {child.sigma:.17g} {child.activation:.17g}' for a,b,child in pairs]
    else:model=p;coefficients=[f'pair_coeff * * {p.epsilon:.17g} {p.sigma:.17g} {p.activation:.17g}']
    if weighted:model=replace(model,special_bonds=SpecialBonds(bonds,(.3,.6,.9)))
    commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0']+(['bond_style zero'] if weighted else [])+['read_data system.data']+(['bond_coeff *','special_bonds lj .3 .6 .9'] if weighted else [])+(['replicate 3 3 3'] if replicated else [])+[f'pair_style lj/charmm/coul/long/soft {p.exponent:.17g} {p.softness:.17g} 2 {p.inner:.17g} {p.cutoff:.17g} {p.cutoff:.17g}',*coefficients,'kspace_style zero 1e-13','kspace_modify gewald .8','neighbor .1 nsq']+['fix motion all nve',f'timestep {dt:.17g}','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run '+str(steps)];thermo=run_source(args,root,commands,10);raw=dump_rows(root/'owners.dump',len(s.ids)*(27 if replicated else 1));model=PeriodicImages(model) if replicated else model;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[model],dt=dt,steps=steps,pressure=True));maximum=np.zeros(6)
    if len(thermo)!=len(frames) or len(raw)!=len(frames):raise AssertionError('source soft-core frame count')
    for f,row,owners in zip(frames,thermo,raw):
        if audit:continue
        a=owners[:len(s.ids)];maximum=np.maximum(maximum,(np.max(abs(a[:,1:4]-f.positions)),np.max(abs(a[:,4:7]-f.velocities)),np.max(abs(a[:,7:10]-f.forces)),abs(f.potential_energy-row[1]/(27 if replicated else 1)),abs(f.kinetic_energy-row[2]/(27 if replicated else 1)),np.max(abs(np.asarray(f.pressure_tensor)-row[4:]))))
    if audit:
        e=frames[-1].potential_energy;source=thermo[-1][1]
        if isfinite(source) and (not e or abs(source/e-1)<1e-5):raise AssertionError(('source audit must distinguish',name,e,source))
    elif max(maximum)>8e-12:raise AssertionError(('source soft-core',name,maximum))
    if steps:continuation(root/'phase.npz',frames)
    def safe(value):
        if isinstance(value,(list,tuple)):return [safe(v) for v in value]
        return float(value) if isfinite(value) else str(value)
    (root/'source.json').write_text(json.dumps(dict(thermo=safe(thermo),owners=safe([v.tolist() for v in raw])),indent=2)+'\n');(root/'native.json').write_text(json.dumps([dict(step=f.step,positions=f.positions.tolist(),velocities=f.velocities.tolist(),forces=f.forces.tolist(),energy=f.potential_energy,kinetic=f.kinetic_energy,pressure=f.pressure_tensor) for f in frames],indent=2)+'\n');(root/'model.json').write_text(json.dumps(potential_spec(model),indent=2)+'\n');record=dict(case=name,cell_lengths=tuple(s.cell.lengths),cell_tilts=tuple(s.cell.tilts),typed=typed,replicated=replicated,weighted=weighted,source_audit=audit,source_frames=len(frames),exact_checkpoint=bool(steps),**dict(zip(('position_error','velocity_error','force_error','energy_error','kinetic_error','pressure_error'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(165);records=[]
    for i in range(96):
        p=SoftCoreCharmmLennardJones(epsilon=rng.uniform(.1,2.),sigma=rng.uniform(.5,1.5),activation=rng.uniform(.01,1.),exponent=rng.uniform(.1,4.),softness=rng.uniform(.1,2.));r=rng.uniform(.01,3.);expected=oracle(p,r);error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected))
        if error>4e-16:raise AssertionError(('100-digit soft-core',i,error))
        records.append(dict(case='100-digit law and activation derivative',index=i,error=error))
    for p,r in range_controls():
        expected=oracle(p,r,2000);error=max(abs(a/b-1) if b else abs(a) for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected))
        if error>4e-16:raise AssertionError(('2000-digit range',p,r,error))
        records.append(dict(case='2000-digit dimensional range',model=potential_spec(p),distance=r,error=error))
    return records


def fourteen(args,base):
    records=[]
    for i,(skew,lam) in enumerate(product((False,True),(0.,.3,1.))):
        s=replace(base,types=(1,2,3,4),cell=base.cell if skew else Cell(base.cell.lengths));root=args.out/('fourteen-'+str(i));root.mkdir(parents=True,exist_ok=True);bonds=((0,1),(1,2),(2,3));topology=dict(bonds=tuple((*row,1) for row in bonds),dihedrals=((0,1,2,3,1),));write_data(root/'system.data',s,topology)
        p=SoftCoreCharmmLennardJones(.2,1.1,lam,cutoff=3.5,special_bonds=SpecialBonds(bonds,(0.,)*3,(0.,)*3));torsion=CharmmDihedrals(((0,1,2,3,1),),((1,0.,1,0.,1.),),tuple((t,t,.2,1.1,.15,.9) for t in range(1,5)));models=[p,torsion]
        commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','bond_style zero','dihedral_style charmm','read_data system.data','bond_coeff *','dihedral_coeff 1 0 1 0 1','special_bonds charmm','pair_style lj/charmm/coul/long/soft 2 .5 2 2 3.5 3.5',f'pair_coeff * * .2 1.1 {lam:.17g} .15 .9','kspace_style zero 1e-13','kspace_modify gewald .8','neighbor .1 nsq','fix motion all nve','timestep .002','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 12'];thermo=run_source(args,root,commands,10);raw=dump_rows(root/'owners.dump',4);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=models,dt=.002,steps=12,pressure=True));maximum=np.zeros(6)
        if len(frames)!=len(thermo) or len(frames)!=len(raw):raise AssertionError('1-4 source frame count')
        for f,row,a in zip(frames,thermo,raw):maximum=np.maximum(maximum,(np.max(abs(a[:,1:4]-f.positions)),np.max(abs(a[:,4:7]-f.velocities)),np.max(abs(a[:,7:10]-f.forces)),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.asarray(f.pressure_tensor)-row[4:]))))
        if max(maximum)>8e-12:raise AssertionError(('unchanged 1-4',i,maximum))
        continuation(root/'phase.npz',frames);(root/'source.json').write_text(json.dumps(dict(thermo=thermo,owners=[v.tolist() for v in raw]),indent=2)+'\n');(root/'native.json').write_text(json.dumps([dict(step=f.step,energy=f.potential_energy,forces=f.forces.tolist()) for f in frames],indent=2)+'\n');(root/'model.json').write_text(json.dumps([potential_spec(p) for p in models],indent=2)+'\n');record=dict(case=root.name,activation=lam,tilted=skew,source_frames=len(frames),initial_energy=frames[0].potential_energy,max_error=float(max(maximum)),exact_checkpoint=True);records.append(record);print(json.dumps(record),flush=True)
    if len(set(v['initial_energy'] for v in records))!=1:raise AssertionError('1-4 must be activation independent')
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[];base=replace(system(),cell=Cell((8.,9.,10.),(.6,-.3,.4)))
    for i,(skew,shift,lam,n,alpha,dt) in enumerate(product((False,True),('none',),(0.,.2,.7,1.),(.5,1.,2.3),(0.,.5),(.001,.004))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=SoftCoreCharmmLennardJones(.2,1.1,lam,n,alpha,3.5,shift);source.append(compare(args,'source-'+str(i),s,p,dt=dt))
    for i,(skew,shift,alpha,n,lam) in enumerate(product((False,True),('none',),(0.,.5),(1.,2.),(.3,.8))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=SoftCoreCharmmLennardJones(.2,1.1,lam,n,alpha,3.5,shift);source.append(compare(args,'typed-'+str(i),s,p,typed=True))
    for i,(skew,shift,typed) in enumerate(product((False,True),('none',),(False,True))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=SoftCoreCharmmLennardJones(.2,1.1,.3,2.,.5,3.5,shift);source.append(compare(args,'weighted-'+str(i),s,p,typed=typed,weighted=True))
    for i,(skew,shift,lam) in enumerate(product((False,True),('none',),(.2,.7,1.))):
        # Keep primitive translations away from the hard cutoff surface.
        s=replace(base,positions=tuple(tuple(v/2 for v in row) for row in base.positions),cell=Cell((3.1,3.6,4.2),(.31,-.21,.11) if skew else (0.,)*3));p=SoftCoreCharmmLennardJones(.02,.6,lam,2.,.5,3.5,shift);source.append(compare(args,'primitive-'+str(i),s,p,steps=0,replicated=True))
    audits=[]
    for i,(p,r) in enumerate(((SoftCoreCharmmLennardJones(activation=0.,softness=0.),0.),(SoftCoreCharmmLennardJones(epsilon=1e-300,sigma=1e-180,activation=1.),1e-200),range_controls()[0])):
        s=State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((8.,9.,10.)));audits.append(compare(args,'audit-'+str(i),s,p,steps=0,audit=True))
    native=[]
    for mode in ('none','energy_shift','force_shift'):
        out=args.out;args.out=out/('native-'+mode);args.out.mkdir(exist_ok=True);native.extend(native_controls(args,control=SoftCoreCharmmLennardJones(.2,1.1,.3,cutoff=3.5,cutoff_mode=mode)));args.out=out
    result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,audits=audits,independent=independent(),fourteen=fourteen(args,base),native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(v['source_frames'] for v in source),independent_controls=len(result['independent']),source_audits=len(audits),native_controls=len(native))),flush=True)


if __name__=='__main__':main()

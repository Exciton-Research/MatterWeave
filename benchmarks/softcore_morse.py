"""Soft-core Morse source trajectories, activation joins and exact continuations."""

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

from matterweave import SoftCoreMorse,RadialMixture,PeriodicImages,SpecialBonds,State,Cell,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from benchmarks.cell_deformation import native_controls
from tests.test_berendsen_pressure import system
from tests.test_softcore_morse import oracle,range_controls


def compare(args,name,s,p,*,typed=False,steps=12,dt=.001,replicated=False,audit=False,weighted=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));bonds=((0,1),(1,2),(2,3));write_data(root/'system.data',s,dict(bonds=tuple((*row,1) for row in bonds)) if weighted else {})
    if typed:
        pairs=tuple((a,b,replace(p,depth=p.depth*(1+.1*(a+b)),alpha=p.alpha*(1+.02*(a+b)),length=p.length*(1+.01*(a+b)),activation=p.activation*(.85+.015*(a+b)))) for a,b in combinations_with_replacement(range(1,5),2));model=RadialMixture(pairs);coefficients=[f'pair_coeff {a} {b} {child.depth:.17g} {child.alpha:.17g} {child.length:.17g} {child.activation:.17g}' for a,b,child in pairs]
    else:model=p;coefficients=[f'pair_coeff * * {p.depth:.17g} {p.alpha:.17g} {p.length:.17g} {p.activation:.17g}']
    if weighted:model=replace(model,special_bonds=SpecialBonds(bonds,(.3,.6,.9)))
    commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0']+(['bond_style zero'] if weighted else [])+['read_data system.data']+(['bond_coeff *','special_bonds lj .3 .6 .9'] if weighted else [])+(['replicate 3 3 3'] if replicated else [])+[f'pair_style morse/soft {p.exponent} {p.transition_activation:.17g} {p.cutoff:.17g}',*coefficients,'neighbor .1 nsq']+(['pair_modify shift yes'] if p.cutoff_mode=='energy_shift' else [])+['fix motion all nve',f'timestep {dt:.17g}','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run '+str(steps)];thermo=run_source(args,root,commands,10);raw=dump_rows(root/'owners.dump',len(s.ids)*(27 if replicated else 1));model=PeriodicImages(model) if replicated else model;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[model],dt=dt,steps=steps,pressure=True));maximum=np.zeros(6)
    if len(thermo)!=len(frames) or len(raw)!=len(frames):raise AssertionError('source soft-core frame count')
    for f,row,owners in zip(frames,thermo,raw):
        if audit:continue
        a=owners[:len(s.ids)];maximum=np.maximum(maximum,(np.max(abs(a[:,1:4]-f.positions)),np.max(abs(a[:,4:7]-f.velocities)),np.max(abs(a[:,7:10]-f.forces)),abs(f.potential_energy-row[1]/(27 if replicated else 1)),abs(f.kinetic_energy-row[2]/(27 if replicated else 1)),np.max(abs(np.asarray(f.pressure_tensor)-row[4:]))))
    if audit:
        e=frames[-1].potential_energy;source=thermo[-1][1]
        force=raw[-1][:len(s.ids),7:10];native_force=frames[-1].forces
        different=not isfinite(source) or not np.isfinite(force).all() or abs(source-e)>1e-5*max(abs(e),1e-300) or np.max(abs(force-native_force))>1e-5*max(float(np.max(abs(native_force))),1e-300)
        if not different:raise AssertionError(('source audit must distinguish',name,e,source))
    elif max(maximum)>8e-12:raise AssertionError(('source soft-core',name,maximum))
    if steps:continuation(root/'phase.npz',frames)
    def safe(value):
        if isinstance(value,(list,tuple)):return [safe(v) for v in value]
        return float(value) if isfinite(value) else str(value)
    (root/'source.json').write_text(json.dumps(dict(thermo=safe(thermo),owners=safe([v.tolist() for v in raw])),indent=2)+'\n');(root/'native.json').write_text(json.dumps([dict(step=f.step,positions=f.positions.tolist(),velocities=f.velocities.tolist(),forces=f.forces.tolist(),energy=f.potential_energy,kinetic=f.kinetic_energy,pressure=f.pressure_tensor) for f in frames],indent=2)+'\n');(root/'model.json').write_text(json.dumps(potential_spec(model),indent=2)+'\n');record=dict(case=name,cell_lengths=tuple(s.cell.lengths),cell_tilts=tuple(s.cell.tilts),typed=typed,replicated=replicated,weighted=weighted,source_audit=audit,source_frames=len(frames),exact_checkpoint=bool(steps),**dict(zip(('position_error','velocity_error','force_error','energy_error','kinetic_error','pressure_error'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(170);records=[]
    controls=[(SoftCoreMorse(depth=rng.uniform(.1,2.),alpha=rng.uniform(.1,3.),length=rng.uniform(.1,2.),activation=rng.uniform(.01,1.),exponent=rng.choice((1,2,4)),transition_activation=rng.choice((.3,.7,.9))),rng.uniform(.01,3.),120) for _ in range(96)]
    controls.extend((p,r,2000) for p,r in range_controls())
    for i,(p,r,precision) in enumerate(controls):
        expected=(*oracle(p,r,precision),oracle(p,r,precision,True));error=max(abs(a/b-1) if b else abs(a) for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected))
        if error>5e-16:raise AssertionError(('independent soft-core Morse',i,error))
        records.append(dict(model=potential_spec(p),distance=r,precision=precision,error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[];audits=[];native=[];base=replace(system(),cell=Cell((8.,9.,10.),(.6,-.3,.4)))
    for i,(skew,shift,lam,n,dt) in enumerate(product((False,True),('none','energy_shift'),(0.,.3,.9,.95,1.),(1,2,4),(.001,.004))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=SoftCoreMorse(.2,1.3,1.1,lam,n,cutoff=3.5,cutoff_mode=shift);source.append(compare(args,'source-'+str(i),s,p,dt=dt))
    for i,(skew,shift,n,lam) in enumerate(product((False,True),('none','energy_shift'),(1,4),(.3,.95))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=SoftCoreMorse(.2,1.3,1.1,lam,n,cutoff=3.5,cutoff_mode=shift);source.append(compare(args,'typed-'+str(i),s,p,typed=True))
    for i,(skew,shift,typed) in enumerate(product((False,True),('none','energy_shift'),(False,True))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=SoftCoreMorse(.2,1.3,1.1,.3,cutoff=3.5,cutoff_mode=shift);source.append(compare(args,'weighted-'+str(i),s,p,typed=typed,weighted=True))
    for i,(skew,shift,lam) in enumerate(product((False,True),('none','energy_shift'),(.3,.9,1.))):
        s=replace(base,positions=tuple(tuple(v/2 for v in row) for row in base.positions),cell=Cell((3.1,3.6,4.2),(.31,-.21,.11) if skew else (0.,)*3));p=SoftCoreMorse(.02,1.3,.6,lam,cutoff=3.5,cutoff_mode=shift);source.append(compare(args,'primitive-'+str(i),s,p,steps=0,replicated=True))
    for i,(p,r) in enumerate(((SoftCoreMorse(activation=.9),0.),(SoftCoreMorse(1e-300,1e180,1e-180),1e-200),(SoftCoreMorse(1.,1000.,1.,1.),1.),(SoftCoreMorse(1.,1000.,1.,.5),1.))):
        s=State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((8.,9.,10.)));audits.append(compare(args,'audit-'+str(i),s,p,steps=0,audit=True))
    for mode in ('none','energy_shift','force_shift'):
        out=args.out;args.out=out/('native-'+mode);args.out.mkdir(exist_ok=True);native.extend(native_controls(args,control=SoftCoreMorse(.2,1.3,1.1,.3,cutoff=3.5,cutoff_mode=mode)));args.out=out
    result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,audits=audits,independent=independent(),native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(v['source_frames'] for v in source),independent_controls=len(result['independent']),source_audits=len(audits),native_controls=len(native))),flush=True)


if __name__=='__main__':main()

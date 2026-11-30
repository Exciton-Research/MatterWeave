"""Implicit soft-core TIP4P source trajectories, site projection and exact restart."""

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

from matterweave import (TIP4PCharges,SoftCoreLennardJones,SoftCoreEwaldReal,ReciprocalPPPM,
    RadialMixture,SpecialBonds,Cell,evaluate)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from tests.test_charge_sites import system,model,WATERS,BONDS,THETA
from tests.test_softcore_tip4p import kernels,projected


def compare(args,name,*,tilt=False,activation=.3,exponent=2.,softness=.5,typed=False,full=False,shift=False,dt=.0002):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system()
    if tilt:s=replace(s,cell=Cell((12.,)*3,(1.,-.5,.8)))
    graph=SpecialBonds(BONDS,lj=(0.,)*3,coul=(0.,)*3);coefficients=[];lj=[];charge=[]
    for a,b in combinations_with_replacement(range(1,5),2):
        lam=activation*(.6+.04*(a+b)) if typed else activation;epsilon=0. if 2 in (a,b) else .02*(1+.1*(a+b));sigma=.6*(1+.02*(a+b));coefficients.append(f'pair_coeff {a} {b} {epsilon:.17g} {sigma:.17g} {lam:.17g}');lj.append((a,b,SoftCoreLennardJones(epsilon,sigma,lam,exponent,softness,4.,'energy_shift' if shift else 'none')));charge.append((a,b,SoftCoreEwaldReal(lam,exponent,softness,screening=.4,cutoff=4.5)))
    models=[RadialMixture(tuple(lj),special_bonds=graph),model(RadialMixture(tuple(charge),special_bonds=graph))]
    if full:models.append(model(ReciprocalPPPM(cutoff=4.5,alpha=.4,mesh=(16,18,20),order=5,differentiation='ik')))
    write_data(root/'system.data',s,dict(bonds=tuple((*r,1) for r in BONDS),angles=tuple((a,o,b,1) for o,a,b in WATERS)))
    commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','bond_style harmonic','angle_style harmonic','read_data system.data','bond_coeff 1 0 1','angle_coeff 1 0 105','special_bonds lj/coul 0 0 0',f'pair_style lj/cut/tip4p/long/soft 1 2 1 1 .15 {exponent:.17g} {softness:.17g} {softness:.17g} 4 4.5',*coefficients]+(['pair_modify shift yes'] if shift else [])+(['pair_modify table 0','kspace_style pppm/tip4p 1e-8','kspace_modify gewald .4 mesh 16 18 20 order 5 diff ik'] if full else ['kspace_style zero 1e-13','kspace_modify gewald .4'])+['neighbor .1 nsq','fix motion all nve',f'timestep {dt:.17g}','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 8'];thermo=run_source(args,root,commands,10);raw=dump_rows(root/'owners.dump',8);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=models,dt=dt,steps=8,pressure=True));maximum=np.zeros(6)
    if len(thermo)!=len(frames) or len(raw)!=len(frames):raise AssertionError('TIP4P soft-core source frame count')
    for f,row,a in zip(frames,thermo,raw):maximum=np.maximum(maximum,(np.max(abs(a[:,1:4]-f.positions)),np.max(abs(a[:,4:7]-f.velocities)),np.max(abs(a[:,7:10]-f.forces)),abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.asarray(f.pressure_tensor)-row[4:]))))
    if max(maximum)>4e-7:raise AssertionError(('soft-core TIP4P',name,maximum))
    continuation(root/'phase.npz',frames);(root/'source.json').write_text(json.dumps(dict(thermo=thermo,owners=[v.tolist() for v in raw]),indent=2)+'\n');(root/'native.json').write_text(json.dumps([dict(step=f.step,positions=f.positions.tolist(),velocities=f.velocities.tolist(),forces=f.forces.tolist(),energy=f.potential_energy,kinetic=f.kinetic_energy,pressure=f.pressure_tensor) for f in frames],indent=2)+'\n');(root/'models.json').write_text(json.dumps([potential_spec(p) for p in models],indent=2)+'\n');record=dict(case=name,tilted=tilt,activation=activation,exponent=exponent,softness=softness,typed=typed,full_reciprocal=full,energy_shift=shift,source_frames=len(frames),exact_checkpoint=True,**dict(zip(('position_error','velocity_error','force_error','energy_error','kinetic_error','pressure_error'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(178);records=[]
    for i in range(48):
        s=system();s=replace(s,positions=tuple(tuple(v+rng.uniform(-.02,.02) for v in row) for row in s.positions));kernel=kernels()[i%4];p=replace(model(kernel),distance=rng.uniform(.05,.2));a=evaluate(s,[p],virial=True);e,f,w=projected(s,p);error=max(abs(a.energy-e),max(abs(x-y) for x,y in zip(sum(a.forces,()),sum(f,()))),max(abs(x-y) for x,y in zip(a.virial,w)))
        if error>4e-14:raise AssertionError(('independent TIP4P projection',i,error))
        records.append(dict(case=i,kernel=type(kernel).__name__,error=error))
    return records


def native(args):
    from matterweave import NoseHoover,Langevin,IsotropicNPT,Rattle
    from math import sin
    s=system();records=[]
    for i,(kernel,bath,rigid) in enumerate(product(kernels()+[ReciprocalPPPM(cutoff=4.5,alpha=.4,mesh=(8,8,8),order=3)],('nve','nvt','npt','langevin'),(False,True))):
        if rigid and bath=='npt':continue
        root=args.out/('native-'+str(i));root.mkdir();control=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.01,.3,178)) if bath=='langevin' else {};constraints=Rattle(tuple((o,h,1.) for o,a,b in WATERS for h in (a,b))+tuple((a,b,2*sin(THETA/2)) for o,a,b in WATERS)) if rigid else None;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[model(kernel)],constraints=constraints,dt=.0002,steps=6,pressure=True,**control));continuation(root/'phase.npz',frames,mid=2);record=dict(case=i,kernel=type(kernel).__name__,bath=bath,rigid=rigid,exact_checkpoint=True);records.append(record);(root/'models.json').write_text(json.dumps([potential_spec(p) for p in frames[0].settings.potentials],indent=2)+'\n')
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[]
    for i,(tilt,lam,n,soft,typed,shift) in enumerate(product((False,True),(0.,.3,1.),(.5,2.),(0.,.5),(False,True),(False,True))):source.append(compare(args,'source-'+str(i),tilt=tilt,activation=lam,exponent=n,softness=soft,typed=typed,shift=shift))
    for i,(tilt,lam,typed) in enumerate(product((False,True),(0.,.3,1.),(False,True))):source.append(compare(args,'reciprocal-'+str(i),tilt=tilt,activation=lam,typed=typed,full=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=independent(),native=native(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(v['source_frames'] for v in source),independent_controls=len(result['independent']),native_controls=len(result['native']))),flush=True)


if __name__=='__main__':main()

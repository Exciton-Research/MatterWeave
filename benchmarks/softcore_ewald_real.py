"""Screened soft-core Coulomb source trajectories, molecular corrections and reciprocal composition."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
from itertools import combinations_with_replacement,product
import json
from math import isfinite,pi,fsum
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import (SoftCoreEwaldReal,SoftCoreLennardJones,ReciprocalEwald,RadialMixture,
    PeriodicImages,SpecialBonds,State,Cell,Morse,NoseHoover,IsotropicNPT,Langevin)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from matterweave.runfile import read_run
from matterweave.protocol import run_protocol
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from tests.test_berendsen_pressure import system
from tests.test_softcore_ewald_real import oracle,range_controls


def compare(args,name,s,p,*,typed=False,weighted=False,combined=False,replicated=False,steps=12,dt=.001,audit=False,full=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));bonds=tuple((i,i+1) for i in range(len(s.ids)-1));write_data(root/'system.data',s,dict(bonds=tuple((*row,1) for row in bonds)) if weighted else {})
    if typed:
        pairs=tuple((a,b,replace(p,activation=p.activation*(.6+.04*(a+b)))) for a,b in combinations_with_replacement(range(1,5),2));model=RadialMixture(pairs);coefficients=[f'pair_coeff {a} {b} {child.activation:.17g}' for a,b,child in pairs]
    else:model=p;coefficients=[f'pair_coeff * * {p.activation:.17g}']
    special=SpecialBonds(bonds,lj=(.9,.8,.7),coul=(0.,.6,.9)) if weighted else None
    if special is not None:model=replace(model,special_bonds=special)
    terms=[model];style=f'coul/long/soft {p.exponent:.17g} {p.softness:.17g} {p.cutoff:.17g}'
    if combined:
        style='hybrid/overlay '+style+' lj/cut/soft 2 .5 3.5';coefficients=[' '.join(line.split()[:3]+['coul/long/soft']+line.split()[3:]) for line in coefficients]+['pair_coeff * * lj/cut/soft .2 1.1 .4'];terms.append(SoftCoreLennardJones(.2,1.1,.4,cutoff=3.5,special_bonds=special))
    if replicated:terms=[PeriodicImages(model)]
    if full:terms.append(ReciprocalEwald(p.cutoff,p.screening,12,dielectric=p.dielectric,neutralizing_background=True))
    commands=['units lj','atom_style full','boundary '+' '.join('p' if flag else 'f' for flag in s.cell.periodic),'atom_modify sort 0 0']+(['bond_style zero'] if weighted else [])+['read_data system.data']+(['bond_coeff *','special_bonds lj .9 .8 .7 coul 0 .6 .9'] if weighted else [])+(['replicate 3 3 3'] if replicated else [])+[f'dielectric {p.dielectric:.17g}','pair_style '+style,*coefficients,'kspace_style '+('ewald 1e-12' if full else 'zero 1e-13'),f'kspace_modify gewald {p.screening:.17g}'+(' kmax/ewald 16 16 16' if full else ''),'neighbor .1 nsq','fix motion all nve',f'timestep {dt:.17g}','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run '+str(steps)];thermo=run_source(args,root,commands,10);owners=dump_rows(root/'owners.dump',len(s.ids)*(27 if replicated else 1));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=dt,steps=steps,pressure=True));maximum=np.zeros(6);raw_pressure_error=0.;background_pressure=-pi*fsum(s.charges)**2/(2*p.screening**2*s.cell.volume**2*p.dielectric) if full else 0.
    if len(thermo)!=len(frames) or len(owners)!=len(frames):raise AssertionError('source soft-core Coulomb frame count')
    for f,row,raw in zip(frames,thermo,owners):
        if audit:continue
        raw_pressure_error=max(raw_pressure_error,float(np.max(abs(np.asarray(f.pressure_tensor)-np.asarray(row[4:])))));reference_pressure=np.asarray(row[4:])+np.asarray((background_pressure,)*3+(0.,)*3)
        a=raw[:len(s.ids)];maximum=np.maximum(maximum,(np.max(abs(a[:,1:4]-f.positions)),np.max(abs(a[:,4:7]-f.velocities)),np.max(abs(a[:,7:10]-f.forces)),abs(f.potential_energy-row[1]/(27 if replicated else 1)),abs(f.kinetic_energy-row[2]/(27 if replicated else 1)),np.max(abs(np.asarray(f.pressure_tensor)-reference_pressure))))
    if audit:
        a=owners[-1][:,7:10];f=frames[-1];source_energy=thermo[-1][1]
        equal=np.all(np.isfinite(a)) and np.allclose(a,f.forces,rtol=1e-10,atol=0.) and isfinite(source_energy) and np.isclose(source_energy,f.potential_energy,rtol=1e-10,atol=0.)
        if equal:raise AssertionError(('Coulomb source audit must distinguish',name))
    elif max(maximum)>3e-7:raise AssertionError(('source soft-core Coulomb',name,maximum))
    if steps:continuation(root/'phase.npz',frames)
    def safe(value):
        if isinstance(value,(list,tuple)):return [safe(v) for v in value]
        return float(value) if isfinite(value) else str(value)
    (root/'source.json').write_text(json.dumps(dict(thermo=safe(thermo),owners=safe([v.tolist() for v in owners])),indent=2)+'\n');(root/'native.json').write_text(json.dumps([dict(step=f.step,positions=f.positions.tolist(),velocities=f.velocities.tolist(),forces=f.forces.tolist(),charges=f.charges.tolist(),energy=f.potential_energy,kinetic=f.kinetic_energy,pressure=f.pressure_tensor) for f in frames],indent=2)+'\n');(root/'models.json').write_text(json.dumps([potential_spec(term) for term in terms],indent=2)+'\n');record=dict(case=name,cell_lengths=tuple(s.cell.lengths),cell_tilts=tuple(s.cell.tilts),typed=typed,weighted=weighted,combined=combined,replicated=replicated,reciprocal=full,source_audit=audit,raw_pressure_error=raw_pressure_error,source_background_pressure_correction=background_pressure,source_frames=len(frames),exact_checkpoint=bool(steps),**dict(zip(('position_error','velocity_error','force_error','energy_error','kinetic_error','pressure_error'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def independent():
    rng=Random(176);records=[]
    for i in range(96):
        p=SoftCoreEwaldReal(activation=rng.uniform(.01,1.),exponent=rng.uniform(.1,4.),softness=rng.uniform(.1,2.),dielectric=rng.uniform(.3,2.),coupling=rng.uniform(.3,2.),screening=rng.uniform(.1,1.));r=rng.uniform(.01,3.);a,b=rng.uniform(-1.,1.),rng.uniform(-1.,1.);w=rng.choice((0.,.3,1.));expected=oracle(p,r,a,b,w);actual=(*p.pair_values(r,a,b,coulomb_weight=w),p.activation_derivative(r,first_charge=a,second_charge=b,coulomb_weight=w));error=max(abs(x-y)/max(1.,abs(y)) for x,y in zip(actual,expected))
        if error>4e-15:raise AssertionError(('120-digit screened charged law',i,error))
        records.append(dict(case='120-digit screened energy force and activation derivative',index=i,weight=w,error=error))
    for p,r,q,w in range_controls():
        expected=oracle(p,r,*q,w,precision=2000);actual=(*p.pair_values(r,*q,coulomb_weight=w),p.activation_derivative(r,first_charge=q[0],second_charge=q[1],coulomb_weight=w));error=max(abs(a/b-1) if b else abs(a) for a,b in zip(actual,expected))
        if error>2e-15:raise AssertionError('2000-digit screened dimensional range')
        records.append(dict(case='2000-digit screened range',distance=r,charges=q,weight=w,error=error))
    return records


def ensembles(args):
    records=[];s=replace(system(),charges=(.3,-.2,.1,-.4));pair=Morse(.2,1.3,1.1,3.5)
    for mode in ('none','energy_shift','force_shift'):
        p=SoftCoreEwaldReal(.3,2.,2.,cutoff=3.5,cutoff_mode=mode)
        for shape,bath,observed in product(('point','sphere','body'),('nve','nvt','npt','langevin'),(False,True)):
            extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if shape=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4) if shape=='body' else {};options=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.01,.3,819)) if bath=='langevin' else {};root=args.out/('native-'+mode+'-'+shape+'-'+bath+'-'+str(observed));root.mkdir(exist_ok=True);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[pair,p],dt=.001,steps=12,pressure=observed,**extra,**options));continuation(root/'phase.npz',frames,mid=4,pressure=observed);records.append(dict(case=root.name,charged=True,frames=len(frames),exact_checkpoints=1))
        for shape in ('point','sphere','body'):
            root=args.out/('protocol-'+mode+'-'+shape);root.mkdir(exist_ok=True);payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,charges=s.charges,box=s.cell.lengths,potentials=[potential_spec(pair),potential_spec(p)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])
            if shape=='sphere':payload.update(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4)
            if shape=='body':payload.update(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4)
            path=root/'run.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);path.rename(root/'archived-run.json');frames=list(run_protocol(run,pressure=True))
            for mid in (2,3,4,6):continuation(root/('phase-'+str(mid)+'.npz'),frames,mid=mid,protocol=True)
            records.append(dict(case=root.name,charged=True,frames=len(frames),original_input_deleted=True,exact_checkpoints=4))
    return records


def background_audit(args):
    rows=[];base=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((8.,9.,10.)),charges=(1.,));native=[]
    for label,strain in (('minus',-1e-5),('center',0.),('plus',1e-5)):
        root=args.out/('background-'+label);root.mkdir();state=replace(base,cell=Cell(tuple(value*(1+strain) for value in base.cell.lengths)));p=SoftCoreEwaldReal(activation=0.,softness=.5,cutoff=3.5);write_data(root/'system.data',state,{});commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style coul/long/soft 2 .5 3.5','pair_coeff * * 0','kspace_style ewald 1e-13','kspace_modify gewald .8 kmax/ewald 16 16 16','neighbor .1 nsq','thermo_style custom step pe vol pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','run 0'];source=run_source(args,root,commands,9)[-1];reciprocal=ReciprocalEwald(3.5,.8,12,neutralizing_background=True);frame=next(iter(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,charges=state.charges,potentials=[p,reciprocal],dt=.001,steps=0,pressure=True)));rows.append(source);native.append(frame.pressure_tensor)
    derivative=-(rows[2][1]-rows[0][1])/(rows[2][2]-rows[0][2]);source_mean=sum(rows[1][3:6])/3;native_mean=sum(native[1][:3])/3;correction=-pi/(2*.8**2*base.cell.volume**2)
    if abs(derivative-native_mean)>2e-12 or abs(native_mean-source_mean-correction)>2e-14:raise AssertionError(('background pressure derivative',derivative,native_mean,source_mean,correction))
    record=dict(source=rows,native_pressure=native,source_energy_volume_derivative=derivative,source_center_mean_pressure=source_mean,native_center_mean_pressure=native_mean,analytic_background_pressure=correction);(args.out/'background-pressure-audit.json').write_text(json.dumps(record,indent=2)+'\n');return record


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);base=replace(system(),cell=Cell((8.,9.,10.),(.6,-.3,.4)),charges=(.3,-.2,.1,-.4));records=[]
    for i,(skew,lam,n,soft,g,dt,diel) in enumerate(product((False,True),(0.,.2,.7,1.),(.5,2.),(0.,.5),(.4,.8),(.001,.004),(1.,1.7))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=SoftCoreEwaldReal(activation=lam,exponent=n,softness=soft,dielectric=diel,screening=g,cutoff=3.5);records.append(compare(args,'source-'+str(i),s,p,dt=dt))
    for i,(skew,g,n,lam,diel) in enumerate(product((False,True),(.4,.8),(1.,2.),(.3,.8),(1.,1.7))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=SoftCoreEwaldReal(activation=lam,exponent=n,softness=.5,dielectric=diel,screening=g,cutoff=3.5);records.append(compare(args,'typed-'+str(i),s,p,typed=True))
    for i,(skew,typed,diel) in enumerate(product((False,True),(False,True),(1.,1.7))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=SoftCoreEwaldReal(activation=.3,softness=.5,dielectric=diel,cutoff=3.5);records.append(compare(args,'weighted-'+str(i),s,p,typed=typed,weighted=True))
    for family in ('overlay','reciprocal'):
        for i,(skew,typed,weighted) in enumerate(product((False,True),(False,True),(False,True))):
            s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=SoftCoreEwaldReal(activation=.3,softness=.5,cutoff=3.5);records.append(compare(args,family+'-'+str(i),s,p,typed=typed,weighted=weighted,combined=family=='overlay',full=family=='reciprocal'))
    for i,(skew,lam,g) in enumerate(product((False,True),(.2,.7,1.),(.4,.8))):
        s=replace(base,positions=tuple(tuple(v/2 for v in row) for row in base.positions),cell=Cell((3.1,3.6,4.2),(.31,-.21,.11) if skew else (0.,)*3));p=SoftCoreEwaldReal(activation=lam,softness=.5,screening=g,cutoff=3.5);records.append(compare(args,'primitive-'+str(i),s,p,replicated=True,steps=0))
    audits=[]
    controls=((SoftCoreEwaldReal(activation=.3,softness=1e-300,screening=1e200),1e-200,(1e-100,-1e-100),Cell((8.,9.,10.)),False),(SoftCoreEwaldReal(activation=.3,softness=.5,screening=1.,dielectric=1e-308,cutoff=35.),30.,(1e100,-1e100),Cell((80.,90.,100.)),False),(SoftCoreEwaldReal(activation=1.,softness=0.),0.,(.3,-.2),Cell((8.,9.,10.)),True),(SoftCoreEwaldReal(activation=1.,softness=0.),0.,(0.,1.),Cell((8.,9.,10.)),False))
    for i,(p,r,q,cell,weighted) in enumerate(controls):
        s=State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,cell,charges=q);audits.append(compare(args,'audit-'+str(i),s,p,steps=0,audit=True,weighted=weighted))
    cells=Counter(bool(any(row['cell_tilts'])) for row in records)
    if cells[False]!=162 or cells[True]!=162:raise AssertionError(('source screened geometry coverage',cells))
    native=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=records,audits=audits,background_pressure_audit=background_audit(args),independent=independent(),native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(row['source_frames'] for row in records),independent_controls=len(result['independent']),source_audits=len(audits)+1,native_controls=len(native),exact_checkpoints=sum(row['exact_checkpoint'] for row in records)+sum(row['exact_checkpoints'] for row in native))),flush=True)


if __name__=='__main__':main()

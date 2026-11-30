"""Soft-core Coulomb source trajectories, charged fields and finite kernels."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
from itertools import combinations_with_replacement,product
import json
from math import isfinite
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import (GapsysCoulomb,SoftCoreLennardJones,RadialMixture,
    PeriodicImages,SpecialBonds,State,Cell,Morse,NoseHoover,IsotropicNPT,Langevin)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from matterweave.runfile import read_run
from matterweave.protocol import run_protocol
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from tests.test_berendsen_pressure import system
from tests.test_gapsys_coulomb import oracle


def compare(args,name,s,p,*,typed=False,weighted=False,combined=False,replicated=False,steps=12,dt=.001,audit=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));bonds=((0,1),(1,2),(2,3));write_data(root/'system.data',s,dict(bonds=tuple((*row,1) for row in bonds)) if weighted else {})
    if typed:
        pairs=tuple((a,b,replace(p,activation=p.activation*(.6+.04*(a+b)))) for a,b in combinations_with_replacement(range(1,5),2));model=RadialMixture(pairs);coefficients=[f'pair_coeff {a} {b} {child.activation:.17g}' for a,b,child in pairs]
    else:model=p;coefficients=[f'pair_coeff * * {p.activation:.17g}']
    special=SpecialBonds(bonds,lj=(.9,.8,.7),coul=(.3,.6,.9)) if weighted else None
    if special is not None:model=replace(model,special_bonds=special)
    terms=[model];style=f'coul/cut/soft/gapsys {p.charge_scale:.17g} {p.radius_scale:.17g} {p.cutoff:.17g}'
    if combined:
        style='hybrid/overlay '+style+' lj/cut/soft 2 .5 3.5';coefficients=[' '.join(line.split()[:3]+['coul/cut/soft/gapsys']+line.split()[3:]) for line in coefficients]+['pair_coeff * * lj/cut/soft .2 1.1 .4'];terms.append(SoftCoreLennardJones(.2,1.1,.4,cutoff=3.5,special_bonds=special))
    if replicated:terms=[PeriodicImages(model)]
    commands=['units lj','atom_style full','boundary '+' '.join('p' if flag else 'f' for flag in s.cell.periodic),'atom_modify sort 0 0']+(['bond_style zero'] if weighted else [])+['read_data system.data']+(['bond_coeff *','special_bonds lj .9 .8 .7 coul .3 .6 .9'] if weighted else [])+(['replicate 3 3 3'] if replicated else [])+[f'dielectric {p.dielectric/p.coupling:.17g}','pair_style '+style,*coefficients,'neighbor .1 nsq','fix motion all nve',f'timestep {dt:.17g}','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run '+str(steps)];thermo=run_source(args,root,commands,10);owners=dump_rows(root/'owners.dump',len(s.ids)*(27 if replicated else 1));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=dt,steps=steps,pressure=True));maximum=np.zeros(6)
    if len(thermo)!=len(frames) or len(owners)!=len(frames):raise AssertionError('source Gapsys Coulomb frame count')
    for f,row,raw in zip(frames,thermo,owners):
        if audit:continue
        a=raw[:len(s.ids)];maximum=np.maximum(maximum,(np.max(abs(a[:,1:4]-f.positions)),np.max(abs(a[:,4:7]-f.velocities)),np.max(abs(a[:,7:10]-f.forces)),abs(f.potential_energy-row[1]/(27 if replicated else 1)),abs(f.kinetic_energy-row[2]/(27 if replicated else 1)),np.max(abs(np.asarray(f.pressure_tensor)-row[4:]))))
    if audit:
        a=owners[-1][:,7:10];f=frames[-1];source_energy=thermo[-1][1]
        equal=np.all(np.isfinite(a)) and np.allclose(a,f.forces,rtol=1e-10,atol=0.) and isfinite(source_energy) and np.isclose(source_energy,f.potential_energy,rtol=1e-10,atol=0.)
        if equal:raise AssertionError(('Coulomb source audit must distinguish',name))
    elif max(maximum)>8e-12:raise AssertionError(('source Gapsys Coulomb',name,maximum))
    if steps:continuation(root/'phase.npz',frames)
    def safe(value):
        if isinstance(value,(list,tuple)):return [safe(v) for v in value]
        return float(value) if isfinite(value) else str(value)
    (root/'source.json').write_text(json.dumps(dict(thermo=safe(thermo),owners=safe([v.tolist() for v in owners])),indent=2)+'\n');(root/'native.json').write_text(json.dumps([dict(step=f.step,positions=f.positions.tolist(),velocities=f.velocities.tolist(),forces=f.forces.tolist(),charges=f.charges.tolist(),energy=f.potential_energy,kinetic=f.kinetic_energy,pressure=f.pressure_tensor) for f in frames],indent=2)+'\n');(root/'models.json').write_text(json.dumps([potential_spec(term) for term in terms],indent=2)+'\n');record=dict(case=name,cell_lengths=tuple(s.cell.lengths),cell_tilts=tuple(s.cell.tilts),typed=typed,weighted=weighted,combined=combined,replicated=replicated,source_audit=audit,source_frames=len(frames),exact_checkpoint=bool(steps),**dict(zip(('position_error','velocity_error','force_error','energy_error','kinetic_error','pressure_error'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def independent():
    from tests.test_gapsys_coulomb import range_controls
    rng=Random(168);records=[]
    for i in range(96):
        p=GapsysCoulomb(activation=rng.uniform(.01,1.),radius_scale=rng.uniform(.1,3.),charge_scale=rng.uniform(.1,2.),dielectric=rng.uniform(.3,2.),coupling=rng.uniform(.3,2.));r=rng.uniform(.01,4.);a,b=rng.uniform(-1.,1.),rng.uniform(-1.,1.);expected=oracle(p,r,a,b);actual=(*p.pair_values(r,a,b),p.activation_derivative(r,first_charge=a,second_charge=b));error=max(abs(x-y)/max(1.,abs(y)) for x,y in zip(actual,expected))
        if error>4e-16:raise AssertionError(('120-digit Gapsys charged law',i,error))
        records.append(dict(case='120-digit charged law and activation derivative',index=i,error=error))
    for p,r,q in range_controls():
        expected=oracle(p,r,*q,precision=2000);actual=(*p.pair_values(r,*q),p.activation_derivative(r,first_charge=q[0],second_charge=q[1]));error=max(abs(a/b-1) if b else abs(a) for a,b in zip(actual,expected))
        if error>4e-16:raise AssertionError('2000-digit Gapsys range')
        records.append(dict(case='2000-digit charged dimensional range',distance=r,charges=q,error=error))
    p=GapsysCoulomb(activation=1.,radius_scale=1.,coupling=1e308,dielectric=1e-308);q=(1e-100,1e-100);expected=oracle(p,1.,*q,precision=2000)[2];actual=p.activation_derivative(1.,first_charge=q[0],second_charge=q[1]);error=abs(actual/expected-1)
    if error>4e-16:raise AssertionError('rationalized Gapsys activation gap')
    records.append(dict(case='2000-digit activation gap',error=error));return records


def ensembles(args):
    records=[];s=replace(system(),charges=(.3,-.2,.1,-.4));pair=Morse(.2,1.3,1.1,3.5)
    for mode in ('none','energy_shift','force_shift'):
        p=GapsysCoulomb(.3,2.,2.,cutoff=3.5,cutoff_mode=mode)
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


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);base=replace(system(),cell=Cell((8.,9.,10.),(.6,-.3,.4)),charges=(.3,-.2,.1,-.4));records=[]
    for i,(skew,lam,alpha,sigma,dt,diel) in enumerate(product((False,True),(0.,.01,.3,1.),(.5,2.5),(.2,1.),(.001,.004),(1.,1.7))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));p=GapsysCoulomb(lam,alpha,sigma,diel,cutoff=3.5);records.append(compare(args,'source-'+str(i),s,p,dt=dt))
    for i,(skew,alpha,sigma,lam,diel) in enumerate(product((False,True),(.5,2.5),(.2,1.),(.3,.8),(1.,1.7))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));records.append(compare(args,'typed-'+str(i),s,GapsysCoulomb(lam,alpha,sigma,diel,cutoff=3.5),typed=True))
    for i,(skew,typed,diel) in enumerate(product((False,True),(False,True),(1.,1.7))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));records.append(compare(args,'weighted-'+str(i),s,GapsysCoulomb(.3,2.5,1.,diel,cutoff=3.5),typed=typed,weighted=True))
    for i,(skew,typed,weighted) in enumerate(product((False,True),(False,True),(False,True))):
        s=base if skew else replace(base,cell=Cell(base.cell.lengths));records.append(compare(args,'combined-'+str(i),s,GapsysCoulomb(.3,2.5,cutoff=3.5),typed=typed,weighted=weighted,combined=True))
    for i,(skew,lam,diel) in enumerate(product((False,True),(0.,.3,1.),(1.,1.7))):
        s=replace(base,positions=tuple(tuple(v/2 for v in row) for row in base.positions),cell=Cell((3.1,3.6,4.2),(.31,-.21,.11) if skew else (0.,)*3));records.append(compare(args,'primitive-'+str(i),s,GapsysCoulomb(lam,1.,1.,diel,cutoff=3.5),replicated=True,steps=0))
    audits=[]
    for i,(p,r,q) in enumerate(((GapsysCoulomb(radius_scale=1e-200,dielectric=1e200),1e-201,(.3,-.2)),(GapsysCoulomb(activation=1.,radius_scale=3.),2.55,(.3,-.2)),(GapsysCoulomb(),0.,(0.,1.)))):
        s=State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((8.,9.,10.)),charges=q);audits.append(compare(args,'audit-'+str(i),s,p,steps=0,audit=True))
    cells=Counter(bool(any(r['cell_tilts'])) for r in records)
    if cells[False]!=94 or cells[True]!=94:raise AssertionError(('source geometry coverage',cells))
    native=ensembles(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=records,audits=audits,independent=independent(),native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['source_frames'] for r in records),independent_controls=len(result['independent']),source_audits=len(audits),native_controls=len(native),exact_checkpoints=sum(r['exact_checkpoint'] for r in records)+sum(r['exact_checkpoints'] for r in native))),flush=True)


if __name__=='__main__':main()

"""Constant-force group pulling: source trajectories and independent work."""

import argparse
from dataclasses import asdict,replace
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import Cell,State,GroupPull,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from benchmarks.cell_deformation import native_controls
from tests.test_group_pull import fixture,literal


def compare(args,name,s,p,*,dynamic=False,audit=False):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    def group(name,ids):return 'group '+name+' id '+' '.join(str(s.ids.index(pid)+1) for pid in ids) if ids else 'group '+name+' empty'
    commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group('selected',s.ids if p.particles is None else p.particles)]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if p.second_particles is None:target='tether '+' '.join(format(v,'.17g') if k in p.axes else 'NULL' for k,v in zip('xyz',p.point))+' 0'
    else:
        commands += [group('other',p.second_particles)];target='couple other '+' '.join('NULL' if k not in p.axes else 'auto' if p.direction is None else format(v,'.17g') for k,v in zip('xyz',p.direction or (0.,)*3))+' 0'
    commands += [f'fix pull selected smd cfor {p.force:.17g} '+target,'thermo_style custom step '+' '.join(f'f_pull[{i}]' for i in (1,2,3)),'thermo_modify norm no format float %.17g','thermo 1','timestep .001']
    if dynamic:commands += ['fix motion all nve','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 8']
    else:commands += ['run 0','write_dump all custom owners.dump id xu yu zu vx vy vz fx fy fz modify sort id format float %.17g']
    rows=run_source(args,root,commands,4);source=dump_rows(root/'owners.dump',len(s.ids));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.001,steps=8 if dynamic else 0,pressure=True,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta));maximum=np.zeros(4)
    if len(source)!=len(frames) or len(rows)!=len(frames):raise AssertionError('source group pull frame count')
    for actual,row,f in zip(source,rows,frames):
        current=replace(s,positions=f.positions,velocities=f.velocities);expected=np.asarray((*p.response(current).force,*np.asarray(f.positions).ravel(),*np.asarray(f.velocities).ravel(),*np.asarray(f.forces).ravel()));observed=np.asarray((*row[1:],*actual[:,1:4].ravel(),*actual[:,4:7].ravel(),*actual[:,7:10].ravel()))
        if audit:continue
        maximum=np.maximum(maximum,(np.max(abs(observed[:3]-expected[:3])),np.max(abs(actual[:,1:4]-f.positions)),np.max(abs(actual[:,4:7]-f.velocities)),np.max(abs(actual[:,7:10]-f.forces))))
    if audit:
        difference=not np.all(np.isfinite(source[-1][:,7:10])) or not np.allclose(source[-1][:,7:10],frames[-1].forces,rtol=0,atol=1e-12)
        if not difference:raise AssertionError('source coincidence audit must distinguish the implementations')
    elif max(maximum)>8e-12:raise AssertionError((name,maximum))
    if dynamic:continuation(root/'phase.npz',frames)
    def safe(value):
        if isinstance(value,(list,tuple)):return [safe(v) for v in value]
        return float(value) if np.isfinite(value) else str(value)
    (root/'source.json').write_text(json.dumps(dict(thermo=safe(rows),owners=safe([v.tolist() for v in source])),indent=2)+'\n');(root/'native.json').write_text(json.dumps([dict(step=f.step,positions=f.positions.tolist(),velocities=f.velocities.tolist(),forces=f.forces.tolist(),energy=f.potential_energy) for f in frames],indent=2)+'\n');(root/'model.json').write_text(json.dumps(potential_spec(p),indent=2)+'\n');record=dict(case=name,source_frames=len(source),dynamic=dynamic,source_audit=audit,**dict(zip(('transfer_error','position_error','velocity_error','force_error'),map(float,maximum))),exact_checkpoint=dynamic);print(json.dumps(record),flush=True);return record


def independent():
    records=[];rng=Random(164)
    for i in range(48):
        s=replace(fixture(),masses=tuple(rng.uniform(.1,10.) for _ in range(4)),positions=tuple(tuple(rng.uniform(-3.,3.) for k in range(3)) for j in range(4)));p=GroupPull((.4,-.4)[i%2],particles=(0,1,2),second_particles=(1,2,3) if i%3 else None,direction=(.1,-.2,.3) if i%3==2 else None,axes=('xyz','xz','y')[i%3]);r=evaluate(s,(p,));response=p.response(s);energy,distance,transfer,forces=literal(s,p);error=max(abs(r.energy-energy),abs(response.distance-distance),max(abs(a-b) for a,b in zip(response.force,transfer)),max(abs(a-b) for row,target in zip(r.forces,forces) for a,b in zip(row,target)))
        if error>5e-15:raise AssertionError(('100-digit group pull',i,error))
        records.append(dict(case='100-digit',index=i,error=error))
    for coupled in (False,True):
        s=State((0,1),(2.,3.),((2.,2.,2.),(3.,2.,2.)),((.1,0.,0.),)*2,Cell((8.,)*3));p=GroupPull(.4,point=(0.,2.,2.),axes='x') if not coupled else GroupPull(.4,particles=(0,),second_particles=(1,),axes='x');f=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(p,),dt=.001,steps=80))[-1];t=.08;expected=tuple(row[0]+.1*t+(-.4/5 if not coupled else .4/2 if i==0 else -.4/3)*t*t/2 for i,row in enumerate(s.positions));error=max(abs(row[0]-value) for row,value in zip(f.positions,expected))
        if error>5e-14:raise AssertionError(('closed uniform center acceleration',coupled,error))
        records.append(dict(case='closed uniform acceleration',coupled=coupled,error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[]
    for shape,geometry,mode,axes,force,dynamic in product(('point','sphere','body'),('orthogonal','skew','unwrapped'),('tether','radial','fixed'),('xyz','xz','y'),(.4,-.4),(False,True)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        p=GroupPull(force,point=(.1,-.2,.3) if mode=='tether' else (0.,)*3,particles=s.ids[:2],second_particles=s.ids[2:] if mode!='tether' else None,axes=axes,direction=(.1,-.2,.3) if mode=='fixed' else None);records.append(compare(args,f'{shape}-{geometry}-{mode}-{axes}-{force}-{dynamic}',shaped(s,shape),p,dynamic=dynamic))
    s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((8.,)*3));audits=[compare(args,'audit-coincident-tether',s,GroupPull(.4),audit=True)]
    s=State((0,1),(1.,)*2,((0.,0.,0.),(1e-6,0.,0.)),((0.,)*3,)*2,Cell((8.,)*3));audits.append(compare(args,'audit-small-coupling',s,GroupPull(.4,particles=(0,),second_particles=(1,)),audit=True));native=[]
    for mode in ('tether','radial','fixed'):
        p=GroupPull(.1,particles=(0,1),second_particles=(2,3) if mode!='tether' else None,direction=(.1,.2,.3) if mode=='fixed' else None,axes='xz',virial_mode='position');out=args.out;args.out=out/('native-'+mode);args.out.mkdir(parents=True,exist_ok=True);native.extend(native_controls(args,control=p));args.out=out
    result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=records,audits=audits,independent=independent(),native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(v['source_frames'] for v in records),independent=len(result['independent']),native_controls=len(native),source_audits=len(audits))),flush=True)


if __name__=='__main__':main()

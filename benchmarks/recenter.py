#!/usr/bin/env python3
"""Recenter source force-phase paths, coordinate reports and exact native continuations."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import (State,Cell,Recenter,ParticleSprings,NoseHoover,Langevin,
    AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import write_data as write_points
from benchmarks.sphere_contacts import write_data as write_spheres
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.mdr import continuation


def sample(shape='point',geometry='orthogonal'):
    state=State((0,1,2,3),(1.,2.,3.,4.),((1.,2.,3.),(2.,3.,4.),(3.,4.,2.),(4.,2.,1.)),((.03,.02,-.01),(-.01,.03,.02),(.02,-.02,.01),(-.03,-.01,-.02)),Cell((8.,9.,10.),(.6,-.4,.3) if geometry.startswith('skew') else (0.,)*3),types=(1,2,3,4))
    if 'winding' in geometry:state=replace(state,positions=tuple(tuple(x+d for x,d in zip(row,state.cell.cartesian((i*3,-i*2,i)))) for i,row in enumerate(state.positions)))
    return replace(state,radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4) if shape=='sphere' else state


def center(state,ids):
    rows=[i for i,pid in enumerate(state.ids) if pid in ids];m=np.asarray([state.masses[i] for i in rows]);return tuple(np.asarray([state.positions[i] for i in rows]).T@m/m.sum())


def compare(args,shape,geometry,selection,shift,units,mask,stiffness,dt,bath='nve'):
    name=f'{shape}-{geometry}-{selection}-{shift}-{units}-{mask}-k{stiffness}-dt{dt}-{bath}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);state=sample(shape,geometry)
    if shape=='sphere':write_spheres(root/'system.data',state);style='sphere'
    else:write_points(root/'system.data',state,{});style='full'
    ids=state.ids if selection=='all' else state.ids[::2];m=center(state,ids);desired=(m[0]+.02,m[1]-.01,m[2]+.03);spacing=(.5,2.,1.);lx,ly,lz=state.cell.lengths;xy,xz,yz=state.cell.tilts;bounds=((min(0.,xy,xz,xy+xz),lx+max(0.,xy,xz,xy+xz)),(min(0.,yz),ly+max(0.,yz)),(0.,lz));target=tuple((value-bounds[k][0])/(bounds[k][1]-bounds[k][0]) if units=='fraction' else value/spacing[k] if units=='lattice' else value for k,value in enumerate(desired))
    if mask=='x':target=(target[0],None,None)
    elif mask=='initial':target=('initial',target[1],None)
    shifted=None if shift=='default' else state.ids if shift=='all' else state.ids[1::2] if shift=='other' else ();control=Recenter.from_state(state,target=target,particles=ids,shift_particles=shifted,units=units,lattice_spacing=spacing);models=[control];commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .3 nsq','neigh_modify every 1 delay 0 check no','group selected id '+' '.join(str(i+1) for i in ids)]
    if shape=='sphere':commands.extend(f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(state.masses,1))
    if stiffness:models.insert(0,ParticleSprings.from_state(state,stiffness=stiffness));commands.extend([f'fix spring all spring/self {stiffness:.17g}','fix_modify spring energy yes'])
    if units=='lattice':commands.append('lattice sc 1 spacing .5 2 1')
    options={}
    if bath=='nvt':commands.extend(['compute thermal all temp','compute_modify thermal extra/dof 0','fix evolve all nvt temp .1 .1 .3','fix_modify evolve temp thermal']);options['nvt']=NoseHoover(.1,.3)
    elif bath=='npt-z':commands.extend(['compute thermal all temp','compute_modify thermal extra/dof 0','compute tensor all pressure thermal','fix evolve all npt temp .1 .1 .3 z .001 .001 1 mtk no tchain 1 pchain 1 fixedpoint 0 0 0','fix_modify evolve temp thermal press tensor']);options['npt']=AxisNPT(.1,.001,.3,1.,axes=('z',),mtk=False)
    else:commands.append('fix evolve all nve')
    if shift=='other':commands.append('group shifted id 2 4')
    if shift=='empty':commands.append('group shifted empty')
    shifted_command='' if shift=='default' else ' shift all' if shift=='all' else ' shift shifted';text=' '.join('NULL' if value is None else 'INIT' if value=='initial' else format(value,'.17g') for value in target);commands.extend(['fix middle selected recenter '+text+' units '+units+shifted_command,f'timestep {dt:.17g}','thermo_style custom step pe ke pxx pyy pzz pxy pxz pyz f_middle f_middle[1] f_middle[2] f_middle[3]','thermo_modify norm no format float %.17g','thermo 1','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 8']);source=run_source(args,root,commands,width=13);owners=dump_rows(root/'owners.dump',4);calls=[];original=Recenter.response
    def recorded(self,state):
        result=original(self,state)
        if self is control:calls.append(result)
        return result
    try:
        Recenter.response=recorded;frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,radii=state.radii,angular_velocities=state.angular_velocities,potentials=models,dt=dt,steps=8,pressure=True,**options))
    finally:Recenter.response=original
    if len(frames)!=len(source) or len(owners)!=len(source) or len(calls)!=8:raise AssertionError('recenter event/trajectory count')
    error=np.zeros(6)
    for i,(frame,row,atoms) in enumerate(zip(frames,source,owners)):
        event=calls[i-1] if i else None;report=(event.distance,*event.displacement) if event else (0.,)*4;error=np.maximum(error,[np.max(abs(frame.positions-atoms[:,1:4])),np.max(abs(frame.velocities-atoms[:,4:7])),np.max(abs(frame.forces-atoms[:,7:10])),abs(frame.potential_energy-row[1]),np.max(abs(np.asarray(frame.pressure_tensor)-row[3:9])),np.max(abs(np.asarray(report)-row[9:13]))])
    if not np.isfinite(error).all() or max(error)>2e-10:raise AssertionError(('matched recenter source trace',name,error))
    continuation(root/'phase.npz',frames,mid=4);(root/'native.json').write_text(json.dumps(dict(positions=[f.positions.tolist() for f in frames],velocities=[f.velocities.tolist() for f in frames],reports=[dict(center=e.center,target=e.target,shift=e.displacement,distance=e.distance) for e in calls]),indent=2)+'\n');row=dict(case=name,frames=len(frames),max_position_error=float(error[0]),max_velocity_error=float(error[1]),max_force_error=float(error[2]),max_energy_error=float(error[3]),max_pressure_error=float(error[4]),max_shift_report_error=float(error[5]),exact_restart=True);print(json.dumps(row),flush=True);return row


def native_controls(args):
    from tests.test_projected_minimization import system
    from matterweave import GroupTorqueDrive
    records=[];baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93))),('npt-z',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    for shape in ('point','sphere','body','mixed'):
        reference,state,spring=system(shape);control=Recenter.from_state(state,target=('initial',.3,None),units='fraction',particles=(0,2),shift_particles=state.ids);models=[spring,GroupTorqueDrive((.001,-.002,.003)),control]
        for name,options in baths:
            frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,radii=state.radii,angular_velocities=state.angular_velocities,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=models,dt=.0001,steps=8,pressure=True,**options));continuation(args.out/(shape+'-'+name+'.npz'),frames,mid=4)
            for frame in frames[1:]:
                current=frame.settings.cell or Cell(frame.settings.box);yz=current.tilts[2];wanted=min(0.,yz)+.3*(current.lengths[1]+abs(yz));actual=sum(state.masses[i]*frame.positions[i,1] for i in (0,2))/sum(state.masses[i] for i in (0,2))
                if abs(actual-wanted)>2e-14:raise AssertionError(('native active-cell recenter target',shape,name,actual,wanted))
            records.append(dict(case=shape+'-'+name,frames=len(frames),current_cell_target_checked=True,exact_restart=True))
    return records


def independent():
    from decimal import Decimal,localcontext
    from random import Random
    from matterweave.core import velocity_verlet
    records=[];rng=Random(124)
    for index in range(24):
        masses=tuple(rng.uniform(.3,4.) for _ in range(4));positions=tuple(tuple(rng.uniform(.5,5.) for _ in range(3)) for _ in range(4));state=State(range(4),masses,positions,((.1,.2,.3),)*4,Cell((8.,9.,10.),(.6,-.4,.3)));ids=(0,2) if index%2 else (0,1,2,3);shifted=state.ids if index%3 else ids;units=('box','lattice','fraction')[index%3];spacing=(.5,2.,1.);values=tuple(rng.uniform(.1,.8) if units=='fraction' else rng.uniform(.5,4.) for _ in range(3));target=(values[0],None,values[2]) if index%2 else ('initial',values[1],None);model=Recenter.from_state(state,target=target,particles=ids,shift_particles=shifted,units=units,lattice_spacing=spacing);out=model.response(state)
        with localcontext() as context:
            context.prec=100;D=Decimal;total=sum(D(masses[i]) for i in ids);com=tuple(sum(D(masses[i])*D(positions[i][k]) for i in ids)/total for k in range(3));xy,xz,yz=map(D,state.cell.tilts);lx,ly,lz=map(D,state.cell.lengths);bounds=((min(D(0),xy,xz,xy+xz),lx+max(D(0),xy,xz,xy+xz)),(min(D(0),yz),ly+max(D(0),yz)),(D(0),lz));desired=tuple(com[k] if v is None else D(float(com[k])) if v=='initial' else bounds[k][0]+D(v)*(bounds[k][1]-bounds[k][0]) if units=='fraction' else D(v)*D(spacing[k]) if units=='lattice' else D(v) for k,v in enumerate(target));delta=tuple(a-b for a,b in zip(desired,com));expected=tuple(tuple(float(D(x)+delta[k]) if i in shifted else x for k,x in enumerate(row)) for i,row in enumerate(positions));distance=float(sum(v*v for v in delta).sqrt())
        error=float(np.max(abs(np.asarray(expected)-out.state.positions)));distance_error=abs(distance-out.distance)
        if max(error,distance_error)>2e-14 or out.state.velocities!=state.velocities:raise AssertionError('100-digit mass center and common displacement')
        records.append(dict(case='100-digit-mass-center-shift',index=index,units=units,max_position_error=error,distance_error=distance_error))
    for index in range(24):
        mass=rng.uniform(.3,4.);k=rng.uniform(.2,2.);initial=rng.uniform(.5,2.);target=rng.uniform(.5,2.);v=rng.uniform(-.3,.3);dt=(.001,.003)[index%2];steps=8;reference=State((0,),(mass,),((0.,0.,0.),),((v,0.,0.),));state=replace(reference,positions=((initial,0.,0.),));model=Recenter((target,None,None));frames=list(velocity_verlet(state,[ParticleSprings.from_state(reference,stiffness=k),model],dt,steps));error=0.
        for n,(after,eval_out) in enumerate(frames[1:],1):
            wanted=v-dt*k*(initial+target)/(2*mass)-(n-1)*dt*k*target/mass;error=max(error,abs(after.velocities[0][0]-wanted),abs(eval_out.forces[0][0]+k*target),abs(eval_out.energy-.5*k*target*target))
            if after.positions[0][0]!=target:raise AssertionError('closed pre-force coordinate control')
        if error>2e-14:raise AssertionError('closed recenter force/kick trajectory')
        records.append(dict(case='closed-pre-force-spring-kicks',index=index,steps=steps,max_field_error=error))
    return records


def audits(args):
    import subprocess
    records=[]
    for name,masses,positions,cell in (('mass-sum-overflow',(1e308,1e308),((1.,0.,0.),(3.,0.,0.)),Cell((8.,9.,10.))),('displacement-square-overflow',(1.,),((0.,0.,0.),),Cell((8.,9.,10.)))):
        root=args.out/('audit-'+name);root.mkdir(parents=True,exist_ok=True);count=len(masses);state=State(range(count),masses,positions,((0.,)*3,)*count,cell,types=tuple(range(1,count+1)));write_points(root/'system.data',state,{});cut=.1;target=1e200 if name=='displacement-square-overflow' else 0.;commands=['units lj','atom_style full','boundary p p p','read_data system.data',f'pair_style zero {cut:.17g}','pair_coeff * *',f'neighbor {cut/10:.17g} nsq','neigh_modify once yes','fix evolve all nve',f'fix middle all recenter {target:.17g} NULL NULL units box','thermo_style custom step f_middle f_middle[1]','thermo_modify norm no format float %.17g','thermo 1','run 1','write_dump all custom final.dump id xu yu zu modify sort id format float %.17g'];(root/'in.run').write_text('\n'.join(commands)+'\n');done=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(done.stdout+done.stderr);out=Recenter((target,None,None)).response(state);text=done.stdout.lower();table=[]
        for line in done.stdout.splitlines():
            words=line.split()
            if len(words)==3 and words[0].isdigit():
                try:table.append(tuple(map(float,words)))
                except ValueError:pass
        source_distance=table[-1][1] if table else None
        if name=='mass-sum-overflow':
            if source_distance is None or not np.isnan(source_distance):raise AssertionError('source raw mass contractions must overflow in this audit')
            if out.state.positions!=((-1.,0.,0.),(1.,0.,0.)):raise AssertionError('native finite center survives overflowing total mass')
        elif source_distance is None or not np.isinf(source_distance) or out.distance!=1e200:raise AssertionError('scaled native displacement magnitude survives source squared norm overflow')
        records.append(dict(case=name,source_returncode=done.returncode,source_distance=str(source_distance),source_has_nan=bool(np.isnan(source_distance)),source_has_inf=bool(np.isinf(source_distance)),native_positions=out.state.positions,native_distance=out.distance))
    return records


def extra_native_controls(args):
    from matterweave import MDRContact,PlaneRegion,ChargeDynamics,ChargeEquilibration,BlockRegion,MovingRegion
    from matterweave.native import potential_spec
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    records=[];contact=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((PlaneRegion(),None),));control=Recenter((2.5,2.,None));frames=list(periodic_md(((2.,2.,.5001),(3.,2.,.5001)),((.01,.02,-.4),(-.01,-.02,-.3)),Cell((8.,)*3,periodic=(False,)*3),masses=(1.,2.),radii=(.5,)*2,angular_velocities=((.1,.2,.3),)*2,potentials=[contact,control],dt=.0005,steps=12,pressure=True));continuation(args.out/'mdr-control.npz',frames,mid=3);records.append(dict(case='active-mdr-coordinate-control',frames=len(frames),exact_restart=True))
    q=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);control=Recenter((2.8,None,None));frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,0.,0.),(.05,0.,0.)),Cell((8.,)*3),masses=(1.,)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[q,control],dt=.0005,steps=12,pressure=True));continuation(args.out/'charge-control.npz',frames,mid=3);records.append(dict(case='dynamic-charge-coordinate-control',frames=len(frames),exact_restart=True))
    state=sample();region=MovingRegion(BlockRegion((.5,1.5,1.,3.,2.,4.)),displacement=('.2*s',0.,0.));control=Recenter.from_state(state,target=('initial',None,None),region=region,shift_particles=state.ids);root=args.out/'deleted-protocol';root.mkdir(parents=True,exist_ok=True);path=root/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[potential_spec(control)],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=root/'phase.npz';save_checkpoint(saved,frames[7]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[7:]):raise AssertionError('absolute-clock recenter protocol count')
    for a,b in zip(after,frames[7:]):
        for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('absolute-clock recenter protocol pressure phase')
    records.append(dict(case='deleted-input-absolute-region-protocol',frames=len(frames),exact_restart=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);records=[]
    for values in product(('point','sphere'),('orthogonal','skew'),('all','half'),('default','all'),('box','lattice','fraction'),('x','all','initial'),(0.,.7),(.001,.003)):records.append(compare(args,*values))
    for geometry,shift,units,stiffness in product(('orthogonal','skew'),('other','empty'),('box','lattice','fraction'),(0.,.7)):records.append(compare(args,'point',geometry,'half',shift,units,'all',stiffness,.001))
    for bath,units,mask,dt in product(('nvt','npt-z'),('box','fraction'),('x','initial'),(.001,.003)):records.append(compare(args,'point','orthogonal','half','all',units,mask,.7,dt,bath))
    for shape,geometry,units in product(('point','sphere'),('orthogonal-winding','skew-winding'),('box','fraction')):records.append(compare(args,shape,geometry,'half','all',units,'initial',.7,.003))
    native=native_controls(args);native.extend(extra_native_controls(args));checks=independent();source_audits=audits(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,native_controls=native,independent=checks,source_audits=source_audits);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(row['frames'] for row in records),native_controls=len(native),exact_continuations=len(records)+len(native))),flush=True)


if __name__=='__main__':main()

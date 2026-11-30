#!/usr/bin/env python3
"""Active center forces versus unchanged source, decimal oracles and exact restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import hypot
from pathlib import Path
import platform

import numpy as np

from matterweave import SelfPropulsion,Cell,State,evaluate,velocity_verlet
from matterweave.array_md import periodic_md
from matterweave.rotation import matrix
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.extxyz_export import motion
from benchmarks.mdr import continuation
from tests.test_heat_exchange import fixture
from tests.test_projected_minimization import system


MOMENTS=((1,1.,0.,0.),(2,0.,2.,0.),(3,0.,0.,-.5),(4,1.,-2.,3.))


def prepare(args,root,s,model,dt):
    root.mkdir(parents=True,exist_ok=True);chosen=s.ids if model.particles is None else model.particles
    if model.mode=='dipole':
        commands=['units lj','atom_style dipole','boundary p p p','atom_modify sort 0 0.0','region box prism 0 8 0 8 0 8 '+' '.join(map(str,s.cell.tilts))+' units box','create_box 4 box']
        for i,(position,mass,velocity) in enumerate(zip(s.positions,s.masses,s.velocities),1):commands += [f'create_atoms {i} single '+' '.join(format(v,'.17g') for v in position)+' units box',f'mass {i} {mass:.17g}',f'set atom {i} vx {velocity[0]:.17g} vy {velocity[1]:.17g} vz {velocity[2]:.17g}',f'set atom {i} dipole '+' '.join(format(v,'.17g') for v in dict((row[0],row[1:]) for row in model.dipoles)[i])]
        style='dipole'
    else:
        style=write_data(root/'system.data',s);commands=['units lj','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data']
        if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += ['pair_style zero .1','pair_coeff * *','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes',('group selected id '+' '.join(str(pid+1) for pid in chosen)) if chosen else 'group selected empty']
    if s.semiaxes is not None:
        finite=[str(i+1) for i,axes in enumerate(s.semiaxes) if any(axes)];commands += ['group bodies id '+' '.join(finite),'group points subtract all bodies','fix integrate bodies nve/asphere','fix translate points nve']
    else:commands += ['fix integrate all '+('nve/sphere' if s.radii is not None else 'nve')]
    command='fix drive selected propel/self '+model.mode+' '+format(model.magnitude,'.17g')
    if model.mode=='quat':command+=' qvector '+' '.join(format(v,'.17g') for v in model.direction)
    commands += [command,'fix_modify drive virial '+('yes' if model.virial_mode=='position' else 'no'),'timestep '+format(dt,'.17g'),'thermo 1','thermo_style custom step pe press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump samples all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify samples sort id format float %.17g','run 8'];return commands


def compare(args,name,s,model,dt):
    root=args.out/name;commands=prepare(args,root,s,model,dt);rows=run_source(args,root,commands,9);owners=dump_rows(root/'owners.dump',4);frames=motion(s,[model],{},steps=8) if dt==.0002 else list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=[model],dt=dt,steps=8,pressure=True));maximum=np.zeros(5);reports=[]
    if len(rows)!=9 or len(owners)!=9:raise AssertionError('active source frame count')
    for row,raw,frame in zip(rows,owners,frames):
        # Source fixes tally F_x*r_y etc.; native pressure uses r_x*F_y.
        # Convert only that known active-force moment, leaving the actual
        # source kinetic tensor, diagonals and pressure normalization intact.
        adjustment=np.zeros(6)
        if model.virial_mode=='position':
            for k,(a,b) in enumerate(((0,1),(0,2),(1,2)),3):adjustment[k]=sum(r[a]*f[b]-f[a]*r[b] for r,f in zip(raw[:,1:4],raw[:,7:10]))/s.cell.volume
        observed=np.asarray(row[3:])+adjustment
        maximum=np.maximum(maximum,(np.max(abs(raw[:,1:4]-frame.positions)),np.max(abs(raw[:,4:7]-frame.velocities)),np.max(abs(raw[:,7:10]-frame.forces)),abs(row[1]-frame.potential_energy),max(abs(row[2]-frame.pressure_tensor.scalar),float(np.max(abs(observed-np.asarray(frame.pressure_tensor)))))))
        reports.append(dict(step=frame.step,positions=frame.positions.tolist(),velocities=frame.velocities.tolist(),forces=frame.forces.tolist(),pressure=frame.pressure_tensor,source_to_native_pressure_adjustment=adjustment.tolist()))
    if not np.isfinite(maximum).all() or max(maximum)>3e-12:raise AssertionError((name,maximum))
    continuation(root/'phase.npz',frames,mid=4);(root/'native.json').write_text(json.dumps(reports,indent=2)+'\n');record=dict(case=name,frames=len(frames),max_position=float(maximum[0]),max_velocity=float(maximum[1]),max_force=float(maximum[2]),max_energy=float(maximum[3]),max_pressure_after_convention_conversion=float(maximum[4]),exact_restart=True);print(json.dumps(record),flush=True);return record


def source_controls(args):
    records=[]
    for mode,shape,skew,subset,magnitude,virial,dt in product(('velocity','quat','dipole'),('point','sphere','body','mixed'),(False,True),(False,True),(-.03,0.,.04),('none','position'),(.0001,.0003)):
        if mode=='quat' and shape not in ('body','mixed') or mode=='dipole' and shape!='point':continue
        s=fixture() if shape=='point' else shaped(fixture(),shape);s=replace(s,types=(1,2,3,4),cell=Cell((8.,)*3,(.3,-.2,.1) if skew else (0.,)*3))
        if s.semiaxes is not None:s=replace(s,angular_momenta=((0.,)*3,)*4)
        ids=(1,3) if subset else s.ids
        if mode=='quat':ids=tuple(pid for pid in ids if any(s.semiaxes[pid]))
        model=SelfPropulsion(magnitude,mode=mode,particles=ids,virial_mode=virial,**(dict(direction=(1.,2.,-3.)) if mode=='quat' else dict(dipoles=MOMENTS) if mode=='dipole' else {}));name='-'.join(map(str,(mode,shape,int(skew),int(subset),magnitude,virial,dt)));records.append(compare(args,name,s,model,dt))
    return records


def independent(args):
    rows=[];rng=np.random.default_rng(6502)
    for mode,index in product(('velocity','dipole','quat'),range(12)):
        velocity=rng.normal(size=3)*10.**(-200+index*36);position=rng.uniform(-2.,2.,size=3);s=State((0,),(1.,),(position,),(velocity,),types=(1,));options={}
        if mode=='dipole':options=dict(dipoles=((1,*map(float,rng.normal(size=3))),))
        if mode=='quat':
            q=tuple(map(float,rng.normal(size=4)));s=replace(s,semiaxes=((.4,.5,.6),),quaternions=(q,));options=dict(direction=tuple(map(float,rng.normal(size=3)*10.**(-200+index*36))))
        model=SelfPropulsion(.3,mode=mode,speed_threshold=0.,**options);actual=evaluate(s,[model],virial=True)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal
            if mode=='velocity':vector=list(map(D,s.velocities[0]));norm=sum(v*v for v in vector).sqrt();wanted=[D(.3)*v/norm for v in vector]
            elif mode=='dipole':wanted=[D(.3)*D(v) for v in model.dipoles[0][1:]]
            else:
                vector=list(map(D,model.direction));norm=sum(v*v for v in vector).sqrt();w,x,y,z=map(D,s.quaternions[0]);rotation=((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)),(2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)),(2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)));wanted=[D(.3)*sum(r*v for r,v in zip(row,vector))/norm for row in rotation]
            force=tuple(map(float,wanted));power=float(sum(D(v)*f for v,f in zip(s.velocities[0],wanted)))
        error=max(abs(a-b) for a,b in zip(force,actual.forces[0]));power_error=abs(model.mechanical_power(s)-power)/max(1.,abs(power))
        if error>4e-15 or power_error>4e-15:raise AssertionError(('decimal active-force oracle',mode,index,error,power_error))
        rows.append(dict(case=mode+'-decimal-'+str(index),force_error=error,relative_power_error=power_error))
    for index in range(24):
        speed=.2+.03*index;magnitude=.01 if index%2 else -.01;mass=1.+index/7;s=State((0,),(mass,),((1.,2.,3.),),((speed,0.,0.),));model=SelfPropulsion(magnitude);dt=.001;steps=10+index;state=list(velocity_verlet(s,[model],dt,steps))[-1][0]
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;t=D(dt)*steps;acceleration=D(magnitude)/D(mass);wanted_x=float(D(1)+D(speed)*t+acceleration*t*t/2);wanted_v=float(D(speed)+acceleration*t)
        error=max(abs(state.positions[0][0]-wanted_x),abs(state.velocities[0][0]-wanted_v))
        if error>2e-14:raise AssertionError(('closed active flight',index,error))
        rows.append(dict(case='closed-active-flight-'+str(index),steps=steps,max_error=error))
    return rows


def native_controls(args):
    from matterweave import NoseHoover,Langevin,IsotropicNPT,AnisotropicNPT,AxisNPT,TriclinicNPT,StressNPT
    baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,23))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('axis',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('triclinic',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    records=[]
    for shape,mode,(name,options) in product(('point','sphere','body','mixed'),('velocity','dipole','quat','body-dipole'),baths):
        if mode in ('quat','body-dipole') and shape not in ('body','mixed'):continue
        reference,s,spring=system(shape);ids=tuple(pid for pid,axes in zip(s.ids,s.semiaxes) if any(axes)) if mode in ('quat','body-dipole') else s.ids;model=SelfPropulsion(.01,mode='dipole' if mode=='body-dipole' else mode,particles=ids,virial_mode='position',**(dict(direction=(1.,2.,-3.)) if mode=='quat' else dict(dipoles=((1,1.,-.2,.3),(2,-.1,.5,.8)),dipole_frame='body' if mode=='body-dipole' else 'world') if mode in ('dipole','body-dipole') else {}));frames=motion(s,[spring,model],options);root=args.out/(shape+'-'+mode+'-'+name);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=4)
        if any(f.extended_energy is not None for f in frames):raise AssertionError('driven active system cannot report a conserved extended energy')
        row=dict(case=root.name,frames=len(frames),exact_restart=True,extended_energy_disabled=True);records.append(row);print(json.dumps(row),flush=True)
    return records


def extra_native_controls(args):
    from matterweave import MDRContact,PlaneRegion,ChargeDynamics,ChargeEquilibration,BlockRegion,MovingRegion,Rattle,NoseHoover,Langevin
    from matterweave.native import potential_spec
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    records=[];contact=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((PlaneRegion(),None),));control=SelfPropulsion(.01,virial_mode='position');frames=list(periodic_md(((2.,2.,.5001),(3.,2.,.5001)),((.01,.02,-.4),(-.01,-.02,-.3)),Cell((8.,)*3,periodic=(False,)*3),masses=(1.,2.),radii=(.5,)*2,angular_velocities=((.1,.2,.3),)*2,potentials=[contact,control],dt=.0005,steps=12,pressure=True));continuation(args.out/'mdr-control.npz',frames,mid=3);records.append(dict(case='active-mdr-propulsion',frames=len(frames),exact_restart=True))
    q=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,0.,0.),(.05,0.,0.)),Cell((8.,)*3),masses=(1.,)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[q,control],dt=.0005,steps=12,pressure=True));continuation(args.out/'charge-control.npz',frames,mid=3);records.append(dict(case='dynamic-charge-propulsion',frames=len(frames),exact_restart=True))
    constraint=Rattle(((0,1,1.),))
    for name,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,31)))):
        frames=list(periodic_md(((2.,2.,2.),(3.,2.,2.)),((.01,.02,.03),)*2,Cell((8.,)*3),masses=(1.,2.),potentials=[control],constraints=constraint,dt=.0005,steps=12,pressure=True,**options));continuation(args.out/('constrained-'+name+'.npz'),frames,mid=3);records.append(dict(case='constrained-'+name,frames=len(frames),exact_restart=True))
    state=replace(fixture(),step=0);region=MovingRegion(BlockRegion((0.,2.7,0.,8.,0.,8.)),displacement=('.2*s',0.,0.));control=SelfPropulsion(.1,region=region);root=args.out/'deleted-protocol';root.mkdir(parents=True,exist_ok=True);path=root/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[potential_spec(control)],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));first=list(velocity_verlet(state,[control],.001,5));second=list(velocity_verlet(first[-1][0],[control],.002,7));expected=first+second
    for (a,out),b in zip(expected,frames):
        np.testing.assert_allclose(a.positions,b.positions,rtol=0,atol=2e-14);np.testing.assert_allclose(a.velocities,b.velocities,rtol=0,atol=2e-14);np.testing.assert_allclose(out.forces,b.forces,rtol=0,atol=2e-14)
    saved=root/'phase.npz';save_checkpoint(saved,frames[7]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[7:]) or len(expected)!=len(frames):raise AssertionError('absolute-clock active protocol count')
    for a,b in zip(after,frames[7:]):
        for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('absolute-clock active protocol pressure phase')
    records.append(dict(case='deleted-input-absolute-region-protocol',frames=len(frames),exact_restart=True,absolute_clock_scalar_oracle=True));return records


def audits(args):
    rows=[]
    for mode in ('velocity','quat'):
        root=args.out/('audit-'+mode+'-squared-norm');root.mkdir(parents=True,exist_ok=True);commands=['units lj','atom_style '+('atomic' if mode=='velocity' else 'ellipsoid'),'region box block 0 8 0 8 0 8','create_box 1 box','create_atoms 1 single 1 2 3 units box']
        if mode=='velocity':commands+=['mass 1 1','set atom 1 vx 1e308 vy 1e308 vz 1e308']
        else:commands+=['set atom 1 shape 1 1 1','set atom 1 mass 1']
        commands+=['pair_style zero .1','pair_coeff * *','fix drive all propel/self '+mode+' 1'+(' qvector 1e308 1e308 0' if mode=='quat' else ''),'thermo_style custom step pe','thermo_modify norm no','run 0','write_dump all custom owners.dump id fx fy fz modify sort id format float %.17g'];run_source(args,root,commands,2);source=dump_rows(root/'owners.dump',1)[0][0,1:];s=State((0,),(1.,),((1.,2.,3.),),((1e308,1e308,1e308),) if mode=='velocity' else ((0.,)*3,),semiaxes=((.5,.5,.5),) if mode=='quat' else None);model=SelfPropulsion(1.,mode=mode,**(dict(direction=(1e308,1e308,0.)) if mode=='quat' else {}));native=evaluate(s,[model]).forces[0]
        if np.any(source) or not any(native) or not all(np.isfinite(native)):raise AssertionError('actual source normalization audit')
        row=dict(case=root.name,source_force=source.tolist(),native_force=native,source_returncode=0);(root/'comparison.json').write_text(json.dumps(row,indent=2)+'\n');rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=source_controls(args);checks=independent(args);native=native_controls(args);native.extend(extra_native_controls(args));separate=audits(args);result=dict(source_revision='06428256f980b63d014d81b9ad973a6141976a1b',python=platform.python_version(),numpy=np.__version__,source_controls=source,independent=checks,native_controls=native,separate_source_audits=separate);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(x['frames'] for x in source),independent=len(checks),native_controls=len(native),native_frames=sum(x['frames'] for x in native),separate_source_audits=len(separate),exact_checkpoints=len(source)+len(native))),flush=True)


if __name__=='__main__':main()

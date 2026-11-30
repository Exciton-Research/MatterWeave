#!/usr/bin/env python3
"""Body Brownian source trajectories, decimal recurrences and diffusion laws."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import atan,cos,exp,pi,sin,sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import BrownianBodyIntegrator,State,Cell,UniformField,IntrinsicTorque,DipoleField,SelfPropulsion,SelfAlignment,Morse
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.brownian import continuation,noise_statistics
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.ellipsoids import write_data as write_bodies
from benchmarks.mass_rotation import shaped
from tests.test_heat_exchange import fixture


FORCE=(.03,-.02,.01)
FIELD=(.02,.03,.04)


def sample(shape,skew=False):
    state=shaped(fixture(),'mixed' if shape=='mixed' else 'body')
    if shape=='spherical':state=replace(state,semiaxes=tuple((.2+.05*i,)*3 for i in range(4)))
    return replace(state,types=(1,2,3,4),cell=Cell((8.,)*3,(.3,-.2,.1) if skew else (0.,)*3),step=0)


def params(anisotropic,planar,**options):
    return BrownianBodyIntegrator(1.,(.3,.5,.7) if anisotropic else .7,(.4,.6,.8) if anisotropic else 1.,271828,distribution='none',rotation_axes=(False,False,True) if planar else (True,)*3,**options)


def source_control(args,shape,kind,skew,subset,anisotropic,planar,dt):
    name='-'.join(map(str,(shape,kind,int(skew),int(subset),int(anisotropic),int(planar),dt)));root=args.out/name;root.mkdir(parents=True,exist_ok=True);state=sample(shape,skew);finite=tuple(pid for pid,axes in zip(state.ids,state.semiaxes) if any(axes));selected=finite[::2] if subset else finite;control=params(anisotropic,planar,particles=selected);moments=tuple((i+1,1. if any(axes) else 0.,0.,0.) for i,axes in enumerate(state.semiaxes));models=[UniformField(force=FORCE)]
    if kind=='field':models.append(DipoleField(FIELD,moments))
    else:models.extend((SelfPropulsion(.01,mode='quat',particles=finite,direction=(1.,2.,-3.),virial_mode='none'),SelfAlignment(.02,particles=finite,direction=(1.,2.,-3.))))
    commands=['units lj','atom_style '+('hybrid ellipsoid dipole' if kind=='field' else 'ellipsoid'),'boundary p p p','atom_modify sort 0 0.0','region box prism 0 8 0 8 0 8 '+' '.join(map(str,state.cell.tilts))+' units box','create_box 4 box']
    for i,(position,velocity,mass,axes,momentum) in enumerate(zip(state.positions,state.velocities,state.masses,state.semiaxes,state.angular_momenta),1):
        commands+=['create_atoms '+str(i)+' single '+' '.join(format(v,'.17g') for v in position)+' units box']
        if any(axes):commands+=['set atom '+str(i)+' shape '+' '.join(format(2*v,'.17g') for v in axes),'set atom '+str(i)+' quat 0 0 1 '+format(.2*i*180/pi,'.17g')]
        commands+=['set atom '+str(i)+' mass '+format(mass,'.17g'),'set atom '+str(i)+' vx '+format(velocity[0],'.17g')+' vy '+format(velocity[1],'.17g')+' vz '+format(velocity[2],'.17g'),'set atom '+str(i)+' angmom '+' '.join(format(v,'.17g') for v in momentum)]
        if kind=='field':
            angle=.2*i;moment=(cos(angle),sin(angle),0.) if any(axes) else (0.,)*3;commands+=['set atom '+str(i)+' dipole '+' '.join(format(v,'.17g') for v in moment)]
    commands+=['group selected id '+' '.join(str(pid+1) for pid in selected),'group finite id '+' '.join(str(pid+1) for pid in finite),'pair_style zero .1','pair_coeff * *','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes','fix force all addforce '+' '.join(map(str,FORCE)),'fix_modify force energy yes virial no']
    if kind=='field':commands+=['fix field all efield '+' '.join(map(str,FIELD)),'fix_modify field energy yes virial no']
    else:commands+=['fix drive finite propel/self quat .01 qvector 1 2 -3','fix_modify drive virial no','fix align finite align/self quat .02 qvector 1 2 -3']
    command='fix evolve selected brownian/asphere 1 271828 gamma_t_eigen '+' '.join(map(str,control.friction))+' gamma_r_eigen '+' '.join(map(str,control.rotational_friction))+' rng none'
    if kind=='field':command+=' dipole 1 0 0'
    if planar:command+=' planar_rotation'
    commands+=[command,'timestep '+format(dt,'.17g'),'compute orientation all property/atom quatw quati quatj quatk','thermo 1','thermo_style custom step pe press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump samples all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz tqx tqy tqz c_orientation[1] c_orientation[2] c_orientation[3] c_orientation[4] angmomx angmomy angmomz','dump_modify samples sort id format float %.17g','run 8'];rows=run_source(args,root,commands,9);raw=dump_rows(root/'owners.dump',4);frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=models,integrator=control,dt=dt,steps=8,pressure=True));maximum=np.zeros(8);reports=[]
    if len(rows)!=9 or len(raw)!=9:raise AssertionError('body Brownian source frame count')
    for row,owners,frame in zip(rows,raw,frames):
        q_error=np.max(abs(np.asarray(frame.quaternions)[list(finite)]-owners[list(finite),13:17]));maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10])),np.max(abs(frame.torques-owners[:,10:13])),q_error,np.max(abs(frame.angular_momenta-owners[:,17:20])),abs(frame.potential_energy-row[1]),max(abs(frame.pressure_tensor.scalar-row[2]),np.max(abs(np.asarray(frame.pressure_tensor)-row[3:])))));reports.append(dict(step=frame.step,positions=frame.positions.tolist(),velocities=frame.velocities.tolist(),quaternions=frame.quaternions.tolist(),angular_momenta=frame.angular_momenta.tolist(),forces=frame.forces.tolist(),torques=frame.torques.tolist(),potential=frame.potential_energy,pressure=frame.pressure_tensor))
    if not np.isfinite(maximum).all() or max(maximum)>4e-12:raise AssertionError((name,maximum))
    continuation(root/'phase.npz',frames);(root/'native.json').write_text(json.dumps(reports,indent=2)+'\n');(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,integrator=control.to_dict(),potentials=[potential_spec(m) for m in models],dt=dt,steps=8),indent=2)+'\n');record=dict(case=name,frames=len(frames),exact_random_checkpoint=True,**dict(zip(('max_position','max_velocity','max_force','max_torque','max_quaternion','max_auxiliary_momentum','max_energy','max_pressure'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def source_controls(args):return [source_control(args,*values) for values in product(('body','spherical','mixed'),('field','active'),(False,True),(False,True),(False,True),(False,True),(.0001,.001))]


def rotation(q):
    w,x,y,z=q;return ((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)),(2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)),(2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)))


def independent(args):
    records=[]
    for distribution,index in product(('none','uniform','gaussian'),range(12)):
        state=State((0,),(1.+index,),((1.,2.,3.),),((.1,.2,.3),),Cell((8.,)*3),semiaxes=((.4,.5,.6),),quaternions=((cos(.03*index),0.,0.,sin(.03*index)),),angular_momenta=((.01,.02,.03),));control=BrownianBodyIntegrator(.01*(index+1),(.3,.5,.7),(.4,.6,.8),731+index,rotational_temperature=.015*(index+1),distribution=distribution);force=(.03,-.02,.01);torque=(.01,.02,-.03);dt=.001/(index+1);frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=[UniformField(force=force),IntrinsicTorque(torque)],integrator=control,dt=dt,steps=8,pressure=True));rng=Random(control.seed);maximum=np.zeros(3)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;q=list(map(D,state.quaternions[0]));position=list(map(D,state.positions[0]));h=D(dt);factor=D(24 if distribution=='uniform' else 2);draw=lambda:D(rng.random()-.5) if distribution=='uniform' else D(rng.gauss(0.,1.)) if distribution=='gaussian' else D(0)
            for frame in frames[1:]:
                R=rotation(q);delta=[h*sum(R[k][axis]*D(torque[k]) for k in range(3))/D(gamma)+(factor*D(control.rotational_temperature)*h/D(gamma)).sqrt()*draw() for axis,gamma in enumerate(control.rotational_friction)];w,x,y,z=q;a,b,c=delta;turn=(-x*a-y*b-z*c,w*a+y*c-z*b,w*b+z*a-x*c,w*c+x*b-y*a);raw=[old+change/2 for old,change in zip(q,turn)];norm=sum(v*v for v in raw).sqrt();q=[v/norm for v in raw];body_v=[sum(R[k][axis]*D(force[k]) for k in range(3))/D(gamma)+(factor*D(control.temperature)/(h*D(gamma))).sqrt()*draw() for axis,gamma in enumerate(control.friction)];velocity=[sum(R[k][axis]*body_v[axis] for axis in range(3)) for k in range(3)];position=[x+h*v for x,v in zip(position,velocity)];maximum=np.maximum(maximum,(max(abs(float(v)-actual) for v,actual in zip(position,frame.positions[0])),max(abs(float(v)-actual)/max(1.,abs(float(v))) for v,actual in zip(velocity,frame.velocities[0])),max(abs(float(v)-actual) for v,actual in zip(q,frame.quaternions[0]))))
        if max(maximum)>4e-14:raise AssertionError(('100-digit body Brownian recurrence',distribution,index,maximum))
        records.append(dict(case=distribution+'-decimal-'+str(index),max_position=float(maximum[0]),max_scaled_velocity=float(maximum[1]),max_quaternion=float(maximum[2])))
    for index in range(12):
        dt=.0001*(index+1);gamma=.3+.07*index;control=BrownianBodyIntegrator(0.,1.,gamma,71,distribution='none');frames=list(periodic_md(((1.,2.,3.),),((0.,)*3,),(8.,)*3,masses=1.+index,semiaxes=((.5,)*3,),potentials=[IntrinsicTorque((0.,0.,.2))],integrator=control,dt=dt,steps=12,pressure=True));angle=12*2*atan(dt*.2/(2*gamma));wanted=(cos(angle/2),0.,0.,sin(angle/2));error=float(np.max(abs(frames[-1].quaternions[0]-wanted)))
        if error>3e-15:raise AssertionError('closed normalized-quaternion Euler rotation')
        records.append(dict(case='closed-axis-rotation-'+str(index),max_quaternion=error))
    return records


def rotational_statistics(quaternions,diffusivity,dt,steps,planar):
    director=1-2*(quaternions[:,2]**2+quaternions[:,3]**2);time=dt*steps;expected=exp(-(1 if planar else 2)*diffusivity*time);second=(1+exp(-4*diffusivity*time))/2 if planar else (1+2*exp(-6*diffusivity*time))/3;variance=max(0.,second-expected*expected);bias=5*diffusivity**2*time*dt;mean=float(np.mean(director));bound=6*sqrt(variance/len(director))+bias
    if abs(mean-expected)>bound:raise AssertionError(('rotational diffusion outside six-standard-error plus Euler-bias bound',mean,expected,bound))
    return dict(mean_orientation_correlation=mean,continuum_expected=expected,standard_error=sqrt(variance/len(director)),projection_bias_bound=bias,predefined_error_bound=bound)


def statistical_controls(args):
    records=[];count=512;steps=64;dt=.0001;positions=tuple((1.+(i%8)*.5,1.+((i//8)%8)*.5,1.+(i//64)*.5) for i in range(count));state=State(range(count),(1.,)*count,positions,((0.,)*3,)*count,Cell((8.,)*3),semiaxes=((.3,.4,.5),)*count)
    for distribution,planar,gamma_r in product(('uniform','gaussian'),(False,True),(.4,1.7)):
        tag='diffusion-'+distribution+'-'+str(int(planar))+'-'+str(gamma_r);root=args.out/tag;root.mkdir(parents=True,exist_ok=True);write_bodies(root/'system.data',state);commands=['units lj','atom_style ellipsoid','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes','fix evolve all brownian/asphere .05 271828 gamma_t_eigen .7 .7 .7 gamma_r_eigen '+(' '.join([str(gamma_r)]*3))+' rotation_temp .1 rng '+distribution+(' planar_rotation' if planar else ''),'timestep '+str(dt),'compute orientation all property/atom quatw quati quatj quatk','thermo 64','thermo_style custom step pe','thermo_modify norm no','dump sample all custom 64 owners.dump id xu yu zu c_orientation[1] c_orientation[2] c_orientation[3] c_orientation[4]','dump_modify sample sort id format float %.17g','run 64'];run_source(args,root,commands,2);source=dump_rows(root/'owners.dump',count);control=BrownianBodyIntegrator(.05,.7,gamma_r,271828,rotational_temperature=.1,distribution=distribution,rotation_axes=(False,False,True) if planar else (True,)*3);frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,semiaxes=state.semiaxes,integrator=control,potentials=[],dt=dt,steps=steps,pressure=True));variance=2*.05*steps*dt/.7;native_rot=rotational_statistics(frames[-1].quaternions,.1/gamma_r,dt,steps,planar);source_rot=rotational_statistics(source[-1][:,4:8],.1/gamma_r,dt,steps,planar);native_trans=noise_statistics(frames[-1].positions-np.asarray(positions),variance,distribution,steps);source_trans=noise_statistics(source[-1][:,1:4]-np.asarray(positions),variance,distribution,steps);continuation(root/'phase.npz',frames,mid=32);row=dict(case=tag,owners=count,steps=steps,native_rotation=native_rot,source_rotation=source_rot,native_translation=native_trans,source_translation=source_trans,exact_random_checkpoint=True,source_native_generators_differ=True);records.append(row);print(json.dumps(row),flush=True)
    return records


def extra_native_controls(args):
    from matterweave import ChargeDynamics,ChargeEquilibration,Recenter
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    records=[]
    for distribution,shape,kind in product(('none','uniform','gaussian'),('body','spherical','mixed'),('morse','active','field')):
        state=sample(shape,True);finite=tuple(pid for pid,axes in zip(state.ids,state.semiaxes) if any(axes));models=[Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8)]
        if kind=='active':models.extend((SelfPropulsion(.01,mode='quat',particles=finite,direction=(1.,2.,-3.)),SelfAlignment(.02,particles=finite)))
        if kind=='field':models.append(DipoleField(FIELD,tuple((i+1,1. if any(axes) else 0.,0.,0.) for i,axes in enumerate(state.semiaxes))))
        control=BrownianBodyIntegrator(.01,(.3,.5,.7),(.4,.6,.8),71,distribution=distribution);frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=models,integrator=control,dt=.0001,steps=12,pressure=True));root=args.out/('native-'+shape+'-'+kind+'-'+distribution);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=3);records.append(dict(case=root.name,frames=len(frames),exact_random_checkpoint=True,mixed_points_integrated=True))
    for distribution in ('none','uniform','gaussian'):
        state=sample('body');state=replace(state,charges=(.2,-.2,.1,-.1),charge_velocities=(.1,-.1,.05,-.05));charge=ChargeDynamics(ChargeEquilibration(tuple((i,0.,3.) for i in state.types),cutoff=3.),mass=.3);control=BrownianBodyIntegrator(.01,.7,1.,71,distribution=distribution);frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,charge_velocities=state.charge_velocities,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=[charge,Recenter((2.5,None,None))],integrator=control,dt=.0001,steps=12,pressure=True));continuation(args.out/('charge-'+distribution+'.npz'),frames,mid=3);records.append(dict(case='charge-recenter-'+distribution,frames=len(frames),exact_random_checkpoint=True))
    for reseed in (False,True):
        state=sample('mixed');first=BrownianBodyIntegrator(.05,(.3,.5,.7),(.4,.6,.8),71);second=BrownianBodyIntegrator(.1,(.5,.7,1.),(.3,.4,.5),72 if reseed else 71,distribution='gaussian');root=args.out/('protocol-reseed' if reseed else 'protocol-carry');root.mkdir(parents=True,exist_ok=True);path=root/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=[potential_spec(UniformField(force=FORCE))],integrator=first.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())]),indent=2)+'\n';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',frames,mid=7,protocol=True);records.append(dict(case=root.name,frames=len(frames),exact_random_checkpoint=True,deleted_input=True))
    return records


def range_controls(args):
    records=[];control=BrownianBodyIntegrator(1.,1.,1.,71,distribution='none');frames=list(periodic_md(((1.,2.,3.),),((0.,)*3,),(8.,)*3,semiaxes=((.5,)*3,),potentials=[IntrinsicTorque((0.,0.,1e200))],integrator=control,dt=1.,steps=2,pressure=True));continuation(args.out/'large-quaternion-increment.npz',frames,mid=1)
    if not np.isfinite(frames[-1].quaternions).all() or abs(np.linalg.norm(frames[1].quaternions)-1.)>1e-14:raise AssertionError('finite normalized large quaternion increment')
    records.append(dict(case='large-quaternion-increment',frames=len(frames),exact_random_checkpoint=True))
    tiny=float.fromhex('0x0.0000000000001p-1022')
    for name,options in (('empty-group',dict(particles=())),('frozen-directions',dict(axes=(False,)*3,rotation_axes=(False,)*3))):
        control=BrownianBodyIntegrator(1e308,tiny,tiny,71,**options);frames=list(periodic_md(((1.,2.,3.),),((0.,)*3,),(8.,)*3,semiaxes=((.5,)*3,),potentials=[],integrator=control,dt=tiny,steps=2,pressure=True));continuation(args.out/(name+'.npz'),frames,mid=1);np.testing.assert_array_equal(frames[-1].quaternions,frames[0].quaternions);np.testing.assert_array_equal(frames[-1].positions,frames[0].positions);records.append(dict(case=name,frames=len(frames),exact_random_checkpoint=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=source_controls(args);checks=independent(args);statistics=statistical_controls(args);native=extra_native_controls(args);ranges=range_controls(args);result=dict(source_revision='06428256f980b63d014d81b9ad973a6141976a1b',python=platform.python_version(),numpy=np.__version__,source_controls=source,independent=checks,diffusion_controls=statistics,native_controls=native,range_controls=ranges);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(x['frames'] for x in source),independent=len(checks),diffusion_controls=len(statistics),native_controls=len(native),native_frames=sum(x['frames'] for x in native),range_controls=len(ranges),exact_random_checkpoints=len(source)+len(statistics)+len(native)+len(ranges))),flush=True)


if __name__=='__main__':main()

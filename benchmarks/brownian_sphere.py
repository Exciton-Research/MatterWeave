#!/usr/bin/env python3
"""Spherical Brownian directors: source trajectories and independent laws."""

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

from matterweave import BrownianSphereIntegrator,State,Cell,UniformField,IntrinsicTorque,DipoleField,SelfPropulsion,SelfAlignment
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.brownian import continuation,noise_statistics
from benchmarks.brownian_body import sample,rotation
from benchmarks.chunk_springs import run_source,dump_rows


FORCE=(.03,-.02,.01)
FIELD=(.02,.03,.04)


def directors(quaternions):return np.asarray([np.asarray(rotation(q))[:,0] for q in quaternions])


def frames(state,control,models,dt,steps):
    return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,charge_velocities=state.charge_velocities,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=models,integrator=control,dt=dt,steps=steps,pressure=True))


def source_setup(state,selected):
    commands=['units lj','atom_style hybrid sphere dipole','boundary p p p','atom_modify sort 0 0.0','region box prism 0 8 0 8 0 8 '+' '.join(map(str,state.cell.tilts))+' units box','create_box '+str(len(state.ids))+' box']
    for i,(position,velocity,mass,axes,moment) in enumerate(zip(state.positions,state.velocities,state.masses,state.semiaxes,directors(state.quaternions)),1):
        commands+=['create_atoms '+str(i)+' single '+' '.join(format(v,'.17g') for v in position)+' units box','set atom '+str(i)+' diameter '+format(2*axes[0],'.17g'),'set atom '+str(i)+' mass '+format(mass,'.17g'),'set atom '+str(i)+' vx '+format(velocity[0],'.17g')+' vy '+format(velocity[1],'.17g')+' vz '+format(velocity[2],'.17g'),'set atom '+str(i)+' charge '+format(state.charges[i-1],'.17g'),'set atom '+str(i)+' dipole '+' '.join(format(v,'.17g') for v in moment)]
    return commands+['group selected id '+' '.join(str(pid+1) for pid in selected),'pair_style zero .1','pair_coeff * *','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes']


def source_control(args,style,planar,skew,subset,gamma,dt,kind):
    name='-'.join(map(str,(style,int(planar),int(skew),int(subset),gamma,dt,kind)));root=args.out/name;root.mkdir(parents=True,exist_ok=True);state=sample('spherical',skew);selected=(0,2) if subset else tuple(state.ids);control=BrownianSphereIntegrator(1.,.7,gamma,271828,distribution='none',particles=selected,rotation_style=style,planar_rotation=planar);models=[UniformField(force=FORCE)];commands=source_setup(state,selected)+['fix force all addforce '+' '.join(map(str,FORCE)),'fix_modify force energy yes virial no']
    if kind=='field':
        models.append(DipoleField(FIELD,tuple((i+1,1.,0.,0.) for i in state.ids)));commands+=['fix field all efield '+' '.join(map(str,FIELD)),'fix_modify field energy yes virial no']
    else:
        models.extend((SelfPropulsion(.01,mode='quat',virial_mode='none'),SelfAlignment(.02)));commands+=['fix drive all propel/self dipole .01','fix_modify drive virial no','fix align all align/self dipole .02']
    commands+=['fix evolve selected brownian/sphere 1 271828 gamma_t .7 gamma_r '+str(gamma)+' rng none rotation_style '+style+(' planar_rotation' if planar else ''),'timestep '+str(dt),'thermo 1','thermo_style custom step pe press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump sample all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz tqx tqy tqz mux muy muz','dump_modify sample sort id format float %.17g','run 8'];thermo=run_source(args,root,commands,9);raw=dump_rows(root/'owners.dump',len(state.ids));native=frames(state,control,models,dt,8);maximum=np.zeros(7);reports=[]
    if len(thermo)!=9 or len(raw)!=9:raise AssertionError('spherical source frame count')
    for row,owners,frame in zip(thermo,raw,native):
        maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10])),np.max(abs(frame.torques-owners[:,10:13])),np.max(abs(directors(frame.quaternions)-owners[:,13:16])),abs(frame.potential_energy-row[1]),max(abs(frame.pressure_tensor.scalar-row[2]),np.max(abs(np.asarray(frame.pressure_tensor)-row[3:])))));reports.append(dict(step=frame.step,positions=frame.positions.tolist(),velocities=frame.velocities.tolist(),quaternions=frame.quaternions.tolist(),director=directors(frame.quaternions).tolist(),forces=frame.forces.tolist(),torques=frame.torques.tolist(),potential=frame.potential_energy,pressure=frame.pressure_tensor))
    if not np.isfinite(maximum).all() or max(maximum)>4e-12:raise AssertionError((name,maximum))
    continuation(root/'phase.npz',native);(root/'native.json').write_text(json.dumps(reports,indent=2)+'\n');(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,integrator=control.to_dict(),potentials=[potential_spec(m) for m in models],dt=dt,steps=8),indent=2)+'\n');record=dict(case=name,frames=len(native),exact_random_checkpoint=True,**dict(zip(('max_position','max_velocity','max_force','max_torque','max_director','max_energy','max_pressure'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def trig(value):
    sine=term=value;cosine=cterm=Decimal(1);square=value*value
    for n in range(1,100):
        term*=-square/Decimal((2*n)*(2*n+1));cterm*=-square/Decimal((2*n-1)*(2*n));sine+=term;cosine+=cterm
    return sine,cosine


def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def independent(args):
    records=[]
    for style,distribution,index in product(('geometric','projection'),('none','uniform','gaussian'),range(8)):
        state=State((0,),(1.,),((1.,2.,3.),),((0.,)*3,),Cell((8.,)*3),semiaxes=((.4,)*3,));control=BrownianSphereIntegrator(.01*(index+1),.3+.1*index,.4+.07*index,731+index,rotational_temperature=.02*(index+1),rotation_style=style,distribution=distribution);force=(.03,-.02,.01);torque=(.01,.02,-.03);dt=.001/(index+1);native=frames(state,control,[UniformField(force=force),IntrinsicTorque(torque)],dt,8);rng=Random(control.seed);maximum=np.zeros(3)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;u=[D(1),D(0),D(0)];position=list(map(D,state.positions[0]));h=D(dt);factor=D(24 if distribution=='uniform' else 2);draw=lambda:D(rng.random()-.5) if distribution=='uniform' else D(rng.gauss(0.,1.)) if distribution=='gaussian' else D(0)
            for frame in native[1:]:
                delta=[h*D(v)/D(control.rotational_friction[0])+(factor*D(control.rotational_temperature)*h/D(control.rotational_friction[0])).sqrt()*draw() for v in torque]
                if style=='geometric':
                    dot=sum(a*b for a,b in zip(delta,u));turn=[a-dot*b for a,b in zip(delta,u)];norm=sum(v*v for v in turn).sqrt()
                    if norm:
                        sine,cosine=trig(norm);change=cross(turn,u);u=[cosine*v+sine*w/norm for v,w in zip(u,change)]
                else:u=[v+change for v,change in zip(u,cross(delta,u))]
                norm=sum(v*v for v in u).sqrt();u=[v/norm for v in u];velocity=[D(f)/D(control.friction[0])+(factor*D(control.temperature)/(h*D(control.friction[0]))).sqrt()*draw() for f in force];position=[v+h*w for v,w in zip(position,velocity)];maximum=np.maximum(maximum,(max(abs(float(v)-w) for v,w in zip(u,directors(frame.quaternions)[0])),max(abs(float(v)-w) for v,w in zip(position,frame.positions[0])),max(abs(float(v)-w)/max(1.,abs(float(v))) for v,w in zip(velocity,frame.velocities[0]))))
        if max(maximum)>4e-14:raise AssertionError(('100-digit independent director recurrence',style,distribution,index,maximum))
        records.append(dict(case=style+'-'+distribution+'-decimal-'+str(index),max_director=float(maximum[0]),max_position=float(maximum[1]),max_scaled_velocity=float(maximum[2])))
    for style,index in product(('geometric','projection'),range(12)):
        dt=.0001*(index+1);gamma=.3+.07*index;control=BrownianSphereIntegrator(0.,1.,gamma,71,distribution='none',rotation_style=style);state=State((0,),(1.,),((1.,2.,3.),),((0.,)*3,),Cell((8.,)*3),semiaxes=((.4,)*3,));native=frames(state,control,[IntrinsicTorque((0.,0.,.2))],dt,12);angle=12*(dt*.2/gamma if style=='geometric' else atan(dt*.2/gamma));error=float(np.max(abs(directors(native[-1].quaternions)[0]-(cos(angle),sin(angle),0.))))
        if error>3e-15:raise AssertionError('closed director rotation')
        records.append(dict(case=style+'-closed-axis-'+str(index),max_director=error))
    return records


def orientation_statistics(correlation,diffusivity,dt,steps,planar):
    time=dt*steps;expected=exp(-(1 if planar else 2)*diffusivity*time);second=(1+exp(-4*diffusivity*time))/2 if planar else (1+2*exp(-6*diffusivity*time))/3;se=sqrt(max(0.,second-expected*expected)/len(correlation));bias=16*diffusivity**2*time*dt;mean=float(np.mean(correlation));bound=6*se+bias
    if abs(mean-expected)>bound:raise AssertionError(('director diffusion outside predefined bound',mean,expected,bound))
    return dict(mean_orientation_correlation=mean,continuum_expected=expected,standard_error=se,finite_step_bias_bound=bias,predefined_error_bound=bound)


def statistical_controls(args):
    records=[];count=512;steps=64;dt=.0001;positions=tuple((1.+(i%8)*.5,1.+((i//8)%8)*.5,1.+(i//64)*.5) for i in range(count));state=State(range(count),(1.,)*count,positions,((0.,)*3,)*count,Cell((8.,)*3),types=tuple(range(1,count+1)),semiaxes=((.4,)*3,)*count)
    for style,distribution,planar in product(('geometric','projection'),('uniform','gaussian'),(False,True)):
        tag='diffusion-'+style+'-'+distribution+'-'+str(int(planar));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);commands=source_setup(state,tuple(state.ids))+['fix evolve selected brownian/sphere .05 271828 gamma_t .7 gamma_r .4 rotation_temp .1 rng '+distribution+' rotation_style '+style+(' planar_rotation' if planar else ''),'timestep '+str(dt),'thermo 64','thermo_style custom step pe','thermo_modify norm no','dump sample all custom 64 owners.dump id xu yu zu mux muy muz','dump_modify sample sort id format float %.17g','run 64'];run_source(args,root,commands,2);raw=dump_rows(root/'owners.dump',count);control=BrownianSphereIntegrator(.05,.7,.4,271828,rotational_temperature=.1,distribution=distribution,rotation_style=style,planar_rotation=planar);native=frames(state,control,[],dt,steps);variance=2*.05*steps*dt/.7;nr=orientation_statistics(directors(native[-1].quaternions)[:,0],.25,dt,steps,planar);sr=orientation_statistics(raw[-1][:,4],.25,dt,steps,planar);nt=noise_statistics(native[-1].positions-np.asarray(positions),variance,distribution,steps);st=noise_statistics(raw[-1][:,1:4]-np.asarray(positions),variance,distribution,steps);continuation(root/'phase.npz',native,mid=32);record=dict(case=tag,owners=count,steps=steps,native_rotation=nr,source_rotation=sr,native_translation=nt,source_translation=st,source_native_generators_differ=True,exact_random_checkpoint=True);records.append(record);print(json.dumps(record),flush=True)
    return records


def native_controls(args):
    from matterweave import ChargeDynamics,ChargeEquilibration,Recenter
    from matterweave.protocol import run_protocol
    from matterweave.runfile import read_run
    records=[]
    for style,distribution,kind in product(('geometric','projection'),('none','uniform','gaussian'),('field','active','charge')):
        state=sample('spherical',True);control=BrownianSphereIntegrator(.01,.7,.4,71,rotation_style=style,distribution=distribution,particles=(0,2));models=[UniformField(force=FORCE)]
        if kind=='field':models.append(DipoleField(FIELD,tuple((i+1,1.,0.,0.) for i in state.ids)))
        elif kind=='active':models.extend((SelfPropulsion(.01,mode='quat'),SelfAlignment(.02)))
        else:
            state=replace(state,charges=(.2,-.2,.1,-.1),charge_velocities=(.1,-.1,.05,-.05));models.extend((ChargeDynamics(ChargeEquilibration(tuple((i,0.,3.) for i in state.types),cutoff=3.),mass=.3),Recenter((2.5,None,None))))
        native=frames(state,control,models,.0001,12);tag='native-'+style+'-'+distribution+'-'+kind;continuation(args.out/(tag+'.npz'),native,mid=3);records.append(dict(case=tag,frames=len(native),exact_random_checkpoint=True))
    for reseed in (False,True):
        state=sample('spherical');first=BrownianSphereIntegrator(.01,.7,.4,71,distribution='gaussian');second=BrownianSphereIntegrator(.02,.8,.5,72 if reseed else 71,rotation_style='projection',planar_rotation=True);root=args.out/('protocol-reseed' if reseed else 'protocol-carry');root.mkdir(parents=True,exist_ok=True);path=root/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,box=state.cell.lengths,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='geometric',steps=5),dict(name='projection',steps=7,dt=.002,integrator=second.to_dict())]),indent=2)+'\n';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',native,mid=7,protocol=True);records.append(dict(case=root.name,frames=len(native),deleted_input=True,exact_random_checkpoint=True))
    return records


def range_controls(args):
    records=[];state=State((0,),(1.,),((1.,2.,3.),),((0.,)*3,),Cell((8.,)*3),semiaxes=((.4,)*3,))
    for style,gamma in (('geometric',1.),('projection',1e-300)):
        control=BrownianSphereIntegrator(0.,1.,gamma,71,distribution='none',rotation_style=style);native=frames(state,control,[IntrinsicTorque((0.,0.,1e200))],1.,2);continuation(args.out/(style+'-large-angle.npz'),native,mid=1)
        if not np.isfinite(native[-1].quaternions).all():raise AssertionError('finite large director step')
        records.append(dict(case=style+'-large-angle',frames=len(native),exact_random_checkpoint=True))
    tiny=float.fromhex('0x0.0000000000001p-1022');control=BrownianSphereIntegrator(1e308,tiny,tiny,71,particles=());native=frames(state,control,[],tiny,2);continuation(args.out/'empty-group.npz',native,mid=1);np.testing.assert_array_equal(native[0].positions,native[-1].positions);records.append(dict(case='empty-group',frames=len(native),exact_random_checkpoint=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[source_control(args,*values) for values in product(('geometric','projection'),(False,True),(False,True),(False,True),(.4,1.7),(.0001,.001),('field','active'))];checks=independent(args);statistics=statistical_controls(args);native=native_controls(args);ranges=range_controls(args);result=dict(source_revision='06428256f980b63d014d81b9ad973a6141976a1b',python=platform.python_version(),numpy=np.__version__,source_controls=source,independent=checks,diffusion_controls=statistics,native_controls=native,range_controls=ranges);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(x['frames'] for x in source),independent=len(checks),diffusion_controls=len(statistics),native_controls=len(native),native_frames=sum(x['frames'] for x in native),range_controls=len(ranges),exact_random_checkpoints=len(source)+len(statistics)+len(native)+len(ranges))),flush=True)


if __name__=='__main__':main()

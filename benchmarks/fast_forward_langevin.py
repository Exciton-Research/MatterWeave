#!/usr/bin/env python3
"""FFL source paths, independent OU/Verlet recurrences and radial statistics."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,fsum,hypot,log,sqrt
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import FastForwardLangevinIntegrator,fast_forward_heat,State,Cell,Morse,ParticleSprings,ViscousDrag,UniformField
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from benchmarks.canonical_rescale import moment_check
from tests.test_heat_exchange import fixture


MODES=('no_flip','hard','soft','rescale')


def sample(skew=False):return replace(fixture(),types=(1,2,3,4),cell=Cell((8.,9.,10.),(.3,-.2,.1) if skew else (0.,)*3))


def motion(state,model,potentials,dt,steps,**options):
    return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,charge_velocities=state.charge_velocities,integrator=model,potentials=potentials,dt=dt,steps=steps,pressure=True,**options))


def source_setup(state,root):
    write_data(root/'system.data',state,{})
    return ['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes']


def source_control(args,mode,kind,skew,subset,tau,dt):
    tag='-'.join(map(str,(mode,kind,int(skew),int(subset),tau,dt)));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=sample(skew);selected=(0,2) if subset else (0,1,2,3);model=FastForwardLangevinIntegrator(0.,tau,271828,flip=mode,particles=selected);commands=source_setup(state,root);models=[]
    if kind in ('morse','drag'):
        commands+=['pair_style morse 1.8','pair_coeff * * .03 1.3 1.1'];models.append(Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8))
    else:commands+=['pair_style zero .1','pair_coeff * *']
    if kind=='spring':
        models.append(ParticleSprings.from_state(state,stiffness=.7));commands+=['fix springs all spring/self .7','fix_modify springs energy yes']
    if kind=='drag':models.append(ViscousDrag(.02));commands+=['fix friction all viscous .02']
    commands+=['group selected id '+' '.join(str(i+1) for i in selected),'fix evolve selected ffl '+str(tau)+' 0 0 271828 '+mode,'timestep '+str(dt),'thermo 1','thermo_style custom step pe ke f_evolve press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 8'];thermo=run_source(args,root,commands,11);raw=dump_rows(root/'owners.dump',4);native=motion(state,model,models,dt,8);maximum=np.zeros(7)
    if len(thermo)!=9 or len(raw)!=9:raise AssertionError('FFL source frame count')
    for row,owners,frame in zip(thermo,raw,native):maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),abs(fast_forward_heat(frame)-row[3]),max(abs(frame.pressure_tensor.scalar-row[4]),np.max(abs(np.asarray(frame.pressure_tensor)-row[5:])))))
    if not np.isfinite(maximum).all() or max(maximum)>4e-12:raise AssertionError((tag,maximum))
    continuation(root/'phase.npz',native);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,integrator=model.to_dict(),potentials=[potential_spec(p) for p in models],dt=dt,steps=8),indent=2)+'\n');record=dict(case=tag,frames=len(native),exact_random_heat_checkpoint=True,**dict(zip(('max_position','max_velocity','max_force','max_potential','max_kinetic','max_heat','max_pressure'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def decimal_flip(old,candidate,mode):
    if mode=='hard':return [-v if v*u<0 else v for u,v in zip(old,candidate)]
    dot=sum(u*v for u,v in zip(old,candidate));norm=sum(u*u for u in old)
    if mode=='soft' and dot<0:return [v-2*dot*u/norm for u,v in zip(old,candidate)]
    if mode=='rescale' and norm:
        factor=(sum(v*v for v in candidate)/norm).sqrt();return [factor*v for v in old]
    return candidate


def independent(args):
    records=[]
    for mode,index in product(MODES,range(8)):
        state=State((0,1),(1.+index,2.+index),((1.,2.,3.),(3.,2.,1.)),((.1,-.2,.3),(-.2,.1,.4)),Cell((8.,)*3));dt=.001*(index+1);tau=.003+.004*index;temperature=.02*(index+1);model=FastForwardLangevinIntegrator(temperature,tau,731+index,flip=mode);spring=ParticleSprings.from_state(state,stiffness=.7);native=motion(state,model,[spring],dt,12);rng=Random(model.seed);maximum=np.zeros(4)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;position=[list(map(D,row)) for row in state.positions];reference=[row[:] for row in position];velocity=[list(map(D,row)) for row in state.velocities];force=[[D(0)]*3 for _ in state.ids];mass=list(map(D,state.masses));h=D(dt);c=(-h/(2*D(tau))).exp();amplitude=[((1-c*c)*D(temperature)/m).sqrt() for m in mass];heat=D(0)
            for frame in native[1:]:
                for half in range(2):
                    if half:
                        for i in range(2):velocity[i]=[v+h*f/(2*mass[i]) for v,f in zip(velocity[i],force[i])]
                    for i in range(2):
                        old=velocity[i][:];candidate=[c*v+amplitude[i]*D(rng.gauss(0.,1.)) for v in old];velocity[i]=decimal_flip(old,candidate,mode);heat+=mass[i]*sum(a*a-b*b for a,b in zip(old,velocity[i]))/2
                    if not half:
                        for i in range(2):
                            velocity[i]=[v+h*f/(2*mass[i]) for v,f in zip(velocity[i],force[i])];position[i]=[x+h*v for x,v in zip(position[i],velocity[i])];force[i]=[-D(.7)*(x-r) for x,r in zip(position[i],reference[i])]
                maximum=np.maximum(maximum,(np.max(abs(np.asarray([[float(v) for v in row] for row in position])-frame.positions)),np.max(abs(np.asarray([[float(v) for v in row] for row in velocity])-frame.velocities)),np.max(abs(np.asarray([[float(v) for v in row] for row in force])-frame.forces)),abs(float(heat)-fast_forward_heat(frame))))
        if max(maximum)>2e-12:raise AssertionError(('100-digit FFL OU/Verlet recurrence',mode,index,maximum))
        records.append(dict(case=mode+'-decimal-'+str(index),max_position=float(maximum[0]),max_velocity=float(maximum[1]),max_force=float(maximum[2]),max_heat=float(maximum[3])))
    for index in range(8):
        state=sample();dt=.0001*(index+1);tau=.01+.003*index;model=FastForwardLangevinIntegrator(0.,tau,71,flip=MODES[index%4]);native=motion(state,model,[],dt,16);maximum=0.
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;h=D(dt);c=(-h/D(tau)).exp();half=(-h/(2*D(tau))).exp()
            for n,frame in enumerate(native):
                wanted=np.asarray([[float(D(x)+h*half*(1-c**n)/(1-c)*D(v)) for x,v in zip(row,speed)] for row,speed in zip(state.positions,state.velocities)]);maximum=max(maximum,float(np.max(abs(wanted-frame.positions))),float(np.max(abs(np.asarray(state.velocities)*float(c**n)-frame.velocities))),abs(frame.kinetic_energy+fast_forward_heat(frame)-native[0].kinetic_energy))
        if maximum>4e-14:raise AssertionError('closed free FFL cooling and heat')
        records.append(dict(case='closed-free-'+str(index),max_position_velocity_or_energy=maximum))
    return records


def cdf_distance(a,b):
    a=np.sort(a);b=np.sort(b);points=np.sort(np.concatenate((a,b)));return float(np.max(abs(np.searchsorted(a,points,side='right')/len(a)-np.searchsorted(b,points,side='right')/len(b))))


def radial_check(velocity,mass,old,temperature,ratio):
    c=exp(-ratio);sigma2=(1-c*c)*temperature/mass;mean_velocity=c*np.asarray(old);old_square=float(np.dot(mean_velocity,mean_velocity));scale=mass*sigma2/2;noncentral=old_square/sigma2;mean=scale*(3+noncentral);variance=2*scale*scale*(3+2*noncentral);fourth=48*scale**4*(3+4*noncentral)+3*variance*variance;energies=.5*mass*np.sum(velocity**2,axis=1);return moment_check(energies,mean,variance,fourth)


def statistical_controls(args):
    records=[];count=2048;dt=.02;tau=.01;temperature=.2;old=(.1,-.2,.3);positions=tuple((1.+(i%16)*.5,1.+((i//16)%16)*.5,1.+(i//256)*.5) for i in range(count))
    for mode,mass in product(MODES,(1.,2.)):
        root=args.out/('distribution-'+mode+'-'+str(mass));root.mkdir(parents=True,exist_ok=True);state=State(range(count),(mass,)*count,positions,(old,)*count,Cell((16.,)*3));commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix evolve all ffl '+str(tau)+' '+str(temperature)+' '+str(temperature)+' 271828 '+mode,'timestep '+str(dt),'thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,2);source=dump_rows(root/'owners.dump',count)[-1][:,4:7];model=FastForwardLangevinIntegrator(temperature,tau,271828,flip=mode);native=motion(state,model,[],dt,1);values=native[-1].velocities;source_moments=radial_check(source,mass,old,temperature,dt/tau);native_moments=radial_check(values,mass,old,temperature,dt/tau);bound=2*sqrt(log(4/1e-6)/(2*count));source_cos=np.clip(source@np.asarray(old)/(np.linalg.norm(source,axis=1)*hypot(*old)),-1,1);native_cos=np.clip(values@np.asarray(old)/(np.linalg.norm(values,axis=1)*hypot(*old)),-1,1)
        if mode=='rescale':
            source_direction=float(np.max(abs(source/np.linalg.norm(source,axis=1)[:,None]-np.asarray(old)/hypot(*old))));native_direction=float(np.max(abs(values/np.linalg.norm(values,axis=1)[:,None]-np.asarray(old)/hypot(*old))));distance=None
            if max(source_direction,native_direction)>2e-14:raise AssertionError('FFL rescale retains old direction')
        else:
            source_direction=native_direction=None;distance=cdf_distance(source_cos,native_cos)
            if distance>bound:raise AssertionError('FFL source/native directional CDF exceeds predefined DKW bound')
        if mode=='hard' and (np.any(source*np.asarray(old)<0) or np.any(values*np.asarray(old)<0)):raise AssertionError('FFL hard preserves component signs')
        if mode=='no_flip':
            mean=exp(-dt/tau)*np.asarray(old);variance=(1-exp(-2*dt/tau))*temperature/mass
            for measured in (source,values):
                if np.max(abs(np.mean(measured,axis=0)-mean))>6*sqrt(variance/count) or np.max(abs(np.mean((measured-mean)**2,axis=0)-variance))>6*variance*sqrt(2/count):raise AssertionError('FFL no-flip Gaussian component moments')
        continuation(root/'phase.npz',native,mid=0);record=dict(case=root.name,owners=count,source_radial=source_moments,native_radial=native_moments,direction_cdf_distance=distance,predefined_dkw_bound=bound,dkw_failure_probability=1e-6,source_direction_error=source_direction,native_direction_error=native_direction,exact_random_heat_checkpoint=True,source_native_generators_differ=True);records.append(record);print(json.dumps(record),flush=True)
    return records
def native_controls(args):
    from matterweave import SelfPropulsion,SelfAlignment,ChargeDynamics,ChargeEquilibration,Recenter,HeatDrive
    records=[]
    for mode,kind in product(MODES,('spring','drag','active','charge')):
        state=sample(True);model=FastForwardLangevinIntegrator(.02,.03,71,flip=mode);models=[Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8)]
        if kind=='spring':models=[ParticleSprings.from_state(state,stiffness=.7),HeatDrive(.0001,every=3)]
        elif kind=='drag':models.append(ViscousDrag(.02))
        elif kind=='active':models.append(SelfPropulsion(.01,mode='velocity'))
        else:
            state=replace(state,charges=(.2,-.2,.1,-.1),charge_velocities=(.1,-.1,.05,-.05));models.extend((ChargeDynamics(ChargeEquilibration(tuple((i,0.,3.) for i in state.types),cutoff=3.),mass=.3),Recenter((2.5,None,None))))
        native=motion(state,model,models,.001,12);root=args.out/('native-'+mode+'-'+kind);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',native,mid=3);records.append(dict(case=root.name,frames=len(native),exact_random_heat_checkpoint=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    for reseed in (False,True):
        state=sample();first=FastForwardLangevinIntegrator('.02+.001*s',.03,71,flip='hard');second=replace(first,seed=72 if reseed else 71,flip='soft');root=args.out/('protocol-reseed' if reseed else 'protocol-carry');root.mkdir(parents=True,exist_ok=True);path=root/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())]),indent=2)+'\n';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',native,mid=7,protocol=True);records.append(dict(case=root.name,frames=len(native),deleted_input=True,exact_random_heat_checkpoint=True))
    return records


def source_audits(args):
    records=[]
    for name,temperature,tau,dt,mode in (('zero-direction-cold',0.,.03,.001,'rescale'),('zero-direction-warm',.2,.03,.001,'rescale'),('small-time-noise',1e200,1e200,1e-200,'no_flip')):
        root=args.out/name;root.mkdir(parents=True,exist_ok=True);state=State((0,1),(1.,)*2,((1.,2.,3.),(3.,2.,1.)),((0.,)*3,)*2,Cell((8.,)*3));commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix evolve all ffl '+str(tau)+' '+str(temperature)+' '+str(temperature)+' 271828 '+mode,'timestep '+str(dt),'thermo 1','thermo_style custom step pe ke f_evolve','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr);raw=dump_rows(root/'owners.dump',2) if (root/'owners.dump').exists() else [];native=motion(state,FastForwardLangevinIntegrator(temperature,tau,271828,flip=mode),[],dt,3);continuation(root/'phase.npz',native,mid=1)
        if mode=='rescale':
            invalid=completed.returncode!=0 or len(raw)<2 or not np.isfinite(raw[-1]).all()
            if not invalid:raise AssertionError('expected actual source zero-direction rescale failure')
            reason='source rescale divides by the zero old momentum norm; native uses the sampled direction when no old direction exists'
        else:
            if completed.returncode or len(raw)!=2 or np.any(raw[-1][:,4:7]) or native[1].kinetic_energy<=0:raise AssertionError('actual source small-time noise cancellation audit')
            reason='source rounds exp(-dt/(2*tau)) to one before computing the noise complement; native retains the dimensional product'
        if not np.isfinite(native[-1].velocities).all():raise AssertionError('finite native audit trajectory')
        records.append(dict(case=name,source_exit_code=completed.returncode,source_dump_frames=len(raw),native_kinetic=native[1].kinetic_energy,reason=reason,frames=len(native),exact_random_heat_checkpoint=True))
    return records


def range_controls(args):
    records=[]
    for tag,mass,velocity,temperature,dt,tau,mode in (('large-rescale',1e-300,1e300,0.,200.,1.,'rescale'),('small-dimensional-noise',1.,0.,1e200,1e-200,1e200,'no_flip')):
        state=State((0,1),(mass,)*2,((0.,)*3,)*2,((velocity,velocity,0.),)*2,Cell((8.,)*3));model=FastForwardLangevinIntegrator(temperature,tau,71,flip=mode);native=motion(state,model,[],dt,3);maximum=0.
        with localcontext() as ctx:
            ctx.prec=500;D=Decimal;c=(-D(dt)/(2*D(tau))).exp();sigma=((1-c*c)*D(temperature)/D(mass)).sqrt();rng=Random(71);v=[list(map(D,row)) for row in state.velocities];x=[[D(0)]*3 for _ in state.ids]
            for frame in native[1:]:
                for half in range(2):
                    for i in range(2):v[i]=decimal_flip(v[i],[c*old+sigma*D(rng.gauss(0.,1.)) for old in v[i]],mode)
                    if not half:x=[[a+D(dt)*b for a,b in zip(row,speed)] for row,speed in zip(x,v)]
                for expected,actual in zip(v,frame.velocities):
                    for a,b in zip(expected,actual):maximum=max(maximum,abs(float(a)/b-1) if a and b else abs(float(a)-b))
        if maximum>1e-13 or not np.isfinite(native[-1].positions).all():raise AssertionError('500-digit FFL dimensional range')
        continuation(args.out/(tag+'.npz'),native,mid=1);records.append(dict(case=tag,frames=len(native),max_scaled_velocity=maximum,exact_random_heat_checkpoint=True))
    model=FastForwardLangevinIntegrator('1/0',1e-308,71,particles=());state=sample();native=motion(state,model,[],1e308,2);continuation(args.out/'empty-group.npz',native,mid=1)
    if not np.array_equal(native[0].positions,native[-1].positions):raise AssertionError('FFL empty group leaves coordinates')
    records.append(dict(case='empty-group',frames=len(native),exact_random_heat_checkpoint=True));return records


def source_clock_control(args):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'source-protocol-temperature-clock';root.mkdir(parents=True,exist_ok=True);state=sample();outputs={};native_outputs={};checkpoints=0
    for tag,first,last in (('constant',1.,1.),('ramp',.05,.4)):
        folder=root/tag;folder.mkdir(parents=True,exist_ok=True);commands=source_setup(state,folder)+['pair_style zero .1','pair_coeff * *','fix evolve all ffl .03 '+str(first)+' '+str(last)+' 271828 no_flip','timestep .001','thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 5 start 0 stop 12','timestep .002','run 7 start 0 stop 12'];run_source(args,folder,commands,2);lines=(folder/'owners.dump').read_text().splitlines();steps=[int(lines[i+1]) for i,line in enumerate(lines) if line=='ITEM: TIMESTEP'];raw=dump_rows(folder/'owners.dump',4);outputs[tag]={step:row[:,4:7] for step,row in zip(steps,raw)};model=FastForwardLangevinIntegrator(first,.03,271828,flip='no_flip',final_temperature=last,ramp_steps=12);path=folder/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=model.to_dict(),dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n';path.write_text(payload);(folder/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));native_outputs[tag]={frame.step:frame.velocities for frame in native}
        for index in (3,5,6,8):
            saved=folder/('phase-'+str(index)+'.npz');save_checkpoint(saved,native[index]);tail=list(restart(saved,steps=None,pressure=True))
            if len(tail)!=len(native[index:]):raise AssertionError('FFL clock protocol continuation length')
            for a,b in zip(tail,native[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);assert a.integrator_state==b.integrator_state
            checkpoints+=1
    source_error=native_error=0.
    for pair,which in ((outputs,'source'),(native_outputs,'native')):
        error=0.
        for step in range(1,13):
            dt=.001 if step<=5 else .002;c=exp(-dt/.03);base=pair['constant'][step]-c*pair['constant'][step-1];ramp=pair['ramp'][step]-c*pair['ramp'][step-1];wanted=.05+(.4-.05)*(step-1)/12;inferred=float(np.sum(base*ramp)/np.sum(base*base))**2;error=max(error,abs(inferred-wanted))
        if error>2e-12:raise AssertionError('source/native FFL inferred lagged temperature clock')
        if which=='source':source_error=error
        else:native_error=error
    return dict(case=root.name,source_common_random_temperature_error=source_error,native_common_random_temperature_error=native_error,steps=12,deleted_input=True,exact_protocol_checkpoints=checkpoints)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[source_control(args,*values) for values in product(MODES,('free','morse','spring','drag'),(False,True),(False,True),(.01,.03),(.0001,.001))];checks=independent(args);statistics=statistical_controls(args);native=native_controls(args);audits=source_audits(args);ranges=range_controls(args);clock=source_clock_control(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=source,independent=checks,statistical_controls=statistics,native_controls=native,source_audits=audits,range_controls=ranges,source_protocol_clock=clock);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['frames'] for row in source),independent=len(checks),statistical_controls=len(statistics),native_controls=len(native),source_audits=len(audits),range_controls=len(ranges),exact_checkpoints=len(source)+len(statistics)+len(native)+len(audits)+len(ranges)+clock['exact_protocol_checkpoints'])),flush=True)


if __name__=='__main__':main()

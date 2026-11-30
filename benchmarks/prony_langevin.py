#!/usr/bin/env python3
"""Prony-memory GLD source paths, auxiliary noise laws and exact phase recovery."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,sqrt
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import PronyLangevinIntegrator,prony_auxiliary,prony_force,State,Cell,Morse,ParticleSprings,UniformField,ViscousDrag
from matterweave.native import potential_spec
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from benchmarks.fast_forward_langevin import sample,source_setup,motion


TERMS={
    'one':((.5,.3),),
    'two':((.5,.3),(1.2,.7)),
    'zero':((0.,.4),(.7,1.3),(1.,.2)),
}


def source_fix(terms,temperature=0.,last=None,frozen=False,zero=False,group='all'):
    last=temperature if last is None else last
    return 'fix evolve '+group+' gld '+str(temperature)+' '+str(last)+' '+str(len(terms))+' 271828 pprony '+' '.join(str(v) for row in terms for v in row)+' frozen '+('yes' if frozen else 'no')+' zero '+('yes' if zero else 'no')


def source_control(args,family,kind,skew,subset,dt,frozen,zero):
    tag='-'.join(map(str,(family,kind,int(skew),int(subset),dt,int(frozen),int(zero))));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=sample(skew);selected=(0,2) if subset else (0,1,2,3);terms=TERMS[family];model=PronyLangevinIntegrator(0.,terms,271828,particles=selected,frozen=frozen,zero=zero);commands=source_setup(state,root);models=[]
    if kind in ('morse','drag'):commands+=['pair_style morse 1.8','pair_coeff * * .03 1.3 1.1'];models.append(Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8))
    else:commands+=['pair_style zero .1','pair_coeff * *']
    if kind=='spring':models.append(ParticleSprings.from_state(state,stiffness=.7));commands+=['fix springs all spring/self .7','fix_modify springs energy yes']
    if kind=='drag':models.append(ViscousDrag(.02));commands+=['fix friction all viscous .02']
    commands+=['group selected id '+' '.join(str(i+1) for i in selected),source_fix(terms,frozen=frozen,zero=zero,group='selected'),'timestep '+str(dt),'thermo 1','thermo_style custom step pe ke press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 8'];thermo=run_source(args,root,commands,10);raw=dump_rows(root/'owners.dump',4);native=motion(state,model,models,dt,8);maximum=np.zeros(6)
    if len(thermo)!=9 or len(raw)!=9:raise AssertionError('Prony source frame count')
    for row,owners,frame in zip(thermo,raw,native):maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),max(abs(frame.pressure_tensor.scalar-row[3]),np.max(abs(np.asarray(frame.pressure_tensor)-row[4:])))))
    if not np.isfinite(maximum).all() or max(maximum)>8e-12:raise AssertionError((tag,maximum))
    continuation(root/'phase.npz',native);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,integrator=model.to_dict(),potentials=[potential_spec(p) for p in models],dt=dt,steps=8),indent=2)+'\n');record=dict(case=tag,frames=len(native),exact_auxiliary_random_checkpoint=True,**dict(zip(('max_position','max_velocity','max_force','max_potential','max_kinetic','max_pressure'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def independent(args):
    records=[]
    for distribution,zero,family,index in product(('uniform','gaussian'),(False,True),TERMS,range(4)):
        terms=TERMS[family];temperature=.01+.02*index;dt=.001*(index+1);seed=731+index;state=State((0,1),(1.+index,2.+index),((1.,2.,3.),(3.,2.,1.)),((.1,-.2,.3),(-.2,.1,.4)),Cell((8.,)*3));initial=tuple(tuple(tuple(.01*(i+k+axis+1)*(-1 if (i+k+axis)%2 else 1) for axis in range(3)) for k in range(len(terms))) for i in range(2));model=PronyLangevinIntegrator(temperature,terms,seed,distribution=distribution,zero=zero,initial_auxiliary=initial);native=motion(state,model,[ParticleSprings.from_state(state,stiffness=.7)],dt,12);rng=Random(seed);maximum=np.zeros(4)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;m=list(map(D,state.masses));h=D(dt);v=[list(map(D,row)) for row in state.velocities];x=[list(map(D,row)) for row in state.positions];reference=[row[:] for row in x];s=[[[D(value) for value in term] for term in owner] for owner in initial];f=[[D(0)]*3 for _ in m];theta=[(-h/D(tau)).exp() for c,tau in terms];eta=[((24 if distribution=='uniform' else 2)*D(temperature)*D(c)/h).sqrt()*(1-decay) for (c,tau),decay in zip(terms,theta)]
            for frame in native[1:]:
                for i in range(2):v[i]=[value+h*(fi+sum(term[axis] for term in s[i]))/(2*m[i]) for axis,(value,fi) in enumerate(zip(v[i],f[i]))];x[i]=[value+h*speed for value,speed in zip(x[i],v[i])]
                noise=[[[eta[k]*D(rng.random()-.5 if distribution=='uniform' else rng.gauss(0.,1.)) for axis in range(3)] for k in range(len(terms))] for i in range(2)];mean=[sum(noise[i][k][axis] for i in range(2) for k in range(len(terms)))/(2*len(terms)) if zero else D(0) for axis in range(3)]
                for i in range(2):
                    s[i]=[[theta[k]*value-(1-theta[k])*D(terms[k][0])*v[i][axis]+noise[i][k][axis]-mean[axis] for axis,value in enumerate(term)] for k,term in enumerate(s[i])];f[i]=[-D(.7)*(value-origin) for value,origin in zip(x[i],reference[i])];v[i]=[value+h*(fi+sum(term[axis] for term in s[i]))/(2*m[i]) for axis,(value,fi) in enumerate(zip(v[i],f[i]))]
                maximum=np.maximum(maximum,(np.max(abs(np.asarray(x,dtype=float)-frame.positions)),np.max(abs(np.asarray(v,dtype=float)-frame.velocities)),np.max(abs(np.asarray(s,dtype=float)-prony_auxiliary(frame))),np.max(abs(np.asarray(f,dtype=float)-frame.forces))))
        if max(maximum)>3e-12:raise AssertionError(('100-digit Prony recurrence',distribution,zero,family,index,maximum))
        records.append(dict(case='decimal-'+distribution+'-'+str(zero)+'-'+family+'-'+str(index),**dict(zip(('max_position','max_velocity','max_auxiliary','max_force'),map(float,maximum)))))
    for index in range(8):
        mass=1.+index;dt=.001*(index+1);force=(.03,-.02,.01);state=State((0,),(mass,),((1.,2.,3.),),((.1,.2,.3),),Cell((8.,)*3));native=motion(state,PronyLangevinIntegrator('1/0',((0.,.3),(0.,.7)),71),[UniformField(force=force)],dt,12)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;t=D(dt)*12;wanted_x=[D(x)+t*D(v)+t*t*D(f)/(2*D(mass)) for x,v,f in zip(state.positions[0],state.velocities[0],force)];wanted_v=[D(v)+t*D(f)/D(mass) for v,f in zip(state.velocities[0],force)];error=max(float(np.max(abs(np.asarray(wanted_x,dtype=float)-native[-1].positions[0]))),float(np.max(abs(np.asarray(wanted_v,dtype=float)-native[-1].velocities[0]))))
        if error>3e-14 or np.any(prony_auxiliary(native[-1])):raise AssertionError('closed zero-kernel Newtonian limit')
        records.append(dict(case='zero-kernel-'+str(index),max_position_velocity=error))
    return records


def covariance_check(values,own,cross,owners):
    samples=3*owners;mean=np.mean(values,axis=0);second=values.T@values/samples;diagonal=np.diag(own);cross_diagonal=np.diag(cross);mean_se=np.sqrt(np.maximum(np.diag(own+(owners-1)*cross),0.)/samples);pair=diagonal[:,None]*diagonal[None,:]+own*own;cross_pair=cross_diagonal[:,None]*cross_diagonal[None,:]+cross*cross;second_se=np.sqrt(np.maximum(pair+(owners-1)*cross_pair,0.)/samples)
    if np.any(abs(mean)>6*mean_se+2e-12) or np.any(abs(second-own)>6*second_se+2e-12):raise AssertionError(('Prony analytic correlated uniform/Gaussian moment bounds',mean,second,own))
    return dict(samples=samples,mean=mean.tolist(),second_moment=second.tolist(),expected_covariance=own.tolist(),cross_owner_covariance=cross.tolist(),mean_standard_errors=mean_se.tolist(),second_standard_errors=second_se.tolist(),predefined_standard_errors=6,fourth_moment_bound='Gaussian upper bound; independent uniform inputs have negative excess kurtosis')


def statistical_controls(args):
    records=[];count=1024;dt=.05;temperature=.2;positions=tuple((1.+(i%16)*.5,1.+((i//16)%16)*.5,1.+(i//256)*.5) for i in range(count));families=(('one',TERMS['one']),('two',TERMS['two']),('zero-weight',((0.,.4),(.7,.3))))
    for (name,terms),mass,zero,frozen in product(families,(1.,2.),(False,True),(False,True)):
        root=args.out/('statistics-'+name+'-'+str(mass)+'-'+str(zero)+'-'+str(frozen));root.mkdir(parents=True,exist_ok=True);state=State(range(count),(mass,)*count,positions,((0.,)*3,)*count,Cell((12.,)*3));commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *',source_fix(terms,temperature,frozen=frozen,zero=zero),'timestep '+str(dt),'thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,2);source=dump_rows(root/'owners.dump',count);native=motion(state,PronyLangevinIntegrator(temperature,terms,271828,frozen=frozen,zero=zero),[],dt,1);n=len(terms)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;decay=np.asarray([float((-D(dt)/D(tau)).exp()) for c,tau in terms]);variance=np.asarray([float(2*D(temperature)*D(c)/D(dt)*(1-(-D(dt)/D(tau)).exp())**2) for c,tau in terms])
        projection=(-variance[:,None]-variance[None,:])/(count*n)+float(np.sum(variance))/(count*n*n) if zero else np.zeros((n,n));q_own=np.diag(variance)+projection;q_cross=projection;alpha=dt/(2*mass);feedback=(1-decay)*np.asarray([c for c,tau in terms]);h=np.diag(decay)-alpha*feedback[:,None]*np.ones((1,n));a=np.concatenate((alpha*np.sum(np.eye(n)+h,axis=0)[None,:],h),axis=0);b=np.concatenate((np.full((1,n),alpha),np.eye(n)),axis=0);initial=np.diag([0. if frozen else temperature*c/tau for c,tau in terms]);own=a@initial@a.T+b@q_own@b.T;cross=b@q_cross@b.T;source_check=covariance_check(source[-1][:,4:7].reshape(-1,1),own[:1,:1],cross[:1,:1],count);values=np.concatenate((native[-1].velocities[:,:,None],np.transpose(prony_auxiliary(native[-1]),(0,2,1))),axis=2).reshape(-1,n+1);native_check=covariance_check(values,own,cross,count);inferred_initial=(source[-1][:,1:4]-np.asarray(positions))*2*mass/(dt*dt);initial_variance=float(np.trace(initial));initial_check=covariance_check(inferred_initial.reshape(-1,1),np.asarray(((initial_variance,),)),np.zeros((1,1)),count);continuation(root/'phase.npz',native,mid=0);record=dict(case=root.name,owners=count,source_velocity=source_check,native_velocity_auxiliary=native_check,source_initial_auxiliary_sum=initial_check,source_distribution='uniform (GLD_UNIFORM_DISTRO)',native_distribution='uniform',source_native_generators_differ=True,exact_auxiliary_random_checkpoint=True);records.append(record);print(json.dumps(record),flush=True)
    return records


def range_controls(args):
    records=[]
    for distribution in ('uniform','gaussian'):
        state=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((8.,)*3));model=PronyLangevinIntegrator(1e200,((1e200,1e200),),71,frozen=True,distribution=distribution);native=motion(state,model,[],1e-200,3);maximum=0.
        with localcontext() as ctx:
            ctx.prec=500;D=Decimal;rng=Random(71)
            def draw():return D(rng.random()-.5 if distribution=='uniform' else rng.gauss(0.,1.))
            for _ in range(3):draw()
            h=D(1e-200);theta=(-h/D(1e200)).exp();eta=((24 if distribution=='uniform' else 2)*D(1e200)*D(1e200)/h).sqrt()*(1-theta);v=[D(0)]*3;s=[D(0)]*3
            for frame in native[1:]:
                half=[value+h*force/2 for value,force in zip(v,s)];s=[theta*force-(1-theta)*D(1e200)*speed+eta*draw() for force,speed in zip(s,half)];v=[value+h*force/2 for value,force in zip(half,s)]
                for expected,actual in zip(v+s,list(frame.velocities[0])+list(prony_auxiliary(frame)[0,0])):maximum=max(maximum,abs(float(expected)/actual-1) if actual else abs(float(expected)))
        if maximum>3e-13:raise AssertionError('500-digit Prony dimensional noise')
        continuation(args.out/('small-noise-'+distribution+'.npz'),native,mid=1);records.append(dict(case='small-noise-'+distribution,frames=len(native),max_scaled_velocity_auxiliary=maximum,exact_auxiliary_random_checkpoint=True))
    state=State((0,),(1.,),((1.,2.,3.),),((.1,.2,.3),),Cell((8.,)*3));initial=(((1e308,)*3,(-1e308,)*3),);native=motion(state,PronyLangevinIntegrator('1/0',((0.,1e308),(0.,1e308)),71,initial_auxiliary=initial),[],.001,3)
    for frame in native:np.testing.assert_array_equal(frame.velocities,native[0].velocities);np.testing.assert_array_equal(prony_force(frame),0.)
    continuation(args.out/'large-cancelling-auxiliaries.npz',native,mid=1);records.append(dict(case='large-cancelling-auxiliaries',frames=len(native),exact_auxiliary_random_checkpoint=True));state=sample();native=motion(state,PronyLangevinIntegrator('1/0',TERMS['one'],71,particles=(),zero=True),[],1e308,2);continuation(args.out/'empty-group.npz',native,mid=1)
    if not np.array_equal(native[0].positions,native[-1].positions):raise AssertionError('Prony empty group')
    records.append(dict(case='empty-group',frames=len(native),exact_auxiliary_random_checkpoint=True));return records


def source_audits(args):
    records=[]
    for tag,temperature,terms,dt,zero in (('source-dimensional-noise',1e200,((1e200,1e200),),1e-200,False),('source-single-zero-noise',1e308,((1e308,1.),),1.,True)):
        root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((8.,)*3));commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *',source_fix(terms,temperature,frozen=True,zero=zero),'timestep '+str(dt),'thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr);raw=dump_rows(root/'owners.dump',1) if (root/'owners.dump').exists() else []
        if not (completed.returncode or len(raw)<2 or not np.isfinite(raw[-1]).all()):raise AssertionError(('expected actual source Prony dimensional range failure',tag))
        native=motion(state,PronyLangevinIntegrator(temperature,terms,271828,frozen=True,zero=zero),[],dt,1);continuation(root/'phase.npz',native,mid=0)
        if not np.isfinite(native[-1].velocities).all() or not np.isfinite(prony_auxiliary(native[-1])).all():raise AssertionError('finite native Prony range audit')
        reason='source takes an infinite square-root prefactor before multiplying the rounded zero exponential complement; native combines the dimensional variance' if not zero else 'source generates infinite noise before its complete singleton projection; native samples the stream but omits the canceled amplitude';records.append(dict(case=tag,source_exit_code=completed.returncode,source_dump_frames=len(raw),native_velocity=native[-1].velocities.tolist(),native_auxiliary=prony_auxiliary(native[-1]).tolist(),reason=reason,frames=len(native),exact_auxiliary_random_checkpoint=True))
    return records


def native_controls(args):
    from matterweave import SelfPropulsion,ChargeDynamics,ChargeEquilibration,Recenter
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    records=[]
    for distribution,family,kind in product(('uniform','gaussian'),('one','two'),('spring','drag','active','charge')):
        state=sample(True);models=[Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8)]
        if kind=='spring':models=[ParticleSprings.from_state(state,stiffness=.7)]
        elif kind=='drag':models.append(ViscousDrag(.02))
        elif kind=='active':models.append(SelfPropulsion(.01,mode='velocity'))
        else:
            state=replace(state,charges=(.2,-.2,.1,-.1),charge_velocities=(.1,-.1,.05,-.05));models.extend((ChargeDynamics(ChargeEquilibration(tuple((i,0.,3.) for i in state.types),cutoff=3.),mass=.3),Recenter((2.5,None,None))))
        native=motion(state,PronyLangevinIntegrator(.02,TERMS[family],71,distribution=distribution),models,.001,12);root=args.out/('native-'+distribution+'-'+family+'-'+kind);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',native,mid=3);records.append(dict(case=root.name,frames=len(native),exact_auxiliary_random_checkpoint=True))
    for reseed in (False,True):
        state=sample();root=args.out/('protocol-reseed' if reseed else 'protocol-carry');root.mkdir(parents=True,exist_ok=True);model=PronyLangevinIntegrator('.02+.001*s',TERMS['one'],71,frozen=True);second=replace(model,seed=72 if reseed else 71,terms=((.7,.4),),distribution='gaussian',zero=True);payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=model.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())]),indent=2)+'\n';path=root/'input.json';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',native,mid=7,protocol=True);records.append(dict(case=root.name,frames=len(native),deleted_input=True,reseed=reseed,exact_auxiliary_random_checkpoint=True))
    return records


def source_clock_control(args):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'source-protocol-temperature-clock';root.mkdir(parents=True,exist_ok=True);state=sample();terms=TERMS['one'];outputs={};native_outputs={};checkpoints=0
    for tag,first,last in (('constant',1.,1.),('ramp',.05,.4)):
        folder=root/tag;folder.mkdir(parents=True,exist_ok=True);commands=source_setup(state,folder)+['pair_style zero .1','pair_coeff * *',source_fix(terms,first,last,frozen=True),'timestep .01','thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 5 start 0 stop 12','timestep .02','run 7 start 0 stop 12'];run_source(args,folder,commands,2);lines=(folder/'owners.dump').read_text().splitlines();steps=[int(lines[i+1]) for i,line in enumerate(lines) if line=='ITEM: TIMESTEP'];raw=dump_rows(folder/'owners.dump',4);outputs[tag]={step:row[:,4:7] for step,row in zip(steps,raw)};model=PronyLangevinIntegrator(first,terms,271828,frozen=True,final_temperature=last,ramp_steps=12);payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=model.to_dict(),dt=.01,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.02)]),indent=2)+'\n';path=folder/'input.json';path.write_text(payload);(folder/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));native_outputs[tag]={frame.step:frame.velocities for frame in native}
        for index in (3,5,6,8):
            path=folder/('phase-'+str(index)+'.npz');save_checkpoint(path,native[index]);tail=list(restart(path,steps=None,pressure=True))
            if len(tail)!=len(native[index:]):raise AssertionError('Prony clock protocol continuation count')
            for a,b in zip(tail,native[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);assert a.integrator_state==b.integrator_state and a.pressure_tensor==b.pressure_tensor
            checkpoints+=1
    errors={};mass=np.asarray(state.masses)[:,None]
    for backend,pair in (('source',outputs),('native',native_outputs)):
        auxiliary={tag:np.zeros((4,3)) for tag in pair};error=0.
        for step in range(1,13):
            dt=.01 if step<=5 else .02;theta=exp(-dt/.3);noises={}
            for tag in pair:
                old=auxiliary[tag];half=pair[tag][step-1]+dt*old/(2*mass);new=(pair[tag][step]-half)*2*mass/dt;noises[tag]=new-theta*old+(1-theta)*.5*half;auxiliary[tag]=new
            base=noises['constant'];ramp=noises['ramp'];wanted=.05+(.4-.05)*(step-1)/12;inferred=float(np.sum(base*ramp)/np.sum(base*base))**2;error=max(error,abs(inferred-wanted))
        if error>2e-11:raise AssertionError(('Prony inferred lagged target clock',backend,error))
        errors[backend]=error
    return dict(case=root.name,source_common_random_temperature_error=errors['source'],native_common_random_temperature_error=errors['native'],steps=12,deleted_input=True,exact_protocol_checkpoints=checkpoints)


def source_restart_controls(args):
    records=[]
    for family,frozen,zero in (('one',False,False),('one',True,True),('two',False,True),('two',True,False)):
        root=args.out/('source-restart-'+family+'-'+str(frozen)+'-'+str(zero));root.mkdir(parents=True,exist_ok=True);state=State((0,1,2),(1.,2.,3.),((1.,2.,3.),(2.2,2.3,3.2),(3.5,2.4,3.3)),((.1,-.05,.02),(-.2,.04,-.03),(.03,.02,-.04)),Cell((8.,)*3),types=(1,2,3));terms=TERMS[family];fix=source_fix(terms,.2,frozen=frozen,zero=zero,group='selected');output=['thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g'];commands=source_setup(state,root)+['pair_style morse 1.8','pair_coeff * * .03 1.3 1.1','group selected id 1 3',fix,'timestep .001']+output+['run 5','write_restart phase.restart','run 7'];run_source(args,root,commands,2);expected=dump_rows(root/'owners.dump',3);folder=root/'resume';folder.mkdir(exist_ok=True);commands=['read_restart ../phase.restart','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes','group selected id 1 3',fix]+output+['run 7'];run_source(args,folder,commands,2);actual=dump_rows(folder/'owners.dump',3);wanted=expected[-8:]
        if len(actual)!=8:raise AssertionError('source GLD restart dump count')
        for a,b in zip(actual,wanted):np.testing.assert_array_equal(a,b)
        record=dict(case=root.name,owners=3,selected_rows=[0,2],source_exact_position_velocity_force_restart=True,restarted_frames=8,source_distribution='uniform',same_rank_count=True,source_unmodified=True);records.append(record);print(json.dumps(record),flush=True)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--restart-only',action='store_true');args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True)
    if args.restart_only:(args.out/'source-restart-controls.json').write_text(json.dumps(source_restart_controls(args),indent=2)+'\n');return
    source=[source_control(args,*values) for values in product(TERMS,('free','morse','spring','drag'),(False,True),(False,True),(.001,.01),(False,True),(False,True))];checks=independent(args);statistics=statistical_controls(args);native=native_controls(args);audits=source_audits(args);ranges=range_controls(args);clock=source_clock_control(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_distribution='uniform (GLD_UNIFORM_DISTRO)',source_controls=source,independent=checks,statistical_controls=statistics,native_controls=native,source_audits=audits,range_controls=ranges,source_protocol_clock=clock);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['frames'] for row in source),independent=len(checks),statistical_controls=len(statistics),native_controls=len(native),source_audits=len(audits),range_controls=len(ranges),exact_checkpoints=len(source)+len(statistics)+len(native)+len(audits)+len(ranges)+clock['exact_protocol_checkpoints'])),flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""BAOAB source paths, split recurrences, projected Gaussian laws and restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import BAOABIntegrator,baoab_heat,State,Cell,Morse,ParticleSprings,ViscousDrag
from matterweave.native import potential_spec
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from benchmarks.fast_forward_langevin import sample,source_setup,motion


def source_control(args,mode,kind,skew,subset,tau,dt):
    tag='-'.join(map(str,(mode,kind,int(skew),int(subset),tau,dt)));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=sample(skew);selected=(0,2) if subset else (0,1,2,3);model=BAOABIntegrator(0.,tau,271828,zero=mode,particles=selected);commands=source_setup(state,root);models=[]
    if kind in ('morse','drag'):
        commands+=['pair_style morse 1.8','pair_coeff * * .03 1.3 1.1'];models.append(Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8))
    else:commands+=['pair_style zero .1','pair_coeff * *']
    if kind=='spring':
        models.append(ParticleSprings.from_state(state,stiffness=.7));commands+=['fix springs all spring/self .7','fix_modify springs energy yes']
    if kind=='drag':models.append(ViscousDrag(.02));commands+=['fix friction all viscous .02']
    commands+=['group selected id '+' '.join(str(i+1) for i in selected),'fix evolve selected baoab 0 0 '+str(tau)+' 271828 zero '+('yes' if mode else 'no'),'timestep '+str(dt),'thermo 1','thermo_style custom step pe ke f_evolve press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 8'];thermo=run_source(args,root,commands,11);raw=dump_rows(root/'owners.dump',4);native=motion(state,model,models,dt,8);maximum=np.zeros(7)
    if len(thermo)!=9 or len(raw)!=9:raise AssertionError('BAOAB source frame count')
    for row,owners,frame in zip(thermo,raw,native):maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),abs(baoab_heat(frame)-row[3]),max(abs(frame.pressure_tensor.scalar-row[4]),np.max(abs(np.asarray(frame.pressure_tensor)-row[5:])))))
    if not np.isfinite(maximum).all() or max(maximum)>4e-12:raise AssertionError((tag,maximum))
    continuation(root/'phase.npz',native);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,integrator=model.to_dict(),potentials=[potential_spec(p) for p in models],dt=dt,steps=8),indent=2)+'\n');record=dict(case=tag,frames=len(native),exact_random_heat_checkpoint=True,**dict(zip(('max_position','max_velocity','max_force','max_potential','max_kinetic','max_heat','max_pressure'),map(float,maximum))));print(json.dumps(record),flush=True);return record

def native_controls(args):
    from matterweave import SelfPropulsion,SelfAlignment,ChargeDynamics,ChargeEquilibration,Recenter,HeatDrive
    records=[]
    for mode,kind in product((False,True),('spring','drag','active','charge')):
        state=sample(True);model=BAOABIntegrator(.02,.03,71,zero=mode);models=[Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8)]
        if kind=='spring':models=[ParticleSprings.from_state(state,stiffness=.7),HeatDrive(.0001,every=3)]
        elif kind=='drag':models.append(ViscousDrag(.02))
        elif kind=='active':models.append(SelfPropulsion(.01,mode='velocity'))
        else:
            state=replace(state,charges=(.2,-.2,.1,-.1),charge_velocities=(.1,-.1,.05,-.05));models.extend((ChargeDynamics(ChargeEquilibration(tuple((i,0.,3.) for i in state.types),cutoff=3.),mass=.3),Recenter((2.5,None,None))))
        native=motion(state,model,models,.001,12);root=args.out/('native-'+str(mode)+'-'+kind);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',native,mid=3);records.append(dict(case=root.name,frames=len(native),exact_random_heat_checkpoint=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    for reseed in (False,True):
        state=sample();first=BAOABIntegrator('.02+.001*s',.03,71,zero=False);second=replace(first,seed=72 if reseed else 71,zero=True);root=args.out/('protocol-reseed' if reseed else 'protocol-carry');root.mkdir(parents=True,exist_ok=True);path=root/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())]),indent=2)+'\n';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',native,mid=7,protocol=True);records.append(dict(case=root.name,frames=len(native),deleted_input=True,exact_random_heat_checkpoint=True))
    return records



def source_clock_control(args):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'source-protocol-temperature-clock';root.mkdir(parents=True,exist_ok=True);state=sample();outputs={};native_outputs={};checkpoints=0
    for tag,first,last in (('constant',1.,1.),('ramp',.05,.4)):
        folder=root/tag;folder.mkdir(parents=True,exist_ok=True);commands=source_setup(state,folder)+['pair_style zero .1','pair_coeff * *','fix evolve all baoab '+str(first)+' '+str(last)+' .03 271828','timestep .001','thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 5 start 0 stop 12','timestep .002','run 7 start 0 stop 12'];run_source(args,folder,commands,2);lines=(folder/'owners.dump').read_text().splitlines();steps=[int(lines[i+1]) for i,line in enumerate(lines) if line=='ITEM: TIMESTEP'];raw=dump_rows(folder/'owners.dump',4);outputs[tag]={step:row[:,4:7] for step,row in zip(steps,raw)};model=BAOABIntegrator(first,.03,271828,final_temperature=last,ramp_steps=12);path=folder/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=model.to_dict(),dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n';path.write_text(payload);(folder/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));native_outputs[tag]={frame.step:frame.velocities for frame in native}
        for index in (3,5,6,8):
            saved=folder/('phase-'+str(index)+'.npz');save_checkpoint(saved,native[index]);tail=list(restart(saved,steps=None,pressure=True))
            if len(tail)!=len(native[index:]):raise AssertionError('BAOAB clock protocol continuation length')
            for a,b in zip(tail,native[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);assert a.integrator_state==b.integrator_state
            checkpoints+=1
    source_error=native_error=0.
    for pair,which in ((outputs,'source'),(native_outputs,'native')):
        error=0.
        for step in range(1,13):
            dt=.001 if step<=5 else .002;c=exp(-dt/.03);base=pair['constant'][step]-c*pair['constant'][step-1];ramp=pair['ramp'][step]-c*pair['ramp'][step-1];wanted=.05+(.4-.05)*step/12;inferred=float(np.sum(base*ramp)/np.sum(base*base))**2;error=max(error,abs(inferred-wanted))
        if error>2e-12:raise AssertionError('source/native BAOAB inferred lagged temperature clock')
        if which=='source':source_error=error
        else:native_error=error
    return dict(case=root.name,source_common_random_temperature_error=source_error,native_common_random_temperature_error=native_error,steps=12,deleted_input=True,exact_protocol_checkpoints=checkpoints)


def independent(args):
    records=[]
    for index,zero in product(range(8),(False,True)):
        state=sample();dt=.0005*(index+1);tau=.01+.003*index;temperature=.01*(index+1);seed=731+index;model=BAOABIntegrator(temperature,tau,seed,zero=zero);native=motion(state,model,[ParticleSprings.from_state(state,stiffness=.7)],dt,12);rng=Random(seed);maximum=np.zeros(4)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;m=list(map(D,state.masses));h=D(dt);carry=(-h/D(tau)).exp();sigma=[((1-carry*carry)*D(temperature)/mass).sqrt() for mass in m];v=[list(map(D,row)) for row in state.velocities];x=[list(map(D,row)) for row in state.positions];reference=[row[:] for row in x];f=[[D(0)]*3 for _ in m];heat=D(0)
            for frame in native[1:]:
                for i in range(len(m)):v[i]=[value+h*force/(2*m[i]) for value,force in zip(v[i],f[i])];x[i]=[value+h*speed/2 for value,speed in zip(x[i],v[i])]
                before=[row[:] for row in v];noise=[[sigma[i]*D(rng.gauss(0.,1.)) for axis in range(3)] for i in range(len(m))];correction=[sum(m[i]*noise[i][axis] for i in range(len(m)))/sum(m) if zero else D(0) for axis in range(3)]
                for i in range(len(m)):v[i]=[carry*old+draw-bias for old,draw,bias in zip(v[i],noise[i],correction)];heat+=m[i]*sum(a*a-b*b for a,b in zip(before[i],v[i]))/2;x[i]=[value+h*speed/2 for value,speed in zip(x[i],v[i])];f[i]=[-D(.7)*(value-origin) for value,origin in zip(x[i],reference[i])];v[i]=[value+h*force/(2*m[i]) for value,force in zip(v[i],f[i])]
                maximum=np.maximum(maximum,(np.max(abs(np.asarray(x,dtype=float)-frame.positions)),np.max(abs(np.asarray(v,dtype=float)-frame.velocities)),np.max(abs(np.asarray(f,dtype=float)-frame.forces)),abs(float(heat)-baoab_heat(frame))))
        if max(maximum)>2e-12:raise AssertionError(('100-digit BAOAB recurrence',index,zero,maximum))
        records.append(dict(case='decimal-'+str(index)+'-'+str(zero),**dict(zip(('max_position','max_velocity','max_force','max_heat'),map(float,maximum)))))
    for index in range(8):
        state=sample();dt=.001*(index+1);tau=.03;native=motion(state,BAOABIntegrator(0.,tau,71),[],dt,12)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;c=(-D(dt)/D(tau)).exp();v=np.asarray(state.velocities);wanted_v=v*float(c**12);wanted_x=np.asarray(state.positions)+v*float(D(dt)*(1+c)*(1-c**12)/(2*(1-c)))
        error=max(float(np.max(abs(wanted_v-native[-1].velocities))),float(np.max(abs(wanted_x-native[-1].positions))))
        if error>5e-14:raise AssertionError('closed BAOAB free cooling')
        records.append(dict(case='closed-free-'+str(index),max_position_velocity=error))
    return records


def gaussian_control(values,masses,variance,zero):
    total=sum(masses);checks=[];count=len(masses)
    for mass in sorted(set(masses)):
        chosen=np.flatnonzero(np.asarray(masses)==mass);n=len(chosen);data=values[chosen];mean=np.mean(data,axis=0);second=np.mean(data*data,axis=0);wanted=variance*(1/mass-(1/total if zero else 0.));mean_se=sqrt(max(0.,variance*(1/(n*mass)-(1/total if zero else 0.))));second_se=sqrt(2*(n*wanted*wanted+(n*(n-1)*variance*variance/(total*total) if zero else 0.)))/n
        if np.max(abs(mean))>6*mean_se+2e-13 or np.max(abs(second-wanted))>6*second_se+2e-13:raise AssertionError('BAOAB projected Gaussian moments')
        checks.append(dict(mass=mass,samples=n,mean=mean.tolist(),second_moment=second.tolist(),expected_variance=wanted,mean_standard_error=mean_se,second_standard_error=second_se,predefined_standard_errors=6))
    kinetic=float(np.sum(np.asarray(masses)[:,None]*values*values)/2);degrees=3*(count-1 if zero else count);expected=variance*degrees/2;se=variance*sqrt(degrees/2)
    if abs(kinetic-expected)>6*se+2e-13:raise AssertionError('BAOAB projected chi-square kinetic energy')
    momentum=np.sum(np.asarray(masses)[:,None]*values,axis=0)
    if zero and np.max(abs(momentum))>2e-10:raise AssertionError('BAOAB zero random momentum')
    return dict(mass_groups=checks,kinetic=kinetic,expected_kinetic=expected,kinetic_standard_error=se,momentum=momentum.tolist())


def statistical_controls(args):
    records=[];count=2048;dt=.01;positions=tuple((1.+(i%16)*.5,1.+((i//16)%16)*.5,1.+(i//256)*.5) for i in range(count));masses=tuple(float(1+i%4) for i in range(count));state=State(range(count),masses,positions,((0.,)*3,)*count,Cell((16.,)*3),types=tuple(1+i%4 for i in range(count)))
    for zero,temperature,tau in product((False,True),(.1,.3),(.03,.1)):
        root=args.out/('statistics-'+str(zero)+'-'+str(temperature)+'-'+str(tau));root.mkdir(parents=True,exist_ok=True);commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix evolve all baoab '+str(temperature)+' '+str(temperature)+' '+str(tau)+' 271828 zero '+('yes' if zero else 'no'),'timestep '+str(dt),'thermo 1','thermo_style custom step pe ke f_evolve','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];thermo=run_source(args,root,commands,4);raw=dump_rows(root/'owners.dump',count);native=motion(state,BAOABIntegrator(temperature,tau,271828,zero=zero),[],dt,1);variance=temperature*(1-exp(-2*dt/tau));source_check=gaussian_control(raw[-1][:,4:7],masses,variance,zero);native_check=gaussian_control(native[-1].velocities,masses,variance,zero);continuation(root/'phase.npz',native,mid=0);record=dict(case=root.name,owners=count,source=source_check,native=native_check,source_heat=thermo[-1][3],native_heat=baoab_heat(native[-1]),source_native_generators_differ=True,exact_random_heat_checkpoint=True);records.append(record);print(json.dumps(record),flush=True)
    return records


def source_audits(args):
    records=[]
    root=args.out/'source-zero-momentum-heat';root.mkdir(parents=True,exist_ok=True);state=State((0,),(2.,),((1.,2.,3.),),((0.,)*3,),Cell((8.,)*3));commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix evolve all baoab .2 .2 .03 271828 zero yes','timestep .01','thermo 1','thermo_style custom step pe ke f_evolve','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];thermo=run_source(args,root,commands,4);raw=dump_rows(root/'owners.dump',1);native=motion(state,BAOABIntegrator(.2,.03,271828,zero=True),[],.01,3)
    if abs(thermo[-1][2])>1e-25 or thermo[-1][3]>=-1e-8 or np.max(abs(raw[-1][:,4:7]))>1e-14 or native[1].kinetic_energy or baoab_heat(native[1]):raise AssertionError('actual source projected-noise heat audit')
    continuation(root/'phase.npz',native,mid=1);records.append(dict(case=root.name,source_kinetic=thermo[-1][2],source_heat=thermo[-1][3],native_kinetic=native[1].kinetic_energy,native_heat=baoab_heat(native[1]),reason='source tallies kinetic change before zero-momentum correction; native tallies the actual corrected bath velocities',frames=len(native),exact_random_heat_checkpoint=True))
    root=args.out/'source-small-dimensional-noise';root.mkdir(parents=True,exist_ok=True);state=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2,Cell((8.,)*3));commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix evolve all baoab 1e200 1e200 1e200 271828','timestep 1e-200','thermo 1','thermo_style custom step pe ke f_evolve','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,4);raw=dump_rows(root/'owners.dump',2);native=motion(state,BAOABIntegrator(1e200,1e200,271828),[],1e-200,3)
    if np.any(raw[-1][:,4:7]) or native[1].kinetic_energy<=0:raise AssertionError('actual source dimensionless-product underflow audit')
    continuation(root/'phase.npz',native,mid=1);records.append(dict(case=root.name,source_final_velocity_zero=True,native_kinetic=native[1].kinetic_energy,reason='source gamma*dt underflows before expm1; native retains the dimensional noise product',frames=len(native),exact_random_heat_checkpoint=True));return records


def range_controls(args):
    state=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2,Cell((8.,)*3));native=motion(state,BAOABIntegrator(1e200,1e200,71),[],1e-200,3);maximum=0.
    with localcontext() as ctx:
        ctx.prec=500;D=Decimal;c=(-D(1e-200)/D(1e200)).exp();sigma=((1-c*c)*D(1e200)).sqrt();rng=Random(71);v=[[D(0)]*3 for _ in range(2)]
        for frame in native[1:]:
            v=[[c*old+sigma*D(rng.gauss(0.,1.)) for old in row] for row in v]
            for expected,actual in zip(np.asarray(v,dtype=float).flat,frame.velocities.flat):maximum=max(maximum,abs(expected/actual-1) if actual else abs(expected))
    if maximum>2e-14:raise AssertionError('500-digit BAOAB dimensional noise')
    continuation(args.out/'small-dimensional-noise.npz',native,mid=1);records=[dict(case='500-digit-dimensional-noise',frames=len(native),max_relative_velocity=maximum,exact_random_heat_checkpoint=True)];state=sample();native=motion(state,BAOABIntegrator('1/0',1e-308,71,particles=()),[],1e308,2);continuation(args.out/'empty-group.npz',native,mid=1)
    if not np.array_equal(native[0].positions,native[-1].positions):raise AssertionError('BAOAB empty group')
    records.append(dict(case='empty-group',frames=len(native),exact_random_heat_checkpoint=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[source_control(args,*values) for values in product((False,True),('free','morse','spring','drag'),(False,True),(False,True),(.01,.03),(.0001,.001))];checks=independent(args);statistics=statistical_controls(args);native=native_controls(args);audits=source_audits(args);ranges=range_controls(args);clock=source_clock_control(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=source,independent=checks,statistical_controls=statistics,native_controls=native,source_audits=audits,range_controls=ranges,source_protocol_clock=clock);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['frames'] for row in source),independent=len(checks),statistical_controls=len(statistics),native_controls=len(native),source_audits=len(audits),range_controls=len(ranges),exact_checkpoints=len(source)+len(statistics)+len(native)+len(audits)+len(ranges)+clock['exact_protocol_checkpoints'])),flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Eight GJ methods, on-site/half-step velocities, source laws and restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,log,sqrt
from pathlib import Path
import platform
from random import Random

import numpy as np

from matterweave import GJFIntegrator,gjf_timestep,gjf_onsite,State,Cell,Morse,ParticleSprings,ViscousDrag
from matterweave.native import potential_spec
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from benchmarks.fast_forward_langevin import sample,source_setup,motion


def setup(method,index,tau=.03):
    c2=(.7,.9)[index] if method==7 else None;dt=gjf_timestep(tau,c2) if method==7 else (.0001,.001)[index];return dt,c2


def source_control(args,method,velocity,kind,skew,subset,index):
    tag='-'.join(map(str,(method,velocity,kind,int(skew),int(subset),index)));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=sample(skew);dt,c2=setup(method,index);selected=(0,2) if subset else (0,1,2,3);model=GJFIntegrator(0.,.03,271828,method=method,velocity=velocity,c2=c2,particles=selected);commands=source_setup(state,root);models=[]
    if kind in ('morse','drag'):commands+=['pair_style morse 1.8','pair_coeff * * .03 1.3 1.1'];models.append(Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8))
    else:commands+=['pair_style zero .1','pair_coeff * *']
    if kind=='spring':models.append(ParticleSprings.from_state(state,stiffness=.7));commands+=['fix springs all spring/self .7','fix_modify springs energy yes']
    if kind=='drag':models.append(ViscousDrag(.02));commands+=['fix friction all viscous .02']
    commands+=['group selected id '+' '.join(str(i+1) for i in selected),'fix evolve selected gjf 0 0 .03 271828 vel '+velocity+' method '+str(method)+(' '+str(c2) if method==7 else ''),'timestep '+str(dt),'thermo 1','thermo_style custom step pe ke press pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 8'];thermo=run_source(args,root,commands,10);raw=dump_rows(root/'owners.dump',4);native=motion(state,model,models,dt,8);maximum=np.zeros(6)
    if len(thermo)!=9 or len(raw)!=9:raise AssertionError('GJF source frame count')
    for row,owners,frame in zip(thermo,raw,native):maximum=np.maximum(maximum,(np.max(abs(frame.positions-owners[:,1:4])),np.max(abs(frame.velocities-owners[:,4:7])),np.max(abs(frame.forces-owners[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),max(abs(frame.pressure_tensor.scalar-row[3]),np.max(abs(np.asarray(frame.pressure_tensor)-row[4:])))))
    if not np.isfinite(maximum).all() or max(maximum)>8e-12:raise AssertionError((tag,maximum))
    continuation(root/'phase.npz',native);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,tilts=state.cell.tilts,integrator=model.to_dict(),potentials=[potential_spec(p) for p in models],dt=dt,steps=8),indent=2)+'\n');record=dict(case=tag,frames=len(native),exact_onsite_random_checkpoint=True,**dict(zip(('max_position','max_velocity','max_force','max_potential','max_kinetic','max_pressure'),map(float,maximum))));print(json.dumps(record),flush=True);return record


def decimal_coefficients(method,dt,tau,c2):
    D=Decimal;r=D(dt)/D(tau)
    if method==1:a=(1-r/2)/(1+r/2)
    elif method==2:a=(-r).exp()
    elif method==3:a=1-r
    elif method==4:a=2/((1+4*r).sqrt()+1)
    elif method==5:a=1/(1+r)
    elif method==6:a=1/(1+r/2)**2
    elif method==7:a=D(c2)
    else:a=1/((1+r*r).sqrt()+r)
    return a,(1+a)/2,(1-a)/r


def independent(args):
    records=[]
    for method,choice,index in product(range(1,9),('vhalf','vfull'),range(2)):
        dt,c2=setup(method,index);temperature=.01*(index+1);seed=731+index;state=State((0,1,2),(1.,2.,3.),((1.,2.,3.),(3.,2.,1.),(2.,3.,1.)),((.1,-.2,.3),(-.2,.1,.4),(.1,.2,-.3)),Cell((8.,)*3));native=motion(state,GJFIntegrator(temperature,.03,seed,method=method,velocity=choice,c2=c2),[ParticleSprings.from_state(state,stiffness=.7)],dt,12);rng=Random(seed);maximum=np.zeros(5)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;a,b,c=decimal_coefficients(method,dt,.03,c2);q=(c/b).sqrt();h=D(dt);m=list(map(D,state.masses));v=[list(map(D,row)) for row in state.velocities];x=[list(map(D,row)) for row in state.positions];reference=[row[:] for row in x];f=[[D(0)]*3 for _ in m]
            for frame in native[1:]:
                middle=[]
                for i in range(len(m)):
                    kick=[value+q*h*force/(2*m[i]) for value,force in zip(v[i],f[i])];x[i]=[value+q*h*speed/2 for value,speed in zip(x[i],kick)];sigma=(c*h*D(temperature)/(2*D(.03)*m[i])).sqrt();draw=[D(rng.gauss(0.,1.)) for axis in range(3)];mid=[b.sqrt()*speed+sigma*g for speed,g in zip(kick,draw)];middle.append(mid);v[i]=[a*speed+2*b.sqrt()*sigma*g for speed,g in zip(kick,draw)];x[i]=[value+q*h*speed/2 for value,speed in zip(x[i],v[i])];f[i]=[-D(.7)*(value-origin) for value,origin in zip(x[i],reference[i])];v[i]=[speed+q*h*force/(2*m[i]) for speed,force in zip(v[i],f[i])]
                measured=middle if choice=='vhalf' else v;maximum=np.maximum(maximum,(np.max(abs(np.asarray(x,dtype=float)-frame.positions)),np.max(abs(np.asarray(measured,dtype=float)-frame.velocities)),np.max(abs(np.asarray(v,dtype=float)-gjf_onsite(frame))),np.max(abs(np.asarray(f,dtype=float)-frame.forces)),abs(float(sum(m[i]*sum(value*value for value in measured[i])/2 for i in range(len(m))))-frame.kinetic_energy)))
        if max(maximum)>3e-12:raise AssertionError(('100-digit GJF splitting',method,choice,index,maximum))
        records.append(dict(case='decimal-'+str(method)+'-'+choice+'-'+str(index),**dict(zip(('max_position','max_velocity','max_onsite','max_force','max_kinetic'),map(float,maximum)))))
    return records


def statistical_controls(args):
    from benchmarks.generalized_langevin import covariance_check
    records=[];count=512;steps=16;k=2.;temperature=.2;tau=1.;reference_positions=tuple((4.+(i%8)*.5,4.+((i//8)%8)*.5,4.+(i//64)*.5) for i in range(count))
    for method,choice in product(range(1,9),('vhalf','vfull')):
        dt=gjf_timestep(tau,.2) if method==7 else 1.;c2=.2 if method==7 else None;mass=2. if method in (3,7) else 1.
        with localcontext() as ctx:
            ctx.prec=100;a,b,c=map(float,decimal_coefficients(method,dt,tau,c2))
        effective=dt*sqrt(c/b);var_full=temperature/mass*(1-effective*effective*k/(4*mass));cross=effective*sqrt(b)*temperature/(2*mass) if choice=='vhalf' else 0.;wanted=np.asarray(((temperature/k,cross),(cross,temperature/mass if choice=='vhalf' else var_full)));rng=Random(987);offset=np.asarray([[sqrt(temperature/k)*rng.gauss(0.,1.) for axis in range(3)] for i in range(count)]);velocity=tuple(tuple(sqrt(var_full)*rng.gauss(0.,1.) for axis in range(3)) for i in range(count));reference=State(range(count),(mass,)*count,reference_positions,velocity,Cell((16.,)*3));state=replace(reference,positions=tuple(map(tuple,np.asarray(reference_positions)+offset)));root=args.out/('statistics-'+str(method)+'-'+choice);root.mkdir(parents=True,exist_ok=True);commands=source_setup(reference,root)+['pair_style zero .1','pair_coeff * *','fix springs all spring/self '+str(k),'fix_modify springs energy yes'];commands+=['set atom '+str(i+1)+' x '+format(p[0],'.17g')+' y '+format(p[1],'.17g')+' z '+format(p[2],'.17g') for i,p in enumerate(state.positions)];commands+=['fix evolve all gjf '+str(temperature)+' '+str(temperature)+' '+str(tau)+' 271828 vel '+choice+' method '+str(method)+(' '+str(c2) if method==7 else ''),'timestep '+str(dt),'thermo '+str(steps),'thermo_style custom step pe','thermo_modify norm no','dump owners all custom '+str(steps)+' owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run '+str(steps)];run_source(args,root,commands,2);source=dump_rows(root/'owners.dump',count)[-1];native=motion(state,GJFIntegrator(temperature,tau,271828,method=method,velocity=choice,c2=c2),[ParticleSprings.from_state(reference,stiffness=k)],dt,steps);source_values=np.stack(((source[:,1:4]-reference_positions).reshape(-1),source[:,4:7].reshape(-1)),axis=1);native_values=np.stack(((native[-1].positions-reference_positions).reshape(-1),native[-1].velocities.reshape(-1)),axis=1);source_check=covariance_check(source_values,wanted);native_check=covariance_check(native_values,wanted);onsite=covariance_check(gjf_onsite(native[-1]).reshape(-1,1),np.asarray(((var_full,),)));continuation(root/'phase.npz',native,mid=7);record=dict(case=root.name,owners=count,steps=steps,source=source_check,native=native_check,native_onsite=onsite,initialization='independent Gaussian invariant on-site harmonic state',source_native_generators_differ=True,exact_onsite_random_checkpoint=True);records.append(record);print(json.dumps(record),flush=True)
    return records


def native_controls(args):
    from matterweave import SelfPropulsion,SelfAlignment,ChargeDynamics,ChargeEquilibration,Recenter,HeatDrive
    records=[]
    for method,velocity,kind in product((1,4),('vhalf','vfull'),('spring','drag','active','charge')):
        state=sample(True);model=GJFIntegrator(.02,.03,71,method=method,velocity=velocity);models=[Morse(depth=.03,alpha=1.3,length=1.1,cutoff=1.8)]
        if kind=='spring':models=[ParticleSprings.from_state(state,stiffness=.7),HeatDrive(.0001,every=3)]
        elif kind=='drag':models.append(ViscousDrag(.02))
        elif kind=='active':models.append(SelfPropulsion(.01,mode='velocity'))
        else:
            state=replace(state,charges=(.2,-.2,.1,-.1),charge_velocities=(.1,-.1,.05,-.05));models.extend((ChargeDynamics(ChargeEquilibration(tuple((i,0.,3.) for i in state.types),cutoff=3.),mass=.3),Recenter((2.5,None,None))))
        native=motion(state,model,models,.001,12);root=args.out/('native-'+str(method)+'-'+velocity+'-'+kind);root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',native,mid=3);records.append(dict(case=root.name,frames=len(native),exact_onsite_random_checkpoint=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    for reseed in (False,True):
        state=sample();first=GJFIntegrator('.02+.001*s',.03,71,velocity='vhalf');second=replace(first,seed=72 if reseed else 71,method=5,velocity='vfull');root=args.out/('protocol-reseed' if reseed else 'protocol-carry');root.mkdir(parents=True,exist_ok=True);path=root/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())]),indent=2)+'\n';path.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));continuation(root/'phase.npz',native,mid=7,protocol=True);records.append(dict(case=root.name,frames=len(native),deleted_input=True,exact_onsite_random_checkpoint=True))
    return records



def source_clock_control(args):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'source-protocol-temperature-clock';root.mkdir(parents=True,exist_ok=True);state=sample();outputs={};native_outputs={};checkpoints=0
    for tag,first,last in (('constant',1.,1.),('ramp',.05,.4)):
        folder=root/tag;folder.mkdir(parents=True,exist_ok=True);commands=source_setup(state,folder)+['pair_style zero .1','pair_coeff * *','fix evolve all gjf '+str(first)+' '+str(last)+' .03 271828 vel vfull','timestep .001','thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 5 start 0 stop 12','timestep .002','run 7 start 0 stop 12'];run_source(args,folder,commands,2);lines=(folder/'owners.dump').read_text().splitlines();steps=[int(lines[i+1]) for i,line in enumerate(lines) if line=='ITEM: TIMESTEP'];raw=dump_rows(folder/'owners.dump',4);outputs[tag]={step:row[:,4:7] for step,row in zip(steps,raw)};model=GJFIntegrator(first,.03,271828,velocity='vfull',final_temperature=last,ramp_steps=12);path=folder/'input.json';payload=json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=state.cell.lengths,potentials=[],integrator=model.to_dict(),dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n';path.write_text(payload);(folder/'archived-input.json').write_text(payload);run=read_run(path);path.unlink();native=list(run_protocol(run,pressure=True));native_outputs[tag]={frame.step:frame.velocities for frame in native}
        for index in (3,5,6,8):
            saved=folder/('phase-'+str(index)+'.npz');save_checkpoint(saved,native[index]);tail=list(restart(saved,steps=None,pressure=True))
            if len(tail)!=len(native[index:]):raise AssertionError('GJF clock protocol continuation length')
            for a,b in zip(tail,native[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);assert a.integrator_state==b.integrator_state
            checkpoints+=1
    source_error=native_error=0.
    for pair,which in ((outputs,'source'),(native_outputs,'native')):
        error=0.
        for step in range(1,13):
            dt=.001 if step<=5 else .002;c=(1-dt/(2*.03))/(1+dt/(2*.03));base=pair['constant'][step]-c*pair['constant'][step-1];ramp=pair['ramp'][step]-c*pair['ramp'][step-1];wanted=.05+(.4-.05)*step/12;inferred=float(np.sum(base*ramp)/np.sum(base*base))**2;error=max(error,abs(inferred-wanted))
        if error>2e-12:raise AssertionError('source/native GJF inferred destination temperature clock')
        if which=='source':source_error=error
        else:native_error=error
    return dict(case=root.name,source_common_random_temperature_error=source_error,native_common_random_temperature_error=native_error,steps=12,deleted_input=True,exact_protocol_checkpoints=checkpoints)


def source_audits(args):
    records=[]
    for method in (2,4):
        root=args.out/('source-small-step-method-'+str(method));root.mkdir(parents=True,exist_ok=True);state=State((0,1),(1.,2.),((0.,)*3,)*2,((.1,.2,.3),(.3,.2,.1)),Cell((8.,)*3),types=(1,2));commands=source_setup(state,root)+['pair_style zero .1','pair_coeff * *','fix evolve all gjf 0 0 1 271828 vel vfull method '+str(method),'timestep 1e-20','thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,2);raw=dump_rows(root/'owners.dump',2);native=motion(state,GJFIntegrator(0.,1.,271828,method=method,velocity='vfull'),[],1e-20,3)
        if method==2:
            if np.any(raw[-1][:,1:4]) or not np.any(native[1].positions):raise AssertionError('actual source tiny-step c3 cancellation')
            reason='source exponential rounds c2 to one and c3 to zero, losing inertial drift'
        else:
            if np.any(raw[-1][:,4:7]) or not np.array_equal(native[1].velocities,native[0].velocities):raise AssertionError('actual source tiny-step method-four cancellation')
            reason='source sqrt(1+4*r)-1 cancels to zero, setting c2=0 instead of a value near one'
        continuation(root/'phase.npz',native,mid=1);records.append(dict(case=root.name,source_final_position=raw[-1][:,1:4].tolist(),source_final_velocity=raw[-1][:,4:7].tolist(),native_first_position=native[1].positions.tolist(),native_first_velocity=native[1].velocities.tolist(),reason=reason,frames=len(native),exact_onsite_random_checkpoint=True))
    return records


def range_controls(args):
    records=[]
    for method in (1,2,4,8):
        state=State((0,1,2),(1.,)*3,((0.,)*3,)*3,((0.,)*3,)*3,Cell((8.,)*3));seed=71;native=motion(state,GJFIntegrator(1e200,1e200,seed,method=method,velocity='vfull'),[],1e-200,3);maximum=0.
        with localcontext() as ctx:
            ctx.prec=500;D=Decimal;a,b,c=decimal_coefficients(method,1e-200,1e200,None);sigma=(2*b*c*D(1e-200)*D(1e200)/D(1e200)).sqrt();rng=Random(seed);v=[[D(0)]*3 for _ in range(3)]
            for frame in native[1:]:
                v=[[a*old+sigma*D(rng.gauss(0.,1.)) for old in row] for row in v]
                for expected,actual in zip(np.asarray(v,dtype=float).flat,frame.velocities.flat):maximum=max(maximum,abs(expected/actual-1) if actual else abs(expected))
        if maximum>2e-14:raise AssertionError('500-digit GJF dimensional noise')
        continuation(args.out/('small-noise-'+str(method)+'.npz'),native,mid=1);records.append(dict(case='small-noise-'+str(method),frames=len(native),max_relative_velocity=maximum,exact_onsite_random_checkpoint=True))
    state=sample();native=motion(state,GJFIntegrator('1/0',1e-308,71,particles=()),[],1e308,2);continuation(args.out/'empty-group.npz',native,mid=1)
    if not np.array_equal(native[0].positions,native[-1].positions):raise AssertionError('GJF empty group')
    records.append(dict(case='empty-group',frames=len(native),exact_onsite_random_checkpoint=True));return records


def source_restart_controls(args):
    records=[]
    for method,choice in product((1,7),('vhalf','vfull')):
        root=args.out/('source-restart-'+str(method)+'-'+choice);root.mkdir(parents=True,exist_ok=True);state=State((0,1,2),(1.,2.,3.),((1.,2.,3.),(2.2,2.3,3.2),(3.5,2.4,3.3)),((.1,-.05,.02),(-.2,.04,-.03),(.03,.02,-.04)),Cell((8.,)*3),types=(1,2,3));dt,c2=setup(method,0);fix='fix evolve all gjf .2 .2 .03 271828 vel '+choice+' method '+str(method)+(' '+str(c2) if method==7 else '');output=['thermo 1','thermo_style custom step pe','thermo_modify norm no','dump owners all custom 1 owners.dump id xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g'];commands=source_setup(state,root)+['pair_style morse 1.8','pair_coeff * * .03 1.3 1.1',fix,'timestep '+str(dt)]+output+['run 5','write_restart phase.restart','run 7'];run_source(args,root,commands,2);expected=dump_rows(root/'owners.dump',3);folder=root/'resume';folder.mkdir(exist_ok=True);commands=['read_restart ../phase.restart','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes',fix]+output+['run 7'];run_source(args,folder,commands,2);actual=dump_rows(folder/'owners.dump',3);wanted=expected[-8:]
        if len(actual)!=8 or len(wanted)!=8:raise AssertionError('source GJF restart dump count')
        for a,b in zip(actual,wanted):np.testing.assert_array_equal(a,b)
        record=dict(case=root.name,owners=3,source_exact_position_velocity_force_restart=True,restarted_frames=8,method=method,velocity=choice,same_rank_count=True,source_unmodified=True);records.append(record);print(json.dumps(record),flush=True)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--restart-only',action='store_true');args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True)
    if args.restart_only:
        (args.out/'source-restart-controls.json').write_text(json.dumps(source_restart_controls(args),indent=2)+'\n');return
    source=[source_control(args,*values) for values in product(range(1,9),('vhalf','vfull'),('free','morse','spring','drag'),(False,True),(False,True),(0,1))];checks=independent(args);statistics=statistical_controls(args);native=native_controls(args);audits=source_audits(args);ranges=range_controls(args);clock=source_clock_control(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=source,independent=checks,statistical_controls=statistics,native_controls=native,source_audits=audits,range_controls=ranges,source_protocol_clock=clock);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['frames'] for row in source),independent=len(checks),statistical_controls=len(statistics),native_controls=len(native),source_audits=len(audits),range_controls=len(ranges),exact_checkpoints=len(source)+len(statistics)+len(native)+len(audits)+len(ranges)+clock['exact_protocol_checkpoints'])),flush=True)


if __name__=='__main__':main()

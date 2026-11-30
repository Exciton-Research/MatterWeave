#!/usr/bin/env python3
"""CSLD normalized Gaussian mixing: source paths, finite-step laws and biases."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import exp,fsum,sqrt
from random import Random
from pathlib import Path
import platform
import re

import numpy as np

from matterweave import (CSLDTemperature,State,Cell,UniformField,GroupTorqueDrive,
    PlaneRegion,MovingRegion,velocity_verlet,NoseHoover,Langevin,AxisNPT,IsotropicNPT,
    AnisotropicNPT,TriclinicNPT,StressNPT,MDRContact,ChargeDynamics,ChargeEquilibration)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import reference,write_data
from benchmarks.chunk_springs import run_source
from matterweave import kinetic_analysis
from benchmarks.boolean_regions import source_regions
from benchmarks.momentum_control import state
from benchmarks.mdr import continuation


def source_control(args,mode,tau,dt,selected,forcing,unequal):
    target='cool'
    name=f'{mode}-{target}-tau{tau}-dt{dt}-{selected}-{forcing}-{unequal}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=state(unequal);commands=['pair_style zero 2','pair_coeff * *'];models=[];steps=42
    if forcing:models.append(UniformField(force=(.01,-.02,.03)));commands.extend(['fix field all addforce .01 -.02 .03','fix_modify field energy yes'])
    region=MovingRegion(PlaneRegion((4.,0.,0.),(-1.,0.,0.)),displacement=('.0002*s',0.,0.)) if selected=='region' else None;ids=(0,2,4) if selected=='half' else None;group='all'
    if ids is not None:commands.append('group selected id 1 3 5');group='selected'
    if region is not None:commands.extend(source_regions(region));commands.append('group selected dynamic all region container every 1');group='selected'
    axes=(1,0,1) if mode=='xz' else (0,1,0) if mode=='y' else (1,1,1);remove_com=mode=='com';compute='temp/com' if remove_com else 'temp/partial '+' '.join(map(str,axes)) if mode in ('xz','y') else 'temp';commands.extend(['compute thermal '+group+' '+compute,'compute_modify thermal dynamic/dof yes']);options=dict(particles=ids,region=region,axes=axes,remove_com=remove_com)
    p=CSLDTemperature(0.,tau,271828,**options);source_target='0 0'
    models.append(p);commands.extend(['fix heat '+group+f' temp/csld {source_target} {tau:.17g} 271828','fix_modify heat temp thermal']);thermo,atoms=reference(root,args.lmp,s,{},commands,dt,steps,independent_thermo=True,post_commands=['print "MW_REMOVED $(f_heat:%.17g)"']);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=dt,steps=steps,pressure=True));errors=np.zeros(6)
    for f,t,a in zip(frames,thermo,atoms):errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
    if not np.isfinite(errors).all() or max(errors)>1e-8:raise AssertionError((name,errors))
    current=s;removed=0.;path_error=0.;continuous=models[:-1]
    for f in frames[1:]:
        current=list(velocity_verlet(current,continuous,dt,1))[-1][0];r=p.response(current,dt);current=r.state;removed+=r.energy_removed;path_error=max(path_error,float(np.max(abs(np.asarray(current.velocities)-f.velocities))),float(np.max(abs(np.asarray(current.positions)-f.positions))))
    source_removed=float(re.search(r'^MW_REMOVED ([^\n]+)',(root/'screen.txt').read_text(),re.M).group(1));heat_error=abs(source_removed-removed)
    if max(path_error,heat_error)>1e-10:raise AssertionError((name,'action energy/phase',path_error,heat_error))
    continuation(args.out/(name+'.npz'),frames,mid=21);row=dict(case=name,frames=len(frames),max_errors=dict(zip(('position','velocity','force','potential_energy','kinetic_energy','pressure'),map(float,errors))),source_energy_removed=source_removed,native_energy_removed=removed,energy_removed_error=heat_error,scalar_array_path_error=path_error,exact_restart=True);print(json.dumps(row),flush=True);return row



def native_continuations(args):
    records=[];s=state();models=[GroupTorqueDrive((.01,-.02,.03)),CSLDTemperature('.2+.001*s',.03,271828,remove_com=True)];baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.2,.3))),('langevin',dict(thermostat=Langevin(.2,.3,93))),('npt-z',dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.2,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.2,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.2,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    for shape,finite in (('point',{}),('sphere',dict(radii=(.2,)*6,angular_velocities=((.1,.2,.3),)*6)),('body',dict(semiaxes=((.2,.3,.4),)*6,quaternions=((1.,0.,0.,0.),)*6,angular_momenta=((.01,.02,.03),)*6))):
        for bath,options in baths:
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0005,steps=12,pressure=True,**finite,**options));continuation(args.out/(shape+'-'+bath+'.npz'),frames,mid=6);records.append(dict(case=shape+'-'+bath,frames=len(frames),exact_restart=True))
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[models[-1]],thermostat=Langevin(.2,.3,93),dt=.0005,steps=12,pressure=True,**finite));continuation(args.out/(shape+'-plain-langevin.npz'),frames,mid=3);records.append(dict(case=shape+'-plain-langevin',frames=len(frames),exact_restart=True))
    contact=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((PlaneRegion(),None),));frames=list(periodic_md(((2.,2.,.5001),(3.,2.,.5001)),((.01,.02,-.4),(-.01,-.02,-.3)),Cell((8.,)*3,periodic=(False,)*3),masses=(1.,2.),radii=(.5,)*2,angular_velocities=((.1,.2,.3),)*2,potentials=[contact,CSLDTemperature(.1,.03,271828)],dt=.0005,steps=12,pressure=True));continuation(args.out/'mdr-control.npz',frames,mid=3);records.append(dict(case='active-mdr-control',frames=len(frames),exact_restart=True))
    q=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,0.,0.),(.05,0.,0.)),Cell((8.,)*3),masses=(1.,)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[q,CSLDTemperature(.1,.03,271828)],dt=.0005,steps=12,pressure=True));continuation(args.out/'charge-control.npz',frames,mid=3);records.append(dict(case='dynamic-charge-control',frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    path=args.out/'deleted-input.json';model=CSLDTemperature(.1,.03,271828,final_temperature=.4,ramp_steps=24,remove_com=True);path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(model)],dt=.0005,stages=[dict(name='heat',steps=12),dict(name='continue',steps=12)]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('Berendsen protocol count')
    for a,b in zip(after,frames[3:]):
        for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if a.pressure_tensor!=b.pressure_tensor or a.potential_energy!=b.potential_energy:raise AssertionError('Berendsen protocol phase')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records


def moment_check(energies,mean,variance,fourth):
    count=len(energies);actual_mean=float(np.mean(energies));actual_variance=float(np.mean((np.asarray(energies)-mean)**2));mean_se=sqrt(variance/count);variance_se=sqrt(max(0.,fourth-variance*variance)/count)
    if abs(actual_mean-mean)>6*mean_se+1e-13 or abs(actual_variance-variance)>6*variance_se+1e-13:raise AssertionError(('CSLD conditional moments outside six standard errors',actual_mean,mean,actual_variance,variance))
    return dict(samples=count,mean=actual_mean,expected_mean=mean,variance_about_expected_mean=actual_variance,expected_variance=variance,mean_standard_error=mean_se,variance_standard_error=variance_se,predefined_standard_errors=6)


def independent():
    records=[];dt=.001;steps=16
    for ratio,target,com,partial,unequal in product((.01,.1,1.),(.2,1.),(False,True),(False,True),(False,True)):
        s=state(unequal);tau=dt/ratio;axes=(True,False,True) if partial else (True,)*3;p=CSLDTemperature(target,tau,271828,axes=axes,remove_com=com);native=list(velocity_verlet(s,[p],dt,steps));maximum=np.zeros(3)
        with localcontext() as ctx:
            ctx.prec=100;D=Decimal;mass=list(map(D,s.masses));total=sum(mass);center=[sum(m*D(row[k]) for m,row in zip(mass,s.velocities))/total if com else D(0) for k in range(3)];position=[list(map(D,row)) for row in s.positions];velocity=[list(map(D,row)) for row in s.velocities];c=(-D(dt)/D(tau)).exp();dof=sum(axes)*D(len(s.ids)-1)
            for n,(current,result) in enumerate(native[1:],1):
                position=[[x+D(dt)*v for x,v in zip(row,speed)] for row,speed in zip(position,velocity)];rng=Random('matterweave-csld/271828/'+str(n));noise=[[D(rng.gauss(0.,1.))/m.sqrt() for _ in range(3)] for m in mass];bias=[sum(m*row[k] for m,row in zip(mass,noise))/total if com else D(0) for k in range(3)];thermal=[[v-b if active else D(0) for v,b,active in zip(row,bias,axes)] for row in noise];energy=sum(m*v*v/2 for m,row in zip(mass,thermal) for v in row);factor=((1-c*c)*dof*D(target)/(2*energy)).sqrt();velocity=[[b+c*(old-b)+factor*new if active else old for b,old,new,active in zip(center,row,draw,axes)] for row,draw in zip(velocity,thermal)];thermal_energy=sum(m*(v-b)**2/2 for m,row in zip(mass,velocity) for v,b,active in zip(row,center,axes) if active);maximum=np.maximum(maximum,(np.max(abs(np.asarray([[float(v) for v in row] for row in position])-current.positions)),np.max(abs(np.asarray([[float(v) for v in row] for row in velocity])-current.velocities)),abs(float(thermal_energy)-kinetic_analysis(current,axes=axes,remove_com=com).energy)))
        if max(maximum)>1e-12:raise AssertionError(('100-digit CSLD normalized velocity recurrence',ratio,target,com,partial,unequal,maximum))
        records.append(dict(case='decimal-normalized-Gaussian-mixing',ratio=ratio,target=target,remove_com=com,partial=partial,unequal=unequal,max_position=float(maximum[0]),max_velocity=float(maximum[1]),max_thermal_energy=float(maximum[2])))
    return records


def distribution(energies,old,target,ratio,dof,dimension):
    c=exp(-ratio);q=(1-c*c)*dof*target/2;mean=c*c*old+q;variance=4*c*c*old*q/dimension;fourth=3*variance*variance*dimension/(dimension+2);return moment_check(energies,mean,variance,fourth)


def statistical_controls(args):
    records=[];count=2048;dt=.02;s=replace(state(),velocities=((.1,.2,.3),)*6,step=1);dof=15.;dimension=18
    for target,ratio in product((.1,.5),(.1,1.)):
        tau=dt/ratio;root=args.out/('conditional-'+str(target)+'-'+str(ratio));root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s,{});commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq','neigh_modify every 1 delay 0 check yes','fix move all nve','fix heat all temp/csld '+str(target)+' '+str(target)+' '+str(tau)+' 271828','timestep '+str(dt),'thermo 1','thermo_style custom step ke','thermo_modify norm no format float %.17g','variable sample loop '+str(count),'label sample','velocity all set .1 .2 .3 units box','run 1 post no','print "CSLD_SAMPLE $(ke:%.17g)"','next sample','jump SELF sample'];run_source(args,root,commands,2);source=np.asarray([float(v) for v in re.findall(r'^CSLD_SAMPLE ([^\n]+)',(root/'screen.txt').read_text(),re.M)]);native=[CSLDTemperature(target,tau,index+1).response(s,dt).after.energy for index in range(count)]
        if len(source)!=count:raise AssertionError('source CSLD conditional sample count')
        row=dict(case=root.name,source=distribution(source,s.kinetic_energy,target,ratio,dof,dimension),native=distribution(native,s.kinetic_energy,target,ratio,dof,dimension),normalized_noise_dimension=dimension,kinetic_degrees_of_freedom=dof,source_native_generators_differ=True);records.append(row);(root/'native.json').write_text(json.dumps(dict(energies=native,statistics=row),indent=2)+'\n');print(json.dumps(row),flush=True)
    for target,com,partial in product((.1,.5),(False,True),(False,True)):
        s=replace(state(),step=1);axes=(True,False,True) if partial else (True,)*3;old=kinetic_analysis(s,axes=axes,remove_com=com);dimension=sum(axes)*(len(s.ids)-int(com));energies=[CSLDTemperature(target,.03,index+1,axes=axes,remove_com=com).response(s,.01).after.energy for index in range(count)];record=dict(case='native-subspace-'+str(target)+'-'+str(int(com))+'-'+str(int(partial)),remove_com=com,partial=partial,normalized_noise_dimension=dimension,kinetic_degrees_of_freedom=old.degrees_of_freedom,**distribution(energies,old.energy,target,.01/.03,old.degrees_of_freedom,dimension));records.append(record)
    return records


def source_bias_audits(args):
    records=[];s=state();old=kinetic_analysis(s,remove_com=True).center_velocity
    for mode,target in (('com',0.),('com',.2),('xz',.2)):
        name='bias-audit-'+mode+'-'+str(target);root=args.out/name;root.mkdir(parents=True,exist_ok=True);compute='temp/com' if mode=='com' else 'temp/partial 1 0 1';commands=['pair_style zero .1','pair_coeff * *','compute thermal all '+compute,'fix heat all temp/csld '+str(target)+' '+str(target)+' .03 271828','fix_modify heat temp thermal'];thermo,raw=reference(root,args.lmp,s,{},commands,.01,1,independent_thermo=True);control=CSLDTemperature(target,.03,271828,remove_com=mode=='com',axes=(True,False,True) if mode=='xz' else (True,)*3);native=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[control],dt=.01,steps=3,pressure=True));source_state=replace(s,velocities=raw[-1][:,4:7]);source_center=kinetic_analysis(source_state,remove_com=True).center_velocity;native_center=kinetic_analysis(replace(s,velocities=native[1].velocities),remove_com=True).center_velocity
        if mode=='com':
            source_error=max(abs(a-b) for a,b in zip(source_center,old));native_error=max(abs(a-b) for a,b in zip(native_center,old));reason='source computes COM bias from new random velocities before removing bias from held old velocities'
        else:
            source_error=float(np.max(abs(raw[-1][:,5]-np.asarray(s.velocities)[:,1])));native_error=float(np.max(abs(native[1].velocities[:,1]-np.asarray(s.velocities)[:,1])));reason='source mixes unprojected random inactive components before restoring the old partial bias'
        if source_error<1e-4 or native_error>2e-15:raise AssertionError('actual source CSLD bias audit')
        continuation(args.out/(name+'.npz'),native,mid=1);records.append(dict(case=name,source_bias_change=source_error,native_bias_change=native_error,reason=reason,frames=len(native),native_checkpoint_exact=True))
    return records


def range_controls(args):
    records=[]
    for tag,mass,velocity,target,dt,tau in (('small-time-heating',1.,0.,1e200,1e-200,1e200),('representable-carry',1e-300,1e300,0.,400.,1.)):
        state=State((0,1),(mass,)*2,((0.,)*3,)*2,((velocity,0.,0.),)*2,Cell((8.,)*3));control=CSLDTemperature(target,tau,71);native=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,potentials=[control],dt=dt,steps=3,pressure=True));continuation(args.out/(tag+'.npz'),native,mid=1);energy=native[1].kinetic_energy
        with localcontext() as ctx:
            ctx.prec=500;D=Decimal;h=D(dt)/D(tau);c=(-h).exp();wanted=float((1-c*c)*3*D(target)/2) if not velocity else float(sum(D(m)*sum(D(v)**2 for v in row)/2 for m,row in zip(state.masses,state.velocities))*c*c)
        error=abs(energy/wanted-1)
        if error>1e-14 or not np.isfinite(energy):raise AssertionError('500-digit CSLD dimensional range')
        records.append(dict(case=tag,frames=len(native),kinetic_energy=energy,independent_relative_error=error,exact_checkpoint=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=[source_control(args,*values) for values in product(('lab','xz','y'),(.01,.1),(.001,.003),('all','half','region'),(False,True),(False,True))];checks=independent();statistics=statistical_controls(args);native=native_continuations(args);audits=source_bias_audits(args);ranges=range_controls(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=source,independent=checks,statistical_controls=statistics,native_controls=native,source_bias_audits=audits,range_controls=ranges);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(r['frames'] for r in source),independent=len(checks),statistical_controls=len(statistics),native_controls=len(native),source_bias_audits=len(audits),range_controls=len(ranges),exact_continuations=len(source)+len(native)+len(audits)+len(ranges))),flush=True)


if __name__=='__main__':main()

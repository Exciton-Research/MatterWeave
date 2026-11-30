#!/usr/bin/env python3
"""Scheduled group/chunk momentum controls, analytic impulses and source schedules."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import fsum,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (MomentumControl,OneWayGate,UniformField,GroupTorqueDrive,PlaneRegion,
    BlockRegion,MovingRegion,State,Cell,NoseHoover,Langevin,AxisNPT,IsotropicNPT,
    AnisotropicNPT,TriclinicNPT,StressNPT,MDRContact,ChargeDynamics,ChargeEquilibration,
    velocity_verlet)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import reference
from benchmarks.boolean_regions import source_regions
from benchmarks.mdr import continuation


def state(unequal=True):
    return State(range(6),tuple(1.+.25*i if unequal else 1. for i in range(6)),((2.,2.,2.),(2.5,2.7,2.2),(3.999,2.2,3.),(4.001,2.8,2.1),(4.7,3.2,3.1),(5.2,2.4,2.9)),((.3,.2,.1),(-.1,.03,.2),(.3,-.04,.1),(-.2,.03,-.02),(-.04,-.1,.2),(.15,.1,-.2)),Cell((8.,9.,10.)),types=tuple(range(1,7)))


def flags():return ((1,0,0),(0,1,1),(1,1,1),(0,0,0))


def settings():return tuple(product(flags(),(False,True),(False,True)))


def keywords(linear,angular,rescale):return 'linear '+' '.join(str(int(v)) for v in linear)+(' angular' if angular else '')+(' rescale' if rescale else '')


def compare(args,linear,angular,rescale,every,forcing,selected,unequal=True,*,bath='nve',partition=None,order=None,dt=.001,steps=40,strict=True):
    name=''.join(str(int(v)) for v in linear)+f'-{angular}-{rescale}-{every}-{forcing}-{selected}-{unequal}-{bath}'+('-'+partition if partition else '')+('-'+order if order else '')+('-dt'+str(dt) if not strict else '');root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=state(unequal);models=[];commands=['pair_style zero 2','pair_coeff * *']
    if forcing:models.append(UniformField(force=(.01,-.02,.03)));commands.extend(['fix field all addforce .01 -.02 .03','fix_modify field energy yes'])
    region=MovingRegion(PlaneRegion((4.,0.,0.),(-1.,0.,0.)),displacement=('.0002*s',0.,0.)) if selected=='region' else None;ids=(0,2,4) if selected=='half' else None;group='all'
    if ids is not None:commands.append('group selected id 1 3 5');group='selected'
    if region is not None:commands.extend(source_regions(region));commands.append('group selected dynamic all region container every 1');group='selected'
    p=MomentumControl(every=every,linear=linear,angular=angular,rescale=rescale,particles=ids,region=region);remove='fix remove '+group+' momentum '+str(every)+' '+keywords(linear,angular,rescale)
    if partition:
        expression='(id<=3)+2*(id>3)' if partition=='static-chunks' else '1+(x>=4)';commands.extend(['variable labels atom "'+expression+'"','compute chunks all chunk/atom v_labels compress no','fix remove all momentum/chunk '+str(every)+' chunks '+keywords(linear,angular,rescale)])
        if partition=='static-chunks':models.extend((replace(p,particles=(0,1,2)),replace(p,particles=(3,4,5))))
        else:models.extend((replace(p,region=PlaneRegion((4.,0.,0.),(1.,0.,0.),side='out')),replace(p,region=PlaneRegion((4.,0.,0.),(1.,0.,0.)))))
    elif order:
        gate=OneWayGate(BlockRegion((-100.,100.)*3),'x',every=every);commands.extend(source_regions(gate.region));gate_command='fix gate all oneway '+str(every)+' container x'
        if order=='gate-first':models.extend((gate,p));commands.extend((gate_command,remove))
        else:models.extend((p,gate));commands.extend((remove,gate_command))
    else:models.append(p);commands.append(remove)
    options={};fixes=[]
    if bath=='nvt':options=dict(nvt=NoseHoover(.2,.3,tchain=1));fixes=['unfix integrate','fix integrate all nvt temp .2 .2 .3 tchain 1','fix_modify integrate temp full']
    if bath=='npt-z':options=dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',),mtk=False,tchain=1,pchain=1));fixes=['unfix integrate','fix integrate all npt temp .2 .2 .3 z .001 .001 1 mtk no tchain 1 pchain 1 fixedpoint 0 0 0','fix_modify integrate temp full press tensor']
    thermo,atoms,boxes=reference(root,args.lmp,s,{},commands,dt,steps,fixes=fixes,record_boxes=True,independent_thermo=True);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=models,dt=dt,steps=steps,pressure=True,**options));errors=np.zeros(6)
    for f,t,a,box in zip(frames,thermo,atoms,boxes):errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(f.settings.box)-box))])
    if not np.isfinite(errors).all() or (strict and max(errors)>1e-8):raise AssertionError((name,errors))
    continuation(args.out/(name+'.npz'),frames,mid=steps//2);row=dict(case=name,frames=len(frames),max_errors=dict(zip(('position','velocity','force','energy','pressure','box'),map(float,errors))),exact_restart=True)
    if not strict:row.update(source_comparison='source cached-temperature versus native current kinetic energy',dt=dt)
    print(json.dumps(row),flush=True);return row


def independent():
    records=[];s=state();mass=fsum(s.masses);center=tuple(fsum(m*x[k] for m,x in zip(s.masses,s.positions))/mass for k in range(3));mean=tuple(fsum(m*v[k] for m,v in zip(s.masses,s.velocities))/mass for k in range(3));g=(.125,-.0625,.03125);dt=.01;steps=30;field=UniformField(acceleration=g)
    for linear,every in product(tuple(product((0,1),repeat=3)),(1,3,5)):
        p=MomentumControl(every=every,linear=linear);frames=list(velocity_verlet(s,[field,p],dt,steps));position_error=velocity_error=0.
        for index,(current,result) in enumerate(frames):
            cycles,remainder=divmod(index,every);t=index*dt;interval=every*dt;last=remainder*dt;wanted=[];speed=[]
            for k,enabled in enumerate(linear):
                if cycles and enabled:wanted.append(center[k]+mean[k]*interval+.5*g[k]*(cycles*interval**2+last**2));speed.append(g[k]*last)
                else:wanted.append(center[k]+mean[k]*t+.5*g[k]*t*t);speed.append(mean[k]+g[k]*t)
            actual=tuple(fsum(m*x[k] for m,x in zip(s.masses,current.positions))/mass for k in range(3));v=tuple(fsum(m*x[k] for m,x in zip(s.masses,current.velocities))/mass for k in range(3));position_error=max(position_error,max(abs(a-b) for a,b in zip(actual,wanted)));velocity_error=max(velocity_error,max(abs(a-b) for a,b in zip(v,speed)))
        count=steps//every;interval=every*dt;removed=.5*mass*sum(((mean[k]+g[k]*interval)**2+(count-1)*(g[k]*interval)**2 if count else 0.) for k,on in enumerate(linear) if on);last,result=frames[-1];work_error=abs(result.energy+last.kinetic_energy-frames[0][1].energy-s.kinetic_energy+removed)
        if max(position_error,velocity_error,work_error)>2e-12:raise AssertionError('analytic momentum-pulse trajectory and energy loss')
        records.append(dict(case='analytic-center-pulse',linear=linear,every=every,max_position_error=position_error,max_velocity_error=velocity_error,energy_loss_error=work_error))
    for a,b,mass,rescale,omega in product((1.,2.),(.5,1.5),(.5,2.),(False,True),((0.,0.,.3),(.1,.2,.3))):
        rows=((-a,-b,0.),(-a,b,0.),(a,-b,0.),(a,b,0.));beta=.07;boost=(.3,-.2,.1)
        def cross(v):return (omega[1]*v[2]-omega[2]*v[1],omega[2]*v[0]-omega[0]*v[2],omega[0]*v[1]-omega[1]*v[0])
        velocities=tuple(tuple(t+r+beta*x for t,r,x in zip(boost,cross(row),row)) for row in rows);s0=State(range(4),(mass,)*4,rows,velocities,step=3);corrected=MomentumControl(every=3,angular=True,rescale=rescale).apply(s0);radial=tuple(tuple(beta*x for x in row) for row in rows);before=.5*mass*sum(v*v for row in velocities for v in row);after=.5*mass*sum(v*v for row in radial for v in row);factor=sqrt(before/after) if rescale else 1.;error=max(abs(v-factor*w) for row,wanted in zip(corrected.velocities,radial) for v,w in zip(row,wanted))
        if error>1e-13:raise AssertionError('independent radial/rigid momentum decomposition')
        records.append(dict(case='analytic-radial-rigid-decomposition',a=a,b=b,mass=mass,rescale=rescale,omega=omega,max_velocity_error=error))
    return records


def thermostat_consistency(args):
    records=[];refinement=[]
    for angular in (False,True):
        rows=[compare(args,(1,1,1),angular,False,3,True,'all',bath='nvt',dt=dt,steps=round(.06/dt),strict=False) for dt in (.001,.0005,.00025)];metric=[max(row['max_errors'][key] for key in ('position','velocity')) for row in rows]
        if not all(b<.7*a for a,b in zip(metric,metric[1:])):raise AssertionError(('thermostat current-kinetic refinement',angular,metric))
        records.extend(rows);refinement.append(dict(angular=angular,dt=[r['dt'] for r in rows],max_position_velocity_difference=metric,ratios=[a/b for a,b in zip(metric,metric[1:])]))
    return records,refinement


def continuations(args):
    records=[];s=state();models=[GroupTorqueDrive((.01,-.02,.03)),MomentumControl(every=3,angular=True,rescale=True)];baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.2,.3))),('langevin',dict(thermostat=Langevin(.2,.3,93))),('npt-z',dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.2,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.2,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.2,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    for shape,finite in (('point',{}),('sphere',dict(radii=(.2,)*6,angular_velocities=((.1,.2,.3),)*6)),('body',dict(semiaxes=((.2,.3,.4),)*6,quaternions=((1.,0.,0.,0.),)*6,angular_momenta=((.01,.02,.03),)*6))):
        for bath,options in baths:
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0005,steps=12,pressure=True,**finite,**options));continuation(args.out/(shape+'-'+bath+'.npz'),frames,mid=6);records.append(dict(case=shape+'-'+bath,frames=len(frames),exact_restart=True))
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[MomentumControl(every=3)],thermostat=Langevin(.2,.3,93),dt=.0005,steps=12,pressure=True,**finite));continuation(args.out/(shape+'-plain-langevin.npz'),frames,mid=3);records.append(dict(case=shape+'-plain-langevin',frames=len(frames),exact_restart=True))
    region=PlaneRegion();contact=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((region,None),));frames=list(periodic_md(((2.,2.,.5001),),((.01,.02,-.4),),Cell((8.,)*3,periodic=(False,)*3),masses=(1.,),radii=(.5,),angular_velocities=((.1,.2,.3),),potentials=[contact,MomentumControl(every=3)],dt=.0005,steps=12,pressure=True));continuation(args.out/'mdr-control.npz',frames,mid=3);records.append(dict(case='active-mdr-control',frames=len(frames),exact_restart=True))
    q=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,0.,0.),(.05,0.,0.)),Cell((8.,)*3),masses=(1.,)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[q,MomentumControl(every=3)],dt=.0005,steps=12,pressure=True));continuation(args.out/'charge-control.npz',frames,mid=3);records.append(dict(case='dynamic-charge-control',frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    models=[UniformField(force=(.01,-.02,.03)),MomentumControl(every=3,region=MovingRegion(PlaneRegion((4.,0.,0.),(-1.,0.,0.)),displacement=('.0002*s',0.,0.)))];path=args.out/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.0005,stages=[dict(name='remove',steps=12),dict(name='bath',steps=12,nvt=dict(temperature=.2,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('momentum-control protocol count')
    for a,b in zip(after,frames[3:]):
        for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if a.pressure_tensor!=b.pressure_tensor or a.potential_energy!=b.potential_energy:raise AssertionError('momentum-control protocol phase')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for (linear,angular,rescale),every,forcing,selected,unequal in product(settings(),(1,3),(False,True),('all','half','region'),(False,True)):records.append(compare(args,linear,angular,rescale,every,forcing,selected,unequal))
    for linear,angular,every,selected in product(flags(),(False,True),(1,3),('all','half','region')):records.append(compare(args,linear,angular,True,every,True,selected,bath='nvt'))
    for linear,angular in product(flags(),(False,True)):records.append(compare(args,linear,angular,True,3,True,'all',bath='npt-z'))
    for linear,angular,rescale,every,partition in product(((1,0,0),(1,1,1)),(False,True),(False,True),(1,3),('static-chunks','spatial-chunks')):records.append(compare(args,linear,angular,rescale,every,True,'all',partition=partition))
    for order in ('gate-first','momentum-first'):records.append(compare(args,(1,0,0),False,False,3,True,'all',order=order))
    consistency,refinement=thermostat_consistency(args);checks=independent();restarts=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,thermostat_consistency=consistency,thermostat_refinement=refinement,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),thermostat_consistency=len(consistency),independent=len(checks),exact_continuations=len(records)+len(consistency)+len(restarts))),flush=True)


if __name__=='__main__':main()

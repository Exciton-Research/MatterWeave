#!/usr/bin/env python3
"""Scheduled thermal impulses against source, analytic paths and exact continuations."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import fsum,sqrt
from pathlib import Path
import platform
import re

import numpy as np

from matterweave import (TemperatureRescale,MomentumControl,OneWayGate,BlockRegion,
    MovingRegion,PlaneRegion,UniformField,GroupTorqueDrive,State,Cell,velocity_verlet,
    NoseHoover,Langevin,AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT,
    MDRContact,ChargeDynamics,ChargeEquilibration)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.momentum_control import state
from benchmarks.native_physics import reference
from benchmarks.boolean_regions import source_regions
from benchmarks.mdr import continuation


def compare(args,mode='lab',target='fixed',fraction=1.,every=3,selected='all',forcing=True,unequal=True,window=0.,order=None):
    name=f'{mode}-{target}-{fraction}-{every}-{selected}-{forcing}-{unequal}-{window}'+('-'+order if order else '');root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=state(unequal);commands=['pair_style zero 2','pair_coeff * *'];models=[];steps=42;dt=.001
    if forcing:models.append(UniformField(force=(.01,-.02,.03)));commands.extend(['fix field all addforce .01 -.02 .03','fix_modify field energy yes'])
    region=MovingRegion(PlaneRegion((4.,0.,0.),(-1.,0.,0.)),displacement=('.0002*s',0.,0.)) if selected=='region' else None;ids=(0,2,4) if selected=='half' else None;group='all'
    if ids is not None:commands.append('group selected id 1 3 5');group='selected'
    if region is not None:commands.extend(source_regions(region));commands.append('group selected dynamic all region container every 1');group='selected'
    axes=(1,0,1) if mode=='xz' else (0,1,0) if mode=='y' else (1,1,1);remove_com=mode=='com';compute='temp/com' if remove_com else 'temp/partial '+' '.join(map(str,axes)) if mode in ('xz','y') else 'temp';commands.extend(['compute thermal '+group+' '+compute,'compute_modify thermal dynamic/dof yes']);options=dict(every=every,fraction=fraction,window=window,particles=ids,region=region,axes=axes,remove_com=remove_com)
    if target=='fixed':p=TemperatureRescale(.2,**options);source_target='.2 .2'
    elif target=='ramp':p=TemperatureRescale(.1,final_temperature=.4,ramp_steps=steps,**options);source_target='.1 .4'
    else:p=TemperatureRescale('.2+.03*sin(.1*s)',**options);commands.append('variable target equal .2+.03*sin(.1*step)');source_target='v_target 0'
    heat='fix heat '+group+f' temp/rescale {every} {source_target} {window:.17g} {fraction:.17g}';modify='fix_modify heat temp thermal'
    if order:
        other=MomentumControl(every=every) if order.startswith('momentum') else OneWayGate(BlockRegion((-100.,100.)*3),'x',every=every);other_command='fix other all momentum '+str(every)+' linear 1 1 1'
        if order.startswith('gate'):commands.extend(source_regions(other.region));other_command='fix other all oneway '+str(every)+' container x'
        if order.endswith('first'):models.extend((other,p));commands.extend((other_command,heat,modify))
        else:models.extend((p,other));commands.extend((heat,modify,other_command))
    else:models.append(p);commands.extend((heat,modify))
    thermo,atoms=reference(root,args.lmp,s,{},commands,dt,steps,independent_thermo=True,post_commands=['print "MW_REMOVED $(f_heat:%.17g)"']);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=dt,steps=steps,pressure=True));errors=np.zeros(6)
    for f,t,a in zip(frames,thermo,atoms):errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
    if not np.isfinite(errors).all() or max(errors)>1e-8:raise AssertionError((name,errors))
    # Replay force-only completed steps and apply the same written impulses,
    # recording thermal energy at each actual action rather than inferring
    # heat from post-impulse temperature alone.
    current=s;removed=0.;path_error=0.;continuous=[m for m in models if not getattr(m,'updates_velocities_at_end',False)]
    for f in frames[1:]:
        current=list(velocity_verlet(current,continuous,dt,1))[-1][0]
        for model in models:
            if model is p:r=p.response(current);current=r.state;removed+=r.energy_removed
            elif getattr(model,'updates_velocities_at_end',False):current=model.apply(current)
        path_error=max(path_error,float(np.max(abs(np.asarray(current.velocities)-f.velocities))),float(np.max(abs(np.asarray(current.positions)-f.positions))))
    match=re.search(r'^MW_REMOVED ([^\n]+)',(root/'screen.txt').read_text(),re.M);source_removed=float(match.group(1));heat_error=abs(source_removed-removed)
    if max(path_error,heat_error)>1e-10:raise AssertionError((name,'impulse energy',path_error,heat_error))
    continuation(args.out/(name+'.npz'),frames,mid=21);row=dict(case=name,frames=len(frames),max_errors=dict(zip(('position','velocity','force','potential_energy','kinetic_energy','pressure'),map(float,errors))),source_energy_removed=source_removed,native_energy_removed=removed,energy_removed_error=heat_error,scalar_array_path_error=path_error,exact_restart=True);print(json.dumps(row),flush=True);return row


def independent():
    records=[];dt=.01;steps=30
    for every,fraction,target,com in product((1,3,5),(.25,1.),(.02,.2),(False,True)):
        rows=((1.,2.,3.),(2.,3.,4.));boost=(.2,-.1,.3);thermal=((.1,.2,-.3),(-.1,-.2,.3));s=State((0,1),(1.,1.),rows,tuple(tuple(v+b for v,b in zip(v,boost)) for v in thermal));p=TemperatureRescale(target,every=every,fraction=fraction,remove_com=com);frames=list(velocity_verlet(s,[p],dt,steps));expected=np.array(s.positions);vel=np.array(s.velocities);error=heat_error=0.;cumulative=0.;initial_temperature=sum(v*v for row in (thermal if com else s.velocities) for v in row)/3.;temperature=initial_temperature
        for n,(current,result) in enumerate(frames):
            if n:
                expected+=dt*vel
                if n%every==0:
                    new_temperature=(1-fraction)*temperature+fraction*target;factor=sqrt(new_temperature/temperature);retained=np.array(boost) if com else 0.;vel=retained+(vel-retained)*factor;cumulative+=1.5*(temperature-new_temperature);temperature=new_temperature
            error=max(error,float(np.max(abs(expected-current.positions))),float(np.max(abs(vel-current.velocities))));heat_error=max(heat_error,abs(current.kinetic_energy-s.kinetic_energy+cumulative))
        if max(error,heat_error)>2e-13:raise AssertionError('analytic piecewise thermal rescaling and energy removal')
        records.append(dict(case='analytic-piecewise-thermal-pulse',every=every,fraction=fraction,target=target,remove_com=com,max_path_error=error,max_energy_error=heat_error))
    for speed,target in ((1e-100,2e200),(1e100,2e-200)):
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((speed,)*3,)*2);r=TemperatureRescale(target).response(s);error=abs(r.after.temperature/target-1)
        if error>1e-14:raise AssertionError('finite extreme-temperature factor')
        records.append(dict(case='extreme-temperature-ratio',speed=speed,target=target,relative_temperature_error=error))
    return records


def continuations(args):
    records=[];s=state();models=[GroupTorqueDrive((.01,-.02,.03)),TemperatureRescale('.2+.001*s',every=3,fraction=.5,remove_com=True)];baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.2,.3))),('langevin',dict(thermostat=Langevin(.2,.3,93))),('npt-z',dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.2,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.2,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.2,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    for shape,finite in (('point',{}),('sphere',dict(radii=(.2,)*6,angular_velocities=((.1,.2,.3),)*6)),('body',dict(semiaxes=((.2,.3,.4),)*6,quaternions=((1.,0.,0.,0.),)*6,angular_momenta=((.01,.02,.03),)*6))):
        for bath,options in baths:
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0005,steps=12,pressure=True,**finite,**options));continuation(args.out/(shape+'-'+bath+'.npz'),frames,mid=6);records.append(dict(case=shape+'-'+bath,frames=len(frames),exact_restart=True))
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[models[-1]],thermostat=Langevin(.2,.3,93),dt=.0005,steps=12,pressure=True,**finite));continuation(args.out/(shape+'-plain-langevin.npz'),frames,mid=3);records.append(dict(case=shape+'-plain-langevin',frames=len(frames),exact_restart=True))
    contact=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((PlaneRegion(),None),));frames=list(periodic_md(((2.,2.,.5001),(3.,2.,.5001)),((.01,.02,-.4),(-.01,-.02,-.3)),Cell((8.,)*3,periodic=(False,)*3),masses=(1.,2.),radii=(.5,)*2,angular_velocities=((.1,.2,.3),)*2,potentials=[contact,TemperatureRescale(.1,every=3)],dt=.0005,steps=12,pressure=True));continuation(args.out/'mdr-control.npz',frames,mid=3);records.append(dict(case='active-mdr-control',frames=len(frames),exact_restart=True))
    q=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,0.,0.),(.05,0.,0.)),Cell((8.,)*3),masses=(1.,)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[q,TemperatureRescale(.1,every=3)],dt=.0005,steps=12,pressure=True));continuation(args.out/'charge-control.npz',frames,mid=3);records.append(dict(case='dynamic-charge-control',frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    path=args.out/'deleted-input.json';model=TemperatureRescale(.1,final_temperature=.4,ramp_steps=24,every=3,remove_com=True);path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(model)],dt=.0005,stages=[dict(name='heat',steps=12),dict(name='continue',steps=12)]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('temperature-rescale protocol count')
    for a,b in zip(after,frames[3:]):
        for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if a.pressure_tensor!=b.pressure_tensor or a.potential_energy!=b.potential_energy:raise AssertionError('temperature-rescale protocol phase')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records



def range_audits(args):
    records=[]
    for speed,target in ((1e-100,2e200),(1e100,2e-200)):
        name='audit-temperature-ratio-'+str(target);root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,1.),((2.,2.,2.),(3.,3.,3.)),((speed,)*3,)*2,Cell((8.,)*3));commands=['pair_style zero 2','pair_coeff * *',f'fix heat all temp/rescale 1 {target:.17g} {target:.17g} 0 1'];thermo,atoms=reference(root,args.lmp,s,{},commands,1e-103,1,independent_thermo=True);p=TemperatureRescale(target);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=1e-103,steps=3,pressure=True));native=frames[1].kinetic_energy*2./3.;source=thermo[-1,2]*2./3.
        if np.isfinite(source) and source!=0.:raise AssertionError('expected scheduled source ratio overflow/underflow')
        if abs(native/target-1)>1e-14:raise AssertionError('native scheduled finite temperature ratio')
        continuation(args.out/(name+'.npz'),frames,mid=1);records.append(dict(case=name,source_temperature=str(source),native_temperature=native,target=target,frames=len(frames),exact_restart=True,reason='source forms target/current before its square root'))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for mode,target,fraction,every,selected,forcing,unequal in product(('lab','com','xz','y'),('fixed','ramp','formula'),(.25,1.),(1,3),('all','half','region'),(False,True),(False,True)):records.append(compare(args,mode,target,fraction,every,selected,forcing,unequal,window=.02 if forcing else 0.))
    for mode,every in product(('lab','com','xz','y'),(1,3)):records.append(compare(args,mode,every=every,window=100.))
    for order in ('momentum-first','momentum-last','gate-first','gate-last'):records.append(compare(args,order=order))
    checks=independent();restarts=continuations(args);audits=range_audits(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),independent=len(checks),source_audits=len(audits),exact_continuations=len(records)+len(restarts)+len(audits))),flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Berendsen source trajectories, analytic recurrences and dimensional range audits."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import fsum,sqrt
from pathlib import Path
import platform
import re

import numpy as np

from matterweave import (BerendsenTemperature,State,Cell,UniformField,GroupTorqueDrive,
    PlaneRegion,MovingRegion,velocity_verlet,NoseHoover,Langevin,AxisNPT,IsotropicNPT,
    AnisotropicNPT,TriclinicNPT,StressNPT,MDRContact,ChargeDynamics,ChargeEquilibration)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import reference
from benchmarks.boolean_regions import source_regions
from benchmarks.momentum_control import state
from benchmarks.mdr import continuation


def compare(args,mode,target,tau,dt,selected,forcing,unequal):
    name=f'{mode}-{target}-tau{tau}-dt{dt}-{selected}-{forcing}-{unequal}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=state(unequal);commands=['pair_style zero 2','pair_coeff * *'];models=[];steps=42
    if forcing:models.append(UniformField(force=(.01,-.02,.03)));commands.extend(['fix field all addforce .01 -.02 .03','fix_modify field energy yes'])
    region=MovingRegion(PlaneRegion((4.,0.,0.),(-1.,0.,0.)),displacement=('.0002*s',0.,0.)) if selected=='region' else None;ids=(0,2,4) if selected=='half' else None;group='all'
    if ids is not None:commands.append('group selected id 1 3 5');group='selected'
    if region is not None:commands.extend(source_regions(region));commands.append('group selected dynamic all region container every 1');group='selected'
    axes=(1,0,1) if mode=='xz' else (0,1,0) if mode=='y' else (1,1,1);remove_com=mode=='com';compute='temp/com' if remove_com else 'temp/partial '+' '.join(map(str,axes)) if mode in ('xz','y') else 'temp';commands.extend(['compute thermal '+group+' '+compute,'compute_modify thermal dynamic/dof yes']);options=dict(particles=ids,region=region,axes=axes,remove_com=remove_com)
    if target=='fixed':p=BerendsenTemperature(.2,tau,**options);source_target='.2 .2'
    elif target=='ramp':p=BerendsenTemperature(.1,tau,final_temperature=.4,ramp_steps=steps,**options);source_target='.1 .4'
    else:p=BerendsenTemperature('.2+.03*sin(.1*s)',tau,**options);commands.append('variable target equal .2+.03*sin(.1*step)');source_target='v_target 0'
    models.append(p);commands.extend(['fix heat '+group+f' temp/berendsen {source_target} {tau:.17g}','fix_modify heat temp thermal']);thermo,atoms=reference(root,args.lmp,s,{},commands,dt,steps,independent_thermo=True,post_commands=['print "MW_REMOVED $(f_heat:%.17g)"']);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=dt,steps=steps,pressure=True));errors=np.zeros(6)
    for f,t,a in zip(frames,thermo,atoms):errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
    if not np.isfinite(errors).all() or max(errors)>1e-8:raise AssertionError((name,errors))
    current=s;removed=0.;path_error=0.;continuous=models[:-1]
    for f in frames[1:]:
        current=list(velocity_verlet(current,continuous,dt,1))[-1][0];r=p.response(current,dt);current=r.state;removed+=r.energy_removed;path_error=max(path_error,float(np.max(abs(np.asarray(current.velocities)-f.velocities))),float(np.max(abs(np.asarray(current.positions)-f.positions))))
    source_removed=float(re.search(r'^MW_REMOVED ([^\n]+)',(root/'screen.txt').read_text(),re.M).group(1));heat_error=abs(source_removed-removed)
    if max(path_error,heat_error)>1e-10:raise AssertionError((name,'action energy/phase',path_error,heat_error))
    continuation(args.out/(name+'.npz'),frames,mid=21);row=dict(case=name,frames=len(frames),max_errors=dict(zip(('position','velocity','force','potential_energy','kinetic_energy','pressure'),map(float,errors))),source_energy_removed=source_removed,native_energy_removed=removed,energy_removed_error=heat_error,scalar_array_path_error=path_error,exact_restart=True);print(json.dumps(row),flush=True);return row


def independent():
    records=[];dt=.001;steps=60
    for ratio,target,com,unequal in product((.01,.1,1.,1.5),(.2,1.),(False,True),(False,True)):
        s=state(unequal);tau=dt/ratio;mass=fsum(s.masses);center=tuple(fsum(m*v[k] for m,v in zip(s.masses,s.velocities))/mass for k in range(3)) if com else (0.,)*3;thermal=tuple(tuple(v-c for v,c in zip(row,center)) for row in s.velocities);initial=fsum(m*v*v for m,row in zip(s.masses,thermal) for v in row)/(3*len(s.ids)-3);p=BerendsenTemperature(target,tau,remove_com=com);frames=list(velocity_verlet(s,[p],dt,steps));position=np.array(s.positions);velocity=np.array(s.velocities);path_error=temperature_error=energy_error=0.
        with localcontext() as context:
            context.prec=100;weight=Decimal(dt)/Decimal(tau);first=Decimal(initial);goal=Decimal(target)
            for n,(current,result) in enumerate(frames):
                if n:position+=dt*velocity
                expected=float(goal+(first-goal)*((1-weight)**n if n else Decimal(1)));factor=sqrt(expected/initial);velocity=np.array(center)+factor*np.array(thermal);actual_temperature=fsum(m*(v[k]-center[k])**2 for m,v in zip(s.masses,current.velocities) for k in range(3))/(3*len(s.ids)-3);temperature_error=max(temperature_error,abs(actual_temperature-expected));path_error=max(path_error,float(np.max(abs(position-current.positions))),float(np.max(abs(velocity-current.velocities))));energy_error=max(energy_error,abs(current.kinetic_energy-s.kinetic_energy-.5*(3*len(s.ids)-3)*(expected-initial)))
        if max(path_error,temperature_error,energy_error)>1e-12:raise AssertionError('100-digit free Berendsen recurrence and energy')
        records.append(dict(case='100-digit-free-weak-coupling',ratio=ratio,target=target,remove_com=com,unequal=unequal,max_path_error=path_error,max_temperature_error=temperature_error,max_energy_error=energy_error))
    return records


def continuations(args):
    records=[];s=state();models=[GroupTorqueDrive((.01,-.02,.03)),BerendsenTemperature('.2+.001*s',.03,remove_com=True)];baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.2,.3))),('langevin',dict(thermostat=Langevin(.2,.3,93))),('npt-z',dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.2,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.2,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.2,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    for shape,finite in (('point',{}),('sphere',dict(radii=(.2,)*6,angular_velocities=((.1,.2,.3),)*6)),('body',dict(semiaxes=((.2,.3,.4),)*6,quaternions=((1.,0.,0.,0.),)*6,angular_momenta=((.01,.02,.03),)*6))):
        for bath,options in baths:
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0005,steps=12,pressure=True,**finite,**options));continuation(args.out/(shape+'-'+bath+'.npz'),frames,mid=6);records.append(dict(case=shape+'-'+bath,frames=len(frames),exact_restart=True))
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[models[-1]],thermostat=Langevin(.2,.3,93),dt=.0005,steps=12,pressure=True,**finite));continuation(args.out/(shape+'-plain-langevin.npz'),frames,mid=3);records.append(dict(case=shape+'-plain-langevin',frames=len(frames),exact_restart=True))
    contact=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((PlaneRegion(),None),));frames=list(periodic_md(((2.,2.,.5001),(3.,2.,.5001)),((.01,.02,-.4),(-.01,-.02,-.3)),Cell((8.,)*3,periodic=(False,)*3),masses=(1.,2.),radii=(.5,)*2,angular_velocities=((.1,.2,.3),)*2,potentials=[contact,BerendsenTemperature(.1,.03)],dt=.0005,steps=12,pressure=True));continuation(args.out/'mdr-control.npz',frames,mid=3);records.append(dict(case='active-mdr-control',frames=len(frames),exact_restart=True))
    q=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,0.,0.),(.05,0.,0.)),Cell((8.,)*3),masses=(1.,)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[q,BerendsenTemperature(.1,.03)],dt=.0005,steps=12,pressure=True));continuation(args.out/'charge-control.npz',frames,mid=3);records.append(dict(case='dynamic-charge-control',frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    path=args.out/'deleted-input.json';model=BerendsenTemperature(.1,.03,final_temperature=.4,ramp_steps=24,remove_com=True);path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(model)],dt=.0005,stages=[dict(name='heat',steps=12),dict(name='continue',steps=12)]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('Berendsen protocol count')
    for a,b in zip(after,frames[3:]):
        for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if a.pressure_tensor!=b.pressure_tensor or a.potential_energy!=b.potential_energy:raise AssertionError('Berendsen protocol phase')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records



def range_audits(args):
    records=[]
    for dt,tau in ((1e-100,1e100),(1e-200,1e200)):
        name=f'audit-dimensional-dt{dt}-tau{tau}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=State((0,1),(1.,1.),((2.,2.,2.),(3.,3.,3.)),((1e-100,)*3,)*2,Cell((8.,)*3));commands=['pair_style zero 2','pair_coeff * *',f'fix heat all temp/berendsen 1e200 1e200 {tau:.17g}'];thermo,atoms=reference(root,args.lmp,s,{},commands,dt,1,independent_thermo=True);source=thermo[-1,2]*2./3.;p=BerendsenTemperature(1e200,tau);response=p.response(s,dt);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=dt,steps=3,pressure=True));native=frames[1].kinetic_energy*2./3.
        if np.isfinite(source):raise AssertionError('expected source temperature-ratio infinity/NaN')
        if abs(native/response.effective_temperature-1)>1e-14:raise AssertionError('finite dimensional Berendsen target')
        continuation(args.out/(name+'.npz'),frames,mid=1);records.append(dict(case=name,source_temperature=str(source),native_temperature=native,native_effective_temperature=response.effective_temperature,frames=len(frames),exact_restart=True,reason='source separately evaluates dt/tau and target/current before their finite product'))
    return records



def timestep_protocol(args):
    from benchmarks.chunk_springs import run_source,dump_rows
    from benchmarks.native_physics import write_data
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'cross-stage-timestep';root.mkdir(parents=True,exist_ok=True);s=state();region=MovingRegion(PlaneRegion((4.,0.,0.),(-1.,0.,0.)),displacement=('.0002*s',0.,0.));write_data(root/'system.data',s,{});commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style zero 2','pair_coeff * *','neighbor .3 bin',*source_regions(region),'group selected dynamic all region container every 1','fix integrate all nve','compute thermal selected temp/com','compute_modify thermal dynamic/dof yes','variable target equal .1+.002*step','fix heat selected temp/berendsen v_target 0 .03','fix_modify heat temp thermal','thermo_style custom step pe ke etotal','thermo_modify norm no format float %.17g','thermo 1','timestep .001','run 5','timestep .002','run 7','write_dump all custom final.dump id xu yu zu vx vy vz modify sort id format float %.17g'];rows=run_source(args,root,commands,width=4);path=root/'deleted-input.json';model=BerendsenTemperature('.1+.002*s',.03,remove_com=True,region=region);path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(model)],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));final=dump_rows(root/'final.dump',len(s.ids))[-1]
    if len(rows)!=len(frames):raise AssertionError('source/native Berendsen protocol frame count')
    errors=np.array([np.max(abs(final[:,1:4]-frames[-1].positions)),np.max(abs(final[:,4:7]-frames[-1].velocities)),max(abs(row[2]-frame.kinetic_energy) for row,frame in zip(rows,frames))])
    if max(errors)>1e-12:raise AssertionError(('Berendsen current-timestep/target/region protocol',errors))
    for index in (3,6,7):
        saved=root/('phase'+str(index)+'.npz');save_checkpoint(saved,frames[index]);after=list(restart(saved,steps=None,pressure=True))
        if len(after)!=len(frames[index:]):raise AssertionError('Berendsen protocol restart count')
        for a,b in zip(after,frames[index:]):
            np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities)
            if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('Berendsen protocol pressure phase')
    return dict(case='cross-stage-current-timestep-target-region',frames=len(frames),max_errors=dict(position=float(errors[0]),velocity=float(errors[1]),kinetic_energy=float(errors[2])),exact_restart=True,restart_phases=3)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for mode,target,tau,dt,selected,forcing,unequal in product(('lab','com','xz','y'),('fixed','ramp','formula'),(.01,.1),(.001,.003),('all','half','region'),(False,True),(False,True)):records.append(compare(args,mode,target,tau,dt,selected,forcing,unequal))
    for mode,selected,ratio in product(('lab','com'),('all','half'),(1.,1.5)):records.append(compare(args,mode,'fixed',.001/ratio,.001,selected,True,True))
    records.append(timestep_protocol(args));checks=independent();restarts=continuations(args);audits=range_audits(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),independent=len(checks),source_audits=len(audits),exact_continuations=len(records)+len(restarts)+len(audits))),flush=True)


if __name__=='__main__':main()

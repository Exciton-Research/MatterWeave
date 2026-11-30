#!/usr/bin/env python3
"""Scheduled scalar/particle HEX trajectories, source scales and analytic heat paths."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
import platform
import re

import numpy as np

from matterweave import (HeatDrive,MomentumControl,TemperatureRescale,UniformField,
    GroupTorqueDrive,State,Cell,velocity_verlet,PlaneRegion,MovingRegion,BlockRegion,
    NoseHoover,Langevin,AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT,
    MDRContact,ChargeDynamics,ChargeEquilibration)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.momentum_control import state
from benchmarks.native_physics import reference,write_data
from benchmarks.boolean_regions import source_regions
from benchmarks.mdr import continuation


FIELDS=((False,.1),(False,-.05),(False,'.1+.02*sin(.1*s)'),(True,.1),
        (True,'.02+.005*x+.003*vx+.001*mass+.002*q+.001*type+.002*id+.0001*s'),
        (True,'-.01-.001*x'))


def compare(args,field=0,every=3,selected='all',unequal=True,forcing=True,boost=False,dt=.001,dimension=3,order=None):
    name=f'field{field}-{every}-{selected}-{unequal}-{forcing}-{boost}-{dt}-dim{dimension}'+('-'+order if order else '');root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=state(unequal);s=replace(s,charges=tuple(.1*(-1)**i for i in range(6)))
    if boost:s=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,(.4,-.3,.2))) for row in s.velocities))
    if dimension==2:s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),velocities=tuple((x,y,0.) for x,y,z in s.velocities))
    models=[];commands=['pair_style zero 2','pair_coeff * *'];steps=42
    if forcing:models.append(UniformField(force=(.01,-.02,.03 if dimension==3 else 0.)));commands.extend(['fix field all addforce .01 -.02 '+('.03' if dimension==3 else '0'),'fix_modify field energy yes'])
    region=MovingRegion(PlaneRegion((4.,0.,0.),(-1.,0.,0.)),displacement=('.0002*s',0.,0.)) if selected=='region' else None;ids=(0,2,4) if selected=='half' else None;group='all'
    if ids is not None:commands.append('group selected id 1 3 5');group='selected'
    if region is not None:commands.extend(source_regions(region))
    particle,rate=FIELDS[field];p=HeatDrive(rate,every=every,particle=particle,particles=ids,region=region,dimension=dimension);source_rate=str(rate)
    if isinstance(rate,str) or particle:
        source_rate=re.sub(r'\bs\b','step',source_rate);source_rate=re.sub(r'\bid\b','(id-1)',source_rate);commands.append('variable input_rate '+('atom' if particle else 'equal')+' "'+source_rate+'"');source_rate='v_input_rate'
    heat=f'fix heat {group} heat {every} {source_rate}'+(' region container' if region is not None else '')
    if order:
        other=MomentumControl(every=every) if order.startswith('momentum') else TemperatureRescale(.2,every=every);other_command='fix other all momentum '+str(every)+' linear 1 1 1' if order.startswith('momentum') else 'fix other all temp/rescale '+str(every)+' .2 .2 0 1'
        if order.endswith('first'):models.extend((other,p));commands.extend((other_command,heat))
        else:models.extend((p,other));commands.extend((heat,other_command))
    else:models.append(p);commands.append(heat)
    data_file=None
    if dimension==2:
        data_file=root/'source.data';write_data(data_file,s,{});data_file.write_text(data_file.read_text().replace('0 10 zlo zhi','-5 5 zlo zhi'))
    thermo,atoms=reference(root,args.lmp,s,{},commands,dt,steps,independent_thermo=True,data_file=data_file,pre_commands=['dimension 2'] if dimension==2 else (),post_commands=['print "MW_SCALE $(f_heat:%.17g)"']);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=models,dt=dt,steps=steps,pressure=True));errors=np.zeros(6)
    for f,t,a in zip(frames,thermo,atoms):errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]))])
    # Source pressure normalization uses a two-dimensional area for dimension
    # two, while native pressure retains its three-dimensional volume.
    if dimension==2:
        errors[-1]=0.
        for f,t in zip(frames,thermo):errors[-1]=max(errors[-1],np.max(abs(np.asarray(f.pressure_tensor)*s.cell.lengths[2]-t[5:11])))
    if not np.isfinite(errors).all() or max(errors)>1e-8:raise AssertionError((name,errors))
    current=s;path_error=0.;exchange=None;continuous=[m for m in models if not getattr(m,'updates_velocities_at_end',False)]
    for f in frames[1:]:
        current=list(velocity_verlet(current,continuous,dt,1))[-1][0]
        for model in models:
            if model is p:r=p.response(current,dt);current=r.state;exchange=r.exchange if r.scheduled else exchange
            elif getattr(model,'updates_velocities_at_end',False):current=model.apply(current)
        path_error=max(path_error,float(np.max(abs(np.asarray(current.velocities)-f.velocities))),float(np.max(abs(np.asarray(current.positions)-f.positions))))
    source_scale=float(re.search(r'^MW_SCALE ([^\n]+)',(root/'screen.txt').read_text(),re.M).group(1));native_scale=exchange.mean_factor if particle else exchange.factor;scale_error=abs(source_scale-native_scale)
    if max(scale_error,path_error)>1e-10:raise AssertionError((name,'heat scale or scalar/array phase',scale_error,path_error))
    continuation(args.out/(name+'.npz'),frames,mid=21);row=dict(case=name,frames=len(frames),max_errors=dict(zip(('position','velocity','force','potential_energy','kinetic_energy','pressure'),map(float,errors))),source_scale=source_scale,native_scale=native_scale,scale_error=scale_error,scalar_array_path_error=path_error,exact_restart=True);print(json.dumps(row),flush=True);return row


def independent():
    records=[];dt=.01;steps=30;boost=np.array((.2,-.1,.3));thermal=np.array(((.1,.2,-.3),(-.1,-.2,.3)));base=np.array(((1.,2.,3.),(2.,3.,4.)));k0=float(np.sum(thermal**2)/2.)
    for every,rate,particle in product((1,3,5),(-.02,.02,.1),(False,True)):
        s=State((0,1),(1.,1.),base,thermal+boost);p=HeatDrive(rate,every=every,particle=particle);frames=list(velocity_verlet(s,[p],dt,steps));positions=base.copy();velocities=thermal+boost;error=energy_error=0.
        for index,(current,result) in enumerate(frames):
            if index:
                positions+=dt*velocities
                if index%every==0:velocities=boost+sqrt((k0+rate*(index//every)*every*dt)/k0)*thermal
            error=max(error,float(np.max(abs(positions-current.positions))),float(np.max(abs(velocities-current.velocities))));energy_error=max(energy_error,abs(current.kinetic_energy-s.kinetic_energy-rate*(index//every)*every*dt))
        if max(error,energy_error)>1e-13:raise AssertionError('analytic scheduled heat path and energy')
        records.append(dict(case='analytic-uniform-thermal-heat',every=every,rate=rate,particle=particle,max_path_error=error,max_energy_error=energy_error))
    return records


def continuations(args):
    records=[];s=state();models=[GroupTorqueDrive((.01,-.02,.03)),HeatDrive('.01+.001*mass+.0001*s',particle=True,every=3)];baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.2,.3))),('langevin',dict(thermostat=Langevin(.2,.3,93))),('npt-z',dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.2,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.2,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.2,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    for shape,finite in (('point',{}),('sphere',dict(radii=(.2,)*6,angular_velocities=((.1,.2,.3),)*6)),('body',dict(semiaxes=((.2,.3,.4),)*6,quaternions=((1.,0.,0.,0.),)*6,angular_momenta=((.01,.02,.03),)*6))):
        for bath,options in baths:
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=models,dt=.0005,steps=12,pressure=True,**finite,**options));continuation(args.out/(shape+'-'+bath+'.npz'),frames,mid=6);records.append(dict(case=shape+'-'+bath,frames=len(frames),exact_restart=True))
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[models[-1]],thermostat=Langevin(.2,.3,93),dt=.0005,steps=12,pressure=True,**finite));continuation(args.out/(shape+'-plain-langevin.npz'),frames,mid=3);records.append(dict(case=shape+'-plain-langevin',frames=len(frames),exact_restart=True))
    contact=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((PlaneRegion(),None),));frames=list(periodic_md(((2.,2.,.5001),(3.,2.,.5001)),((.01,.02,-.4),(-.01,-.02,-.3)),Cell((8.,)*3,periodic=(False,)*3),masses=(1.,2.),radii=(.5,)*2,angular_velocities=((.1,.2,.3),)*2,potentials=[contact,HeatDrive(.1,every=3)],dt=.0005,steps=12,pressure=True));continuation(args.out/'mdr-control.npz',frames,mid=3);records.append(dict(case='active-mdr-control',frames=len(frames),exact_restart=True))
    q=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,0.,0.),(.05,0.,0.)),Cell((8.,)*3),masses=(1.,)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[q,HeatDrive('.01+.01*q',particle=True,every=3)],dt=.0005,steps=12,pressure=True));continuation(args.out/'charge-control.npz',frames,mid=3);records.append(dict(case='dynamic-charge-control',frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    path=args.out/'deleted-input.json';model=HeatDrive(.1,every=3,region=MovingRegion(PlaneRegion((4.,0.,0.),(-1.,0.,0.)),displacement=('.0002*s',0.,0.)));path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(model)],dt=.0005,stages=[dict(name='fine',steps=12),dict(name='coarse',steps=12,dt=.001)]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('heat-drive protocol count')
    for a,b in zip(after,frames[3:]):
        for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if a.pressure_tensor!=b.pressure_tensor or a.potential_energy!=b.potential_energy:raise AssertionError('heat-drive protocol phase')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records



def timestep_protocol(args):
    from benchmarks.chunk_springs import run_source,dump_rows
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'cross-stage-timestep';root.mkdir(parents=True,exist_ok=True);s=state();write_data(root/'system.data',s,{});commands=['units lj','atom_style full','boundary p p p','atom_modify sort 0 0','read_data system.data','pair_style zero 2','pair_coeff * *','neighbor .3 bin','fix integrate all nve','fix heat all heat 3 .1','compute full all temp','compute_modify full extra/dof 0','thermo_style custom step pe ke etotal','thermo_modify norm no format float %.17g','thermo 1','dump frames all custom 1 owners.dump id xu yu zu vx vy vz','dump_modify frames sort id format float %.17g','timestep .001','run 5','timestep .002','run 7','write_dump all custom final.dump id xu yu zu vx vy vz modify sort id format float %.17g'];rows=run_source(args,root,commands,width=4);path=root/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(HeatDrive(.1,every=3))],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));final=dump_rows(root/'final.dump',len(s.ids))[-1]
    if len(rows)!=len(frames):raise AssertionError('source/native stage-boundary frame count')
    errors=np.array([np.max(abs(final[:,1:4]-frames[-1].positions)),np.max(abs(final[:,4:7]-frames[-1].velocities)),max(abs(row[2]-frame.kinetic_energy) for row,frame in zip(rows,frames))]);heat=.1*(3*.001+9*.002)
    if max(errors)>1e-12 or abs(frames[-1].kinetic_energy-s.kinetic_energy-heat)>1e-14:raise AssertionError(('cross-stage current timestep heat',errors))
    for index in (3,6,7):
        saved=root/('phase'+str(index)+'.npz');save_checkpoint(saved,frames[index]);after=list(restart(saved,steps=None,pressure=True))
        if len(after)!=len(frames[index:]):raise AssertionError('cross-stage heat restart count')
        for a,b in zip(after,frames[index:]):
            np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities)
            if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('cross-stage heat pressure phase')
    return dict(case='cross-stage-current-timestep',frames=len(frames),max_errors=dict(position=float(errors[0]),velocity=float(errors[1]),kinetic_energy=float(errors[2])),requested_total_heat=heat,exact_restart=True,restart_phases=3)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for field,every,selected,unequal,forcing,boost,dt in product(range(len(FIELDS)),(1,3),('all','half','region'),(False,True),(False,True),(False,True),(.001,.003)):records.append(compare(args,field,every,selected,unequal,forcing,boost,dt))
    for field,every,unequal in product((0,4),(1,3),(False,True)):records.append(compare(args,field=field,every=every,unequal=unequal,dimension=2))
    for order in ('momentum-first','momentum-last','temperature-first','temperature-last'):records.append(compare(args,order=order))
    records.append(timestep_protocol(args));checks=independent();restarts=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),independent=len(checks),exact_continuations=len(records)+len(restarts))),flush=True)


if __name__=='__main__':main()

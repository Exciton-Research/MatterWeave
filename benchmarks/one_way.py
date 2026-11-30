#!/usr/bin/env python3
"""One-way region gates: completed-step source timing, analytic paths and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import (OneWayGate,BlockRegion,PlaneRegion,SphereRegion,CylinderRegion,
    PrismRegion,MovingRegion,BreathingRegion,UnionRegion,IntersectionRegion,OpenRegion,
    State,Cell,UniformField,GroupTorqueDrive,NoseHoover,Langevin,AxisNPT,IsotropicNPT,
    AnisotropicNPT,TriclinicNPT,StressNPT,MDRContact,ChargeDynamics,ChargeEquilibration,
    velocity_verlet)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import reference
from benchmarks.boolean_regions import source_regions
from benchmarks.mdr import continuation


def geometries():
    a=SphereRegion((3.5,4.,4.),.7);b=SphereRegion((4.5,4.,4.),.7);box=BlockRegion((3.4,4.6)*3)
    yield 'block',box
    yield 'plane',PlaneRegion((4.,0.,0.),(1.,0.,0.))
    yield 'sphere',SphereRegion((4.,)*3,1.)
    yield 'cylinder',CylinderRegion(center=(4.,)*3,radius=.8,lower=3.3,upper=4.7)
    yield 'prism',PrismRegion((3.4,4.6)*3,(.2,.1,.15))
    yield 'union',UnionRegion((a,b))
    yield 'difference',IntersectionRegion((SphereRegion((4.,)*3,1.),SphereRegion((4.,)*3,.2,'out')))
    yield 'nested',UnionRegion((IntersectionRegion((box,PlaneRegion((3.6,0.,0.),(1.,0.,0.)))),SphereRegion((5.,4.,4.),.6)))
    yield 'breathing-sphere',BreathingRegion(SphereRegion((4.,)*3,1.),'1+.0002*s')
    yield 'breathing-cylinder',BreathingRegion(CylinderRegion(center=(4.,)*3,radius=.8,lower=3.3,upper=4.7),'.8-.0001*s')


def moved(region,mode):
    if mode=='fixed':return region
    if type(region) in (UnionRegion,IntersectionRegion):return replace(region,regions=tuple(moved(child,mode) for child in region.regions))
    return MovingRegion(region,displacement=('.0005*s','-.0002*s',0.),origin=(4.,)*3,axis=(1.,2.,3.),angle='.01*s' if mode=='rotate' else 0.)


def state(tilted=False):
    return State(range(4),(.8,1.2,1.6,2.),((3.7,3.8,3.9),(4.2,4.1,4.3),(4.8,4.4,3.8),(5.3,4.,4.)),((-.3,.2,-.1),(.1,-.2,.3),(-.2,-.1,.2),(.2,.3,-.2)),Cell((12.,)*3,(.1,-.05,.07) if tilted else (0.,)*3),types=(1,2,3,4))


def compare(args,name,region,direction,every,forcing,*,mode='fixed',bath='nve',selected=False,drive=False,dt=.002,steps=30,strict=True):
    label=f'{name}-{direction}-{every}-{forcing}-{mode}-{bath}-{selected}'+('-collective-drive' if drive else '')+('-dt'+str(dt) if not strict else '');root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=state(bath=='npt-tri');region=moved(region,mode);ids=(0,2) if selected else None;gate=OneWayGate(region,direction,every,particles=ids);models=[];commands=['pair_style zero 2','pair_coeff * *']
    if forcing:
        models.append(UniformField(force=(.03,-.02,.01)));commands.extend(['fix field all addforce .03 -.02 .01','fix_modify field energy yes'])
    if drive:models.append(GroupTorqueDrive((.01,-.02,.03)));commands.append('fix spin all addtorque/group .01 -.02 .03')
    models.append(gate);commands.extend(source_regions(region,dual=False));group='all'
    if selected:commands.append('group selected id 1 3');group='selected'
    commands.append('fix gate '+group+' oneway '+str(every)+' container '+direction);options={};fixes=[]
    if bath=='nvt':options=dict(nvt=NoseHoover(.2,.3,tchain=1));fixes=['unfix integrate','fix integrate all nvt temp .2 .2 .3 tchain 1','fix_modify integrate temp full']
    if bath=='npt-z':options=dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',),mtk=False,tchain=1,pchain=1));fixes=['unfix integrate','fix integrate all npt temp .2 .2 .3 z .001 .001 1 mtk no tchain 1 pchain 1 fixedpoint 0 0 0','fix_modify integrate temp full press tensor']
    if bath=='npt-tri':options=dict(npt=TriclinicNPT(.2,.001,.3,1.,mtk=False,tchain=1,pchain=1));fixes=['unfix integrate','fix integrate all npt temp .2 .2 .3 tri .001 .001 1 mtk no tchain 1 pchain 1 fixedpoint 0 0 0','fix_modify integrate temp full press tensor']
    thermo,atoms,cells=reference(root,args.lmp,s,{},commands,dt,steps,fixes=fixes,record_cells=True,independent_thermo=True);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=models,dt=dt,steps=steps,pressure=True,**options));errors=np.zeros(6)
    for f,t,a,cell in zip(frames,thermo,atoms,cells):
        current=f.settings.cell or Cell(f.settings.box);errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    if not np.isfinite(errors).all() or (strict and max(errors)>1e-8):raise AssertionError((label,errors))
    continuation(args.out/(label+'.npz'),frames,mid=steps//2);row=dict(case=label,frames=len(frames),max_errors=dict(zip(('position','velocity','force','energy','pressure','cell'),map(float,errors))),exact_restart=True)
    if not strict:row.update(source_comparison='documented symmetric triclinic splitting consistency',dt=dt)
    print(json.dumps(row),flush=True);return row


def independent():
    records=[]
    for direction,every,acceleration in product(('x','-x','y','-y','z','-z'),(1,3),(0.,.4)):
        axis='xyz'.index(direction[-1]);sign=-1. if direction.startswith('-') else 1.;position=[.5]*3;velocity=[0.]*3;velocity[axis]=-.3*sign;force=[0.]*3;force[axis]=acceleration*sign;s=State((0,),(1.,),(position,),(velocity,));models=[UniformField(acceleration=force),OneWayGate(BlockRegion((-100.,100.)*3),direction,every)];frames=list(velocity_verlet(s,models,.1,10));x=list(position);v=list(velocity);error=0.
        for step,(snapshot,result) in enumerate(frames):
            if step:
                x=[a+.1*b+.5*.1**2*c for a,b,c in zip(x,v,force)];v=[a+.1*b for a,b in zip(v,force)]
                if step%every==0 and sign*v[axis]<0.:v[axis]=-v[axis]
            error=max(error,max(abs(a-b) for a,b in zip(snapshot.positions[0],x)),max(abs(a-b) for a,b in zip(snapshot.velocities[0],v)))
        if error>1e-14:raise AssertionError('independent accelerated completed-step gate path')
        records.append(dict(direction=direction,every=every,acceleration=acceleration,max_path_error=error))
    return records


def open_volume_audit(args):
    root=args.out/'audit-open-region-volume';root.mkdir(parents=True,exist_ok=True);s=replace(state(),velocities=((-0.3,.2,-.1),)*4);region=OpenRegion(BlockRegion((3.4,4.6)*3),(2,));gate=OneWayGate(region);commands=['pair_style zero 2','pair_coeff * *',*source_regions(region),'fix gate all oneway 1 container x'];thermo,atoms=reference(root,args.lmp,s,{},commands,.001,1);native=list(velocity_verlet(s,[gate],.001,1))[-1][0];source=atoms[-1][:,4:7];difference=float(np.max(abs(np.asarray(native.velocities)-source)))
    if difference<.5 or source[3,0]<=0 or native.velocities[3][0]>=0:raise AssertionError('source open match versus native primitive volume audit')
    row=dict(case=root.name,source_velocities=source.tolist(),native_velocities=native.velocities,max_velocity_difference=difference,convention='Source open-region match accepts all positions; native uses the underlying primitive volume.');(root/'comparison.json').write_text(json.dumps(row,indent=2)+'\n');return [row]


def continuations(args):
    records=[];s=state();gate=OneWayGate(BlockRegion((-100.,100.)*3),'x',every=3);models=[GroupTorqueDrive((.01,-.02,.03)),gate]
    baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.2,.3))),('langevin',dict(thermostat=Langevin(.2,.3,93))),('npt-z',dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.2,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.2,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.2,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    for shape,finite in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in baths:
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0005,steps=12,pressure=True,**finite,**options));continuation(args.out/(shape+'-'+bath+'.npz'),frames,mid=6);records.append(dict(case=shape+'-'+bath,frames=len(frames),exact_restart=True))
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[gate],dt=.0005,steps=12,pressure=True,thermostat=Langevin(.2,.3,93),**finite));continuation(args.out/(shape+'-plain-gate-langevin.npz'),frames,mid=3);records.append(dict(case=shape+'-plain-gate-langevin',frames=len(frames),exact_restart=True))
    region=PlaneRegion();contact=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((region,None),));frames=list(periodic_md(((2.,2.,.5001),),((.01,.02,-.4),),Cell((8.,)*3,periodic=(False,)*3),masses=(1.,),radii=(.5,),angular_velocities=((.1,.2,.3),),potentials=[contact,OneWayGate(region,'z',every=3)],dt=.0005,steps=12,pressure=True));continuation(args.out/'mdr-gate.npz',frames,mid=3);records.append(dict(case='active-mdr-gate',frames=len(frames),exact_restart=True))
    q=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,0.,0.),(-.1,0.,0.)),Cell((8.,)*3),masses=(1.,)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[q,gate],dt=.0005,steps=12,pressure=True));continuation(args.out/'charge-gate.npz',frames,mid=3);records.append(dict(case='dynamic-charge-gate',frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    path=args.out/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.0005,stages=[dict(name='gate',steps=12),dict(name='bath',steps=12,nvt=dict(temperature=.2,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('one-way protocol frame count')
    for a,b in zip(after,frames[3:]):
        for field in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('one-way protocol phase')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records


def triclinic_consistency(args):
    records=[];groups=[]
    variants=[(name,region,'x',3,True,False) for name,region in (tuple(geometries())[0],tuple(geometries())[4])];variants.extend(('driven-block',BlockRegion((-100.,100.)*3),direction,3,False,True) for direction in ('x','y','z','-x'));variants.append(('no-active-gate',BlockRegion((-100.,100.)*3),'x',1000000,True,False))
    for name,region,direction,every,forcing,drive in variants:
        rows=[compare(args,name,region,direction,every,forcing,bath='npt-tri',drive=drive,dt=dt,steps=round(.06/dt),strict=False) for dt in (.002,.001,.0005)];metric=[max(row['max_errors'][key] for key in ('cell','position')) for row in rows]
        if not all(b<.7*a for a,b in zip(metric,metric[1:])):raise AssertionError(('triclinic source splitting refinement',name,direction,metric))
        records.extend(rows);groups.append(dict(case=name+'-'+direction,dt=[row['dt'] for row in rows],max_cell_position_differences=metric,ratios=[a/b for a,b in zip(metric,metric[1:])]))
    return records,groups


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];directions=('x','-x','y','-y','z','-z')
    for (name,region),direction,every,forcing in product(tuple(geometries()),directions,(1,3),(False,True)):records.append(compare(args,name,region,direction,every,forcing))
    for (name,region),direction,mode in product(tuple(geometries()),directions,('translate','rotate')):records.append(compare(args,name,region,direction,3,True,mode=mode))
    for (name,region),direction,bath in product(tuple(geometries()),('x','-z'),('nve','nvt','npt-z')):records.append(compare(args,name,region,direction,3,True,bath=bath,selected=True))
    for direction,bath in product(('x','y','z','-x'),('nve','nvt')):records.append(compare(args,'driven-block',BlockRegion((-100.,100.)*3),direction,3,False,bath=bath,drive=True))
    consistency,refinement=triclinic_consistency(args);checks=independent();audits=open_volume_audit(args);restarts=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,triclinic_consistency=consistency,triclinic_refinement=refinement,source_audits=audits,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),triclinic_consistency=len(consistency),source_audits=len(audits),independent=len(checks),exact_continuations=len(records)+len(consistency)+len(restarts))),flush=True)


if __name__=='__main__':main()

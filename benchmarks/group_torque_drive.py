#!/usr/bin/env python3
"""Collective group torque source paths, independent Euler forces and restarts."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,sin
from pathlib import Path
import platform
import re

import numpy as np

from matterweave import (GroupTorqueDrive,State,Cell,NoseHoover,AxisNPT,Langevin,
    IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import reference
from benchmarks.mdr import continuation


def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def cases():
    yield 'line',((3.,4.,4.),(5.,4.,4.))
    yield 'triangle',((3.,3.,4.),(5.,3.,4.),(3.,5.,4.))
    yield 'rectangle',((3.,2.,4.),(3.,6.,4.),(5.,2.,4.),(5.,6.,4.))
    yield 'tetrahedron',((3.,3.,3.),(5.,3.,3.),(3.,5.,3.),(3.,3.,5.))
    yield 'cloud',((3.,3.,3.),(5.,3.,4.),(3.5,5.,3.2),(4.5,3.2,5.),(5.2,5.3,4.4),(3.4,4.7,5.1))


def torque(mode):return (.07,-.04,.02) if mode=='fixed' else ('A*sin(.02*s)','.04*cos(.03*s)','.02+.0001*s')


def commands(p,group):
    variables=['variable drive_s equal step'];variables.extend(f'variable drive_{name} equal {value:.17g}' for name,value in p.parameters);names={'s':'v_drive_s',**{name:'v_drive_'+name for name,value in p.parameters},'pi':'PI','e':'exp(1)'};values=[]
    for name,value in zip('xyz',p.torque):
        if isinstance(value,str):
            expression=re.sub(r'\b[A-Za-z_][A-Za-z_0-9]*\b',lambda m:names.get(m[0],m[0]),value).replace('**','^');variables.append('variable drive_'+name+' equal "'+expression+'"');values.append('v_drive_'+name)
        else:values.append(format(value,'.17g'))
    return variables+['fix drive '+group+' addtorque/group '+' '.join(values)]


def compare(args,name,positions,omega,mode,unequal,selected,bath):
    label=name+'-'+str(omega)+'-'+mode+'-'+str(unequal)+'-'+selected+'-'+bath;root=args.out/label;root.mkdir(parents=True,exist_ok=True);n=len(positions);masses=tuple(1.+.25*i if unequal else 1. for i in range(n));center=tuple(sum(m*x[k] for m,x in zip(masses,positions))/sum(masses) for k in range(3));velocities=tuple(tuple(v+b for v,b in zip(cross(omega,tuple(x-c for x,c in zip(point,center))),(.03,-.02,.01))) for point in positions);s=State(range(n),masses,positions,velocities,Cell((12.,)*3),types=tuple(range(1,n+1)));ids=tuple(range(0,n,2)) if selected=='half' else None;p=GroupTorqueDrive(torque(mode),particles=ids,parameters=(('A',.07),));setup=['pair_style zero 2','pair_coeff * *'];group='all'
    if ids is not None:setup.append('group selected id '+' '.join(str(i+1) for i in ids));group='selected'
    setup.extend(commands(p,group));options={};fixes=[]
    if bath=='nvt':options=dict(nvt=NoseHoover(.2,.2,tchain=1));fixes=['unfix integrate','fix integrate all nvt temp .2 .2 .2 tchain 1','fix_modify integrate temp full']
    if bath=='npt-z':options=dict(npt=AxisNPT(.2,.001,.2,1.,axes=('z',),mtk=False,tchain=1,pchain=1));fixes=['unfix integrate','fix integrate all npt temp .2 .2 .2 z .001 .001 1 mtk no tchain 1 pchain 1 fixedpoint 0 0 0','fix_modify integrate temp full press tensor']
    thermo,atoms,boxes=reference(root,args.lmp,s,{},setup,.0002,60,fixes=fixes,record_boxes=True,independent_thermo=True);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[p],dt=.0002,steps=60,pressure=True,**options));errors=np.zeros(6)
    for f,t,a,box in zip(frames,thermo,atoms,boxes):errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(f.settings.box)-box))])
    if max(errors)>1e-8:raise AssertionError((label,errors))
    continuation(args.out/(label+'.npz'),frames);initial=p.response(s);row=dict(case=label,frames=len(frames),initial_rank=initial.rank,initial_residual_torque=initial.residual_torque,max_errors=dict(zip(('position','velocity','force','energy','pressure','box'),map(float,errors))),exact_restart=True);print(json.dumps(row),flush=True);return row


def independent():
    records=[]
    for a,b,mass,omega,target,angle in product((.7,1.3,3.),(.8,2.),(.5,2.),((.1,.2,.3),(0.,)*3),((0.,0.,.2),(.7,-.4,.2)),(0.,.4)):
        def rotated(v):return (cos(angle)*v[0]-sin(angle)*v[1],sin(angle)*v[0]+cos(angle)*v[1],v[2])
        body=((-a,-b,0.),(-a,b,0.),(a,-b,0.),(a,b,0.));points=tuple(tuple(x+4. for x in rotated(v)) for v in body);velocities=tuple(rotated(cross(omega,v)) for v in body);s=State(range(4),(mass,)*4,points,velocities);p=GroupTorqueDrive(rotated(target));r=p.response(s);moments=(4*mass*b*b,4*mass*a*a,4*mass*(a*a+b*b));inertial=cross(omega,tuple(I*w for I,w in zip(moments,omega)));alpha=tuple((t-u)/I for t,u,I in zip(target,inertial,moments));expected=tuple(rotated(tuple(mass*(u+v) for u,v in zip(cross(alpha,x),cross(omega,cross(omega,x))))) for x in body);error=max(abs(x-y) for actual,wanted in zip(r.forces,expected) for x,y in zip(actual,wanted));torque_error=max(abs(x-y) for x,y in zip(r.applied_torque,rotated(target)))
        if max(error,torque_error)>2e-12:raise AssertionError(('independent diagonal Euler response',error,torque_error))
        records.append(dict(a=a,b=b,mass=mass,omega=omega,target=target,angle=angle,max_force_error=error,max_torque_error=torque_error))
    return records


def continuations(args):
    records=[];name,points=list(cases())[3];s=State(range(4),(1.,)*4,points,((.03,.02,-.01),)*4,Cell((12.,)*3));p=GroupTorqueDrive(('.001*s','A*cos(.1*s)',.02),parameters=(('A',.04),))
    for shape,finite in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.2,.3))),('langevin',dict(thermostat=Langevin(.2,.3,93))),('npt-z',dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.2,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.2,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.2,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.))))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.0002,steps=20,pressure=True,**finite,**options));continuation(args.out/(shape+'-'+bath+'.npz'),frames);records.append(dict(case=shape+'-'+bath,frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    path=args.out/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p)],dt=.0002,stages=[dict(name='drive',steps=12),dict(name='bath',steps=12,nvt=dict(temperature=.2,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[8]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[8:]):raise AssertionError('collective torque protocol count')
    for a,b in zip(after,frames[8:]):
        for field in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy:raise AssertionError('collective torque protocol phase')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for (name,positions),omega,mode,unequal,selected,bath in product(tuple(cases()),((0.,)*3,(0.,0.,.3),(.1,.2,.3)),('fixed','step'),(False,True),('all','half'),('nve','nvt','npt-z')):records.append(compare(args,name,positions,omega,mode,unequal,selected,bath))
    checks=independent();restarts=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),independent=len(checks),exact_continuations=len(records)+len(restarts))),flush=True)


if __name__=='__main__':main()

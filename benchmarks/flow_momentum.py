#!/usr/bin/env python3
"""Constant-flow force balance against source and analytic momentum/work."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import fsum,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (FlowMomentumConstraint,UniformField,ElectricField,TypedBonds,
    ForceOverride,State,Cell,evaluate,NoseHoover,Langevin,AxisNPT,velocity_verlet)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import reference,configuration
from benchmarks.mdr import continuation


def state(n,unequal):
    return State(range(n),tuple(1.+.5*i if unequal else 1. for i in range(n)),tuple((2.+.85*i,4.+.2*(i%2),4.+.1*(i%3)) for i in range(n)),tuple((.3+.01*i,.02-.01*i,-.1+.02*i) for i in range(n)),Cell((12.,)*3),types=tuple(range(1,n+1)),charges=tuple(1.+(i%2) for i in range(n)))


def field(kind):
    values=(.01,-.02,.03)
    if kind=='charge':return ElectricField(values),['fix drive all efield '+' '.join(map(str,values)),'fix_modify drive energy yes']
    if kind=='acceleration':return UniformField(acceleration=values),['fix drive all gravity '+str(sqrt(sum(v*v for v in values)))+' vector '+' '.join(map(str,values)),'fix_modify drive energy yes']
    return UniformField(force=values),['fix drive all addforce '+' '.join(map(str,values)),'fix_modify drive energy yes']


def compare(args,n,unequal,flags,kind,bonded,selected,bath,late=False):
    name=f'n{n}-{unequal}-'+''.join(str(int(v)) for v in flags)+f'-{kind}-{bonded}-{selected}-{bath}'+('-late' if late else '');root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=state(n,unequal);external,drive=field(kind);ids=tuple(range(0,n,2)) if selected=='half' else None;p=FlowMomentumConstraint(flags,particles=ids);prefix=[];tail=[];commands=['pair_style zero 2','pair_coeff * *'];topology={}
    if bonded:
        bonds=TypedBonds(tuple((i,i+1,1) for i in range(n-1)),((1,.2,.9),));prefix.append(bonds);topology,commands=configuration(bonds)
    group='all'
    if ids is not None:commands.append('group selected id '+' '.join(str(i+1) for i in ids));group='selected'
    constraint='fix flow '+group+' flow/gauss '+' '.join(str(int(v)) for v in flags)
    if late:commands.extend([constraint,*drive]);tail.append(external)
    else:commands.extend([*drive,constraint]);prefix.append(external)
    models=prefix+[p]+tail;options={};fixes=[]
    if bath=='nvt':options=dict(nvt=NoseHoover(.2,.2,tchain=1));fixes=['unfix integrate','fix integrate all nvt temp .2 .2 .2 tchain 1','fix_modify integrate temp full']
    thermo,atoms,boxes=reference(root,args.lmp,s,topology,commands,.0005,40,fixes=fixes,record_boxes=True,independent_thermo=True,post_commands=['print "FLOW $(f_flow[1]:%.17g) $(f_flow[2]:%.17g) $(f_flow[3]:%.17g)"']);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=models,dt=.0005,steps=40,pressure=True,**options));errors=np.zeros(6)
    for f,t,a,box in zip(frames,thermo,atoms,boxes):errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(f.settings.box)-box))])
    f=frames[-1];snapshot=replace(s,positions=f.positions,velocities=f.velocities);before=evaluate(snapshot,prefix);response=p.apply(snapshot,before.forces);line=next(line for line in (root/'screen.txt').read_text().splitlines() if line.startswith('FLOW '));source=np.array(list(map(float,line.split()[1:])));change_error=float(np.max(abs(source-response.applied_force)))
    if max(max(errors),change_error)>1e-8:raise AssertionError((name,errors,change_error))
    continuation(args.out/(name+'.npz'),frames);row=dict(case=name,frames=len(frames),max_errors=dict(zip(('position','velocity','force','energy','pressure','box'),map(float,errors))),applied_force_error=change_error,exact_restart=True);print(json.dumps(row),flush=True);return row


def independent():
    records=[];rng=np.random.default_rng(193);s=state(6,True);forces=tuple(map(tuple,rng.normal(0.,1.,(6,3))))
    for flags,selected in product(tuple(product((0,1),repeat=3)),((0,2,4),tuple(range(6)))):
        p=FlowMomentumConstraint(flags,particles=selected);r=p.apply(s,forces)
        with localcontext() as context:
            context.prec=100;D=Decimal;mass=sum(D(s.masses[i]) for i in selected);totals=tuple(sum(D(forces[i][k]) for i in selected) for k in range(3));expected=tuple(tuple(float(D(forces[i][k])-D(s.masses[i])*totals[k]/mass) if flags[k] and i in selected else forces[i][k] for k in range(3)) for i in range(6));error=max(abs(x-y) for a,b in zip(r.forces,expected) for x,y in zip(a,b))
        if error>1e-15:raise AssertionError('100-digit group flow correction')
        records.append(dict(case='100-digit-force-projection',directions=flags,ids=selected,absolute_error=error))
    # Constant per-owner forces give an exact quadratic trajectory and
    # constant flow-constraint power, independently of the MD integrator.
    for flags in product((0,1),repeat=3):
        p=FlowMomentumConstraint(flags);external=UniformField(force=(.01,-.02,.03));old=external.evaluate(s);r=p.apply(s,old.forces);duration=.02;last,result=list(velocity_verlet(s,[external,p],.0005,40))[-1];position=tuple(tuple(x+duration*v+.5*duration*duration*f/m for x,v,f in zip(point,velocity,force)) for point,velocity,force,m in zip(s.positions,s.velocities,r.forces,s.masses));error=max(abs(x-y) for a,b in zip(last.positions,position) for x,y in zip(a,b));mass=fsum(s.masses);center_velocity=tuple(fsum(m*v[k] for m,v in zip(s.masses,s.velocities))/mass for k in range(3));power=-sum((len(s.ids)*f*v if active else 0.) for f,v,active in zip(external.force,center_velocity,flags));work_error=abs(result.energy+last.kinetic_energy-old.energy-s.kinetic_energy-duration*power)
        if max(error,work_error)>1e-12:raise AssertionError(('analytic constant-flow trajectory/work',error,work_error))
        records.append(dict(case='analytic-constant-force-trajectory-work',directions=flags,max_position_error=error,work_error=work_error))
    return records


def continuations(args):
    records=[];s=state(4,True);models=[field('charge')[0],FlowMomentumConstraint((1,0,1))]
    for shape,finite in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.2,.3))),('langevin',dict(thermostat=Langevin(.2,.3,93))),('npt-z',dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',))))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,charges=s.charges,potentials=models,dt=.0005,steps=20,pressure=True,**finite,**options));continuation(args.out/(shape+'-'+bath+'.npz'),frames);records.append(dict(case=shape+'-'+bath,frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    path=args.out/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,charges=s.charges,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.0005,stages=[dict(name='flow',steps=12),dict(name='bath',steps=12,nvt=dict(temperature=.2,tdamp=.3))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[8]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[8:]):raise AssertionError('flow protocol frame count')
    for a,b in zip(after,frames[8:]):
        for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if a.pressure_tensor!=b.pressure_tensor or a.potential_energy!=b.potential_energy:raise AssertionError('flow protocol order/phase')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records


def arithmetic_audits(args):
    records=[]
    for name,mass in (('tiny-mass-acceleration-overflow',1e-308),('group-force-and-mass-overflow',1e308)):
        root=args.out/('audit-'+name);root.mkdir(parents=True,exist_ok=True);s=State((0,1),(mass,)*2,((2.,2.,2.),(3.,2.,2.)),((0.,)*3,)*2,Cell((8.,)*3));thermo,atoms=reference(root,args.lmp,s,{},['pair_style zero 2','pair_coeff * *','fix drive all setforce 1e308 0 0','fix flow all flow/gauss 1 0 0'],.001,0);source=atoms[0][:,7:10];native=evaluate(s,[ForceOverride((1e308,0.,0.)),FlowMomentumConstraint((1,0,0))])
        if np.isfinite(source).all() or native.forces!=((0.,)*3,)*2:raise AssertionError('source actual nonfinite versus finite flow snapshot')
        row=dict(case=root.name,snapshot_only=True,source_forces=[[float(v) if np.isfinite(v) else str(v) for v in row] for row in source],native_forces=native.forces);(root/'comparison.json').write_text(json.dumps(row,indent=2)+'\n');records.append(row)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[];flags=tuple(row for row in product((0,1),repeat=3) if any(row))
    for unequal,directions,kind,bonded,selected,bath in product((False,True),flags,('force','acceleration','charge'),(False,True),('all','half'),('nve','nvt')):records.append(compare(args,4,unequal,directions,kind,bonded,selected,bath))
    for n,late in product((2,6),(False,True)):records.append(compare(args,n,True,(1,0,1),'charge',True,'half','nve',late=late))
    checks=independent();audits=arithmetic_audits(args);restarts=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(checks),exact_continuations=len(records)+len(restarts))),flush=True)


if __name__=='__main__':main()

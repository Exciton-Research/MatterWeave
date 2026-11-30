#!/usr/bin/env python3
"""Collective density umbrella source trajectories and analytic dimer checks."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import DensityModeBias,State,Cell,NoseHoover,AxisNPT,Langevin,evaluate
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.native_physics import reference
from benchmarks.mdr import continuation


def state(n):
    rng=np.random.default_rng(194+n);return State(tuple(range(n)),(1.,)*n,rng.uniform(1.,6.,(n,3)),rng.normal(0.,.05,(n,3)),Cell((8.,9.,10.)))


def compare(args,n,modes,stiffness,target,selected,bath,*,winding=False,tilts=None):
    name='n'+str(n)+'-k'+','.join(map(str,modes))+'-'+str(stiffness)+'-'+str(target)+'-'+selected+'-'+bath+('-winding' if winding else '')+('-skew' if tilts is not None else '');root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=state(n)
    if winding:
        x=list(s.positions);v=list(s.velocities);x[0]=(2.,3.,9.999);v[0]=(.01,.02,.4);s=replace(s,positions=x,velocities=v)
    if tilts is not None:s=replace(s,cell=Cell(s.cell.lengths,tilts))
    ids=tuple(range(0,n,2)) if selected=='half' else None;k=tuple(index*(2*pi/length) for index,length in zip(modes,s.cell.lengths));p=DensityModeBias(k,stiffness,target,particles=ids);commands=['pair_style zero 2','pair_coeff * *'];group='all'
    if ids is not None:commands.append('group selected id '+' '.join(str(i+1) for i in ids));group='selected'
    commands.extend(['fix bias '+group+' rhok '+' '.join(map(str,(*modes,stiffness,target))),'fix_modify bias energy yes']);options={};fixes=[]
    if bath=='nvt':options=dict(nvt=NoseHoover(.2,.2,tchain=1));fixes=['unfix integrate','fix integrate all nvt temp .2 .2 .2 tchain 1','fix_modify integrate temp full']
    if bath=='npt-z':options=dict(npt=AxisNPT(.2,.001,.2,1.,axes=('z',),mtk=False,tchain=1,pchain=1));fixes=['unfix integrate','fix integrate all npt temp .2 .2 .2 z .001 .001 1 mtk no tchain 1 pchain 1 fixedpoint 0 0 0','fix_modify integrate temp full press tensor']
    thermo,atoms,boxes=reference(root,args.lmp,s,{},commands,.0002,20,fixes=fixes,record_boxes=True,independent_thermo=True,neighbor_check=not winding,post_commands=['print "DENSITY $(f_bias[1]:%.17g) $(f_bias[2]:%.17g) $(f_bias[3]:%.17g)"']);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.0002,steps=20,pressure=True,**options));errors=np.zeros(6)
    for f,t,a,box in zip(frames,thermo,atoms,boxes):errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(f.settings.box)-box))])
    line=next(line for line in (root/'screen.txt').read_text().splitlines() if line.startswith('DENSITY '));source_mode=np.array(list(map(float,line.split()[1:])));native_mode=p.mode(frames[-1]);mode_error=float(np.max(abs(np.asarray(native_mode[:3])-source_mode)))
    if max(max(errors),mode_error)>1e-8:raise AssertionError((name,errors,mode_error))
    continuation(args.out/(name+'.npz'),frames);row=dict(case=name,frames=len(frames),max_errors=dict(zip(('position','velocity','force','energy','pressure','box'),map(float,errors))),max_mode_error=mode_error,exact_restart=True);print(json.dumps(row),flush=True);return row


def independent():
    records=[]
    for theta,stiffness,target in product((.1,.3,.9,1.7,2.8),(-2.,.3,3.),(-.4,0.,.7,2.)):
        s=State((0,1),(1.,)*2,((0.,0.,0.),(theta,0.,0.)),((0.,)*3,)*2);p=DensityModeBias((1.,0.,0.),stiffness,target);r=evaluate(s,[p]);amplitude=sqrt(2)*cos(theta/2);energy=.5*stiffness*(amplitude-target)**2;force=-stiffness*(amplitude-target)*sin(theta)/(2*amplitude);error=max(abs(r.energy-energy),abs(r.forces[0][0]-force),abs(r.forces[1][0]+force))
        if error>1e-13:raise AssertionError('independent two-particle mode')
        records.append(dict(theta=theta,stiffness=stiffness,target=target,absolute_error=error))
    return records


def continuations(args):
    records=[];s=state(4);p=DensityModeBias.from_cell(s.cell,(1,-1,2),stiffness=2.,target=.7)
    for shape,finite in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.2,.2))),('langevin',dict(thermostat=Langevin(.2,.2,93))),('npt-z',dict(npt=AxisNPT(.2,.001,.2,1.,axes=('z',))))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.0002,steps=16,pressure=True,**finite,**options));continuation(args.out/(shape+'-'+bath+'.npz'),frames);records.append(dict(case=shape+'-'+bath,frames=len(frames),exact_restart=True))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    path=args.out/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[dict(style='density_mode_bias',modes=[1,-1,2],stiffness=2.,target=.7)],dt=.0002,stages=[dict(name='nve',steps=8),dict(name='npt',steps=8,npt=dict(mode='axes',temperature=.2,pressure=.001,tdamp=.2,pdamp=1.,axes=['z']))]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[4]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[4:]):raise AssertionError('density protocol count')
    for a,b in zip(after,frames[4:]):
        for field in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.potential_energy!=b.potential_energy or a.pressure_tensor!=b.pressure_tensor:raise AssertionError('density protocol phase')
    records.append(dict(case='deleted-input-protocol',frames=len(frames),exact_restart=True));return records


def extra_controls(args):
    records=[compare(args,8,(1,-1,2),3.,.7,'all',bath,winding=True) for bath in ('nve','nvt','npt-z')]
    records.extend(compare(args,8,(1,-1,2),3.,.7,'all',bath,tilts=(.7,-.3,.4)) for bath in ('nve','nvt'));return records


def zero_mode_audit(args):
    from benchmarks.native_physics import write_data
    records=[];s=State(tuple(range(4)),(1.,)*4,tuple((x,0.,0.) for x in (1.,-1.,pi+1.,-pi-1.)),((0.,)*3,)*4,Cell((4*pi,)*3,periodic=(False,)*3))
    for target in (0.,1.):
        root=args.out/('audit-zero-mode-'+str(target));root.mkdir(parents=True,exist_ok=True);path=root/'source.data';write_data(path,s,{});text=path.read_text()
        for axis in 'xyz':text=text.replace(f'0 {4*pi:.17g} {axis}lo {axis}hi',f'{-2*pi:.17g} {2*pi:.17g} {axis}lo {axis}hi')
        path.write_text(text);thermo,atoms=reference(root,args.lmp,s,{},['pair_style zero 2','pair_coeff * *','fix bias all rhok 2 0 0 2 '+str(target),'fix_modify bias energy yes'],.0002,0,data_file=path);source=atoms[0][:,7:10];p=DensityModeBias((1.,0.,0.),2.,target)
        if np.isfinite(source).all():raise AssertionError('expected observed source zero-mode nonfinite forces')
        native=None;error=None
        try:native=evaluate(s,[p])
        except ValueError as exc:error=str(exc)
        if (target==0. and (native is None or native.energy!=0. or any(any(row) for row in native.forces))) or (target and (error is None or 'undefined force' not in error)):raise AssertionError('native density zero-mode limit')
        row=dict(case=root.name,source_forces=[[float(v) if np.isfinite(v) else str(v) for v in row] for row in source],native_forces=None if native is None else native.forces,native_error=error,snapshot_only=True);(root/'comparison.json').write_text(json.dumps(row,indent=2)+'\n');records.append(row)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for n,modes,stiffness,target,selected,bath in product((2,4,8),((1,0,0),(1,-1,2),(0,0,0)),(-2.,.3,3.),(-.2,0.,.7,2.),('all','half'),('nve','nvt','npt-z')):records.append(compare(args,n,modes,stiffness,target,selected,bath))
    records.extend(extra_controls(args));checks=independent();audits=zero_mode_audit(args);restarts=continuations(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=checks,native_continuations=restarts);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(checks),exact_continuations=len(records)+len(restarts))),flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Matched source CFG trajectories, independent geometry, native bodies and restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import CFGWriter,write_cfg,ZeroPair,Cell,IsotropicNPT,NoseHoover
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from matterweave.runfile import read_run
from matterweave.protocol import run_protocol
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source
from benchmarks.brownian import continuation
from tests.test_cfg_writer import parse,state,frame_cell


def check_snapshot(path,s,*,unwrap=False,fields=None):
    scale,matrix,names,owners=parse(path);cell=frame_cell(s);error=0.;positions=np.asarray(s.positions);expected_types=np.asarray(s.types);masses=np.asarray(s.masses if hasattr(s,'masses') else s.settings.masses)
    if masses.ndim==0:masses=np.full(len(positions),masses)
    if scale!=(10. if unwrap else 1.):raise AssertionError('CFG display scale')
    np.testing.assert_array_equal(matrix,cell.vectors)
    with localcontext() as context:
        context.prec=100;lx,ly,lz=map(Decimal,cell.lengths);xy,xz,yz=map(Decimal,cell.tilts)
        for i,(position,row) in enumerate(zip(positions,owners)):
            x,y,z=map(Decimal,map(float,position));sz=z/lz;sy=(y-yz*sz)/ly;sx=(x-xy*sy-xz*sz)/lx;expected=[]
            for v,periodic in zip((sx,sy,sz),cell.periodic):
                if unwrap:v=(v-Decimal('.5'))/10+Decimal('.5')
                elif periodic:v=v-v.to_integral_value(rounding='ROUND_FLOOR')
                expected.append(float(v))
            error=max(error,float(np.max(abs(np.asarray(row['fractional'])-expected))));error=max(error,abs(row['mass']-masses[i]))
            if fields is not None:
                for name,values in fields.items():error=max(error,abs(row['auxiliary'][name]-values[i]))
            if 'type' in names and row['auxiliary']['type']!=expected_types[i]:raise AssertionError('CFG type identity')
    if error>8e-14:raise AssertionError(('independent CFG geometry or fields',path,error))
    return error


def matched(args):
    records=[]
    for skew,unwrap,labels,aux in product((False,True),repeat=4):
        root=args.out/('source-'+str((skew,unwrap,labels,aux)));root.mkdir(parents=True,exist_ok=True);s=state(skew);write_data(root/'system.data',s,{});columns=('id','type','vx','vy','vz','q','fx','fy','fz') if aux else ();positions='xsu ysu zsu' if unwrap else 'xs ys zs';commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero 1','pair_coeff * *','fix motion all nve','timestep .001','thermo 1','thermo_style custom step pe ke','thermo_modify norm no format float %.17g','dump cfgout all cfg 1 source.*.cfg mass type '+positions+(' '+' '.join(columns) if columns else ''),'dump_modify cfgout sort id format float %.17g'+(' element H C' if labels else ''),'run 12'];run_source(args,root,commands,3);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[ZeroPair(1.)],dt=.001,steps=12,pressure=True));write_cfg(root/'native.*.cfg',frames,unwrap=unwrap,type_elements={1:'H',2:'C'} if labels else (),auxiliary=columns);maximum=np.zeros(4)
        for index,frame in enumerate(frames):
            a=parse(root/('source.'+str(index)+'.cfg'));b=parse(root/('native.'+str(index)+'.cfg'));assert a[:3]==b[:3]
            for source,native in zip(a[3],b[3]):
                assert source['element']==native['element'];maximum[0]=max(maximum[0],abs(source['mass']-native['mass']));maximum[1]=max(maximum[1],float(np.max(abs(np.asarray(source['fractional'])-native['fractional']))))
                for key in columns:maximum[2]=max(maximum[2],abs(source['auxiliary'][key]-native['auxiliary'][key]))
            maximum[3]=max(maximum[3],check_snapshot(root/('native.'+str(index)+'.cfg'),frame,unwrap=unwrap))
        if max(maximum)>8e-14:raise AssertionError(('source CFG',root.name,maximum))
        continuation(root/'phase.npz',frames,mid=4);records.append(dict(case=root.name,source_frames=len(frames),mass_error=float(maximum[0]),fractional_error=float(maximum[1]),auxiliary_error=float(maximum[2]),independent_decimal_error=float(maximum[3]),exact_checkpoint=True))
        print(json.dumps(records[-1]),flush=True)
    return records


def independent(args):
    records=[]
    for skew,unwrap,periodic in product((False,True),(False,True),((True,True,True),(True,True,False),(True,False,False))):
        s=state(skew);s=replace(s,cell=replace(s.cell,periodic=periodic));root=args.out/('independent-'+str((skew,unwrap,periodic)));root.mkdir(parents=True,exist_ok=True);write_cfg(root/'snapshot.cfg',[s],unwrap=unwrap,preserve_ids=True);error=check_snapshot(root/'snapshot.cfg',s,unwrap=unwrap,fields=dict(id=s.ids,vx=[v[0] for v in s.velocities],q=s.charges));records.append(dict(case=root.name,decimal_geometry_and_fields_error=error))
    return records


def native(args):
    records=[]
    for geometry,bath in product(('point','sphere','body'),('nve','nvt','npt')):
        s=state(bath!='npt');extra=dict(radii=(.1,.2),angular_velocities=((.01,.02,.03),)*2) if geometry=='sphere' else dict(semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2) if geometry=='body' else {};options=dict(nvt=NoseHoover(.02,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.02,.001,.3,1.)) if bath=='npt' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[ZeroPair(1.)],dt=.001,steps=8,pressure=True,**extra,**options));columns=('id','type','vx','vy','vz','q','fx','fy','fz')+ (('radius','omegax','omegay','omegaz') if geometry=='sphere' else ('shapex','shapey','shapez','quatw','quati','quatj','quatk','angmomx','angmomy','angmomz','tqx','tqy','tqz') if geometry=='body' else ());root=args.out/('native-'+geometry+'-'+bath);root.mkdir(parents=True,exist_ok=True);write_cfg(root/'frame.*.cfg',frames,auxiliary=columns);maximum=0.
        for index,frame in enumerate(frames):
            fields=dict(fx=frame.forces[:,0],q=frame.charges)
            if geometry=='body':fields.update(shapex=2*frame.semiaxes[:,0],quatw=frame.quaternions[:,0],angmomz=frame.angular_momenta[:,2],tqz=frame.torques[:,2])
            if geometry=='sphere':fields.update(radius=frame.radii,omegaz=frame.angular_velocities[:,2])
            maximum=max(maximum,check_snapshot(root/('frame.'+str(index)+'.cfg'),frame,fields=fields))
        continuation(root/'phase.npz',frames,mid=3);records.append(dict(case=root.name,frames=len(frames),independent_geometry_and_fields_error=maximum,exact_checkpoint=True))
    for body in (False,True):
        s=state();root=args.out/('protocol-'+str(body));root.mkdir(parents=True,exist_ok=True);payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,charges=s.charges,box=s.cell.lengths,potentials=[potential_spec(ZeroPair(1.))],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])
        if body:payload.update(semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2)
        path=root/'input.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);path.rename(root/'archived-input.json');frames=list(run_protocol(run,pressure=True));write_cfg(root/'frame.*.cfg',frames);assert len(list(root.glob('frame.*.cfg')))==len(frames)
        for mid in (2,3,4,6):continuation(root/('phase-'+str(mid)+'.npz'),frames,mid=mid,protocol=True)
        records.append(dict(case=root.name,frames=len(frames),duplicate_boundary_preserved=True,original_input_deleted=True,exact_checkpoints=4))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);analytic=independent(args);controls=native(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,native=controls);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),independent_controls=len(analytic),native_controls=len(controls),exact_checkpoints=len(source)+len(controls)-2+8)),flush=True)


if __name__=='__main__':main()

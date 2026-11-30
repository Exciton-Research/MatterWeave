#!/usr/bin/env python3
"""Unchanged binary custom dumps, analytic inputs and independent layout fixtures."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import (Cell,HeatDrive,read_lammps_binary_dump,iter_lammps_binary_dump,
    iter_lammps_dump)
from matterweave.array_md import periodic_md
from matterweave.rotation import quaternion,matrix
from benchmarks.native_physics import write_data as write_points
from benchmarks.sphere_contacts import write_data as write_spheres
from benchmarks.ellipsoids import write_data as write_bodies
from benchmarks.general_dump import general_data
from benchmarks.mdr import continuation
from tests.test_dump_import import sample
from tests.test_binary_dump import fixture,COLUMNS,ROWS


COORDINATES={'cartesian':'x y z','scaled':'xs ys zs','unwrapped':'xu yu zu','scaled-unwrapped':'xsu ysu zsu'}


def source(args,shape,geometry,metadata):
    root=args.out/(shape+'-'+geometry+'-'+str(metadata));root.mkdir(parents=True,exist_ok=True);s=sample(shape);periodic=(True,False,True) if geometry=='partial' else (False,)*3 if geometry=='open' else (True,)*3;cell=Cell(s.cell.lengths,(0.,)*3 if geometry in ('orthogonal','open') else s.cell.tilts,periodic);fraction=(2.1 if periodic[0] else .1,-1.8 if periodic[1] else .2,1.3 if periodic[2] else .3);s=replace(s,cell=cell,positions=(cell.cartesian(fraction),cell.cartesian((.4,)*3)),charges=s.charges if shape=='point' else (0.,0.));origin=(.3,-.7,1.1) if geometry=='general' else (0.,)*3;basis=quaternion((.72,-.21,.43,.13));style='full' if shape=='point' else 'sphere' if shape=='sphere' else 'ellipsoid'
    if geometry=='general':general_data(root/'system.data',s,basis,origin)
    elif shape=='point':write_points(root/'system.data',s,{})
    elif shape=='sphere':write_spheres(root/'system.data',s)
    else:write_bodies(root/'system.data',s)
    commands=['units lj','atom_style '+style,'boundary '+' '.join('p' if p else 'f' for p in periodic),'atom_modify sort 0 0','read_data system.data','pair_style zero 1','pair_coeff * *'];columns='id type mass {coords} ix iy iz vx vy vz'+(' q' if shape=='point' else ' radius omegax omegay omegaz' if shape=='sphere' else '');rename=''
    if shape=='sphere':commands.extend(f'set atom {i} mass {m:.17g}' for i,m in enumerate(s.masses,1))
    if shape=='ellipsoid':
        commands.append('compute geometry all property/atom shapex shapey shapez quatw quati quatj quatk');columns+=' '+' '.join('c_geometry['+str(k)+']' for k in range(1,8))+' angmomx angmomy angmomz';rename=' '+' '.join('colname '+str(k)+' '+name for k,name in enumerate(('shapex','shapey','shapez','quatw','quati','quatj','quatk'),13))
    commands.extend(['reset_timestep 17','timestep .002','fix integrate all '+('nve' if shape=='point' else 'nve/sphere' if shape=='sphere' else 'nve/asphere'),'thermo_style custom step time','thermo_modify norm no format float %.17g','thermo 1'])
    for index,(name,coords) in enumerate(COORDINATES.items()):
        for binary in (False,True):
            label=name+('-binary' if binary else '-text');filename=name+('.bin' if binary else '.dump');commands.extend(['dump '+label+' all custom 1 '+filename+' '+columns.format(coords=coords),'dump_modify '+label+' sort id format float %.17g'+(' triclinic/general yes' if geometry=='general' else '')+rename+(' units yes time yes' if binary and metadata else '')])
    commands.append('run 4');(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((root.name,(completed.stdout+completed.stderr)[-3000:]))
    times={};reading=False
    for line in completed.stdout.splitlines():
        row=line.split()
        if row[:2]==['Step','Time']:reading=True
        elif row and row[0]=='Loop':reading=False
        elif reading and len(row)==2 and row[0].isdigit():times[int(row[0])]=float(row[1])
    records=[]
    for name in COORDINATES:
        binary=list(iter_lammps_binary_dump(root/(name+'.bin')));text=list(iter_lammps_dump(root/(name+'.dump')))
        if len(binary)!=5 or len(text)!=5:raise AssertionError('source binary/text frame count')
        for b,t in zip(binary,text):
            if b.state!=t.state or b.source_to_native!=t.source_to_native or b.origin!=t.origin:raise AssertionError('binary/text native state mismatch')
            if b.header.units!=('lj' if metadata else None) or b.header.time!=(times[b.state.step] if metadata else None):raise AssertionError('source units/time metadata')
        first=binary[0];error=float(np.max(abs(np.asarray(first.state.positions)-s.positions)));velocity=float(np.max(abs(np.asarray(first.state.velocities)-s.velocities)));cell_error=float(np.max(abs(np.asarray(first.state.cell.vectors)-s.cell.vectors)));bound=4*np.finfo(float).eps*512*max(np.abs(s.cell.vectors).sum(axis=0)) if name=='scaled-unwrapped' else 2e-13
        if error>bound or max(velocity,cell_error)>2e-13:raise AssertionError(('analytic source input',shape,geometry,name,error,velocity,cell_error,bound))
        if first.origin!=origin or first.state.types!=s.types or first.state.ids!=s.ids or first.state.charges!=s.charges:raise AssertionError('source identity/origin/charge')
        spin=0.
        if shape=='sphere':spin=float(np.max(abs(np.asarray(first.state.angular_velocities)-s.angular_velocities)))
        if shape=='ellipsoid':spin=max(float(np.max(abs(np.asarray(first.state.angular_momenta)-s.angular_momenta))),max(float(np.max(abs(np.asarray(matrix(a))-matrix(b)))) for a,b in zip(first.state.quaternions,s.quaternions)))
        if spin>2e-13:raise AssertionError('analytic finite-particle spin/orientation')
        last=binary[-1].state;finite=dict(radii=last.radii,angular_velocities=last.angular_velocities,semiaxes=last.semiaxes,quaternions=last.quaternions,angular_momenta=last.angular_momenta);frames=list(periodic_md(last.positions,last.velocities,last.cell,masses=last.masses,types=last.types,charges=last.charges,potentials=[HeatDrive(.001,every=3)],dt=.0001,steps=6,start_step=last.step,pressure=True,**finite));label=root.name+'-'+name;continuation(args.out/(label+'.npz'),frames,mid=3);record=dict(case=label,frames=len(binary),binary_text_exact=True,analytic_position_error=error,analytic_position_bound=bound,analytic_velocity_error=velocity,analytic_cell_error=cell_error,analytic_spin_error=spin,exact_restart=True);records.append(record);print(json.dumps(record),flush=True)
    return records


def layouts(args):
    records=[];root=args.out/'independent-layouts';root.mkdir(parents=True,exist_ok=True)
    for order,bigint,revision in product(('<','>'),(4,8),(0,1,2)):
        path=root/(('little' if order=='<' else 'big')+f'-int{bigint}-revision{revision}.bin');path.write_bytes(fixture(order=order,bigint=bigint,revision=revision,magic=revision!=0));options=dict(bigint_bytes=bigint)
        if revision!=2:options['columns']=COLUMNS
        if revision==0:options['endian']='little' if order=='<' else 'big'
        imported=read_lammps_binary_dump(path,**options)
        if imported.values!=(ROWS[1],ROWS[0]) or imported.state.ids!=(4,9) or imported.state.positions!=((1.,2.,3.),(2.,3.,4.)) or imported.state.velocities!=((-.1,-.2,-.3),(.1,.2,.3)):raise AssertionError('literal independent binary layout fixture')
        records.append(dict(case=path.name,atoms=2,empty_and_nonempty_chunks=4,exact_literal_state=True))
    return records


def protocol(args):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    source_path=args.out/'point-orthogonal-False'/'unwrapped.bin';path=args.out/'deleted-input.json';temporary=args.out/'deleted-source.bin';temporary.write_bytes(source_path.read_bytes());path.write_text(json.dumps(dict(version=1,system=dict(format='lammps_binary_dump',file=temporary.name,frame=4),potentials=[dict(style='heat_drive',rate=.001,every=3)],dt=.001,stages=[dict(name='one',steps=5),dict(name='two',steps=7,dt=.002)]),indent=2)+'\n');run=read_run(path);path.unlink();temporary.unlink();frames=list(run_protocol(run,pressure=True));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[7]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[7:]):raise AssertionError('binary source-free protocol count')
    for a,b in zip(after,frames[7:]):
        np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities)
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('binary source-free protocol pressure')
    return dict(case='deleted-input-and-binary-protocol',frames=len(frames),exact_restart=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for shape,geometry,metadata in product(('point','sphere','ellipsoid'),('orthogonal','tilted','partial','open','general'),(False,True)):
        if shape=='sphere' and geometry=='general':continue
        records.extend(source(args,shape,geometry,metadata))
    checks=layouts(args);tail=protocol(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent_layouts=checks,native_continuations=[tail]);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),decoded_frames=sum(r['frames'] for r in records),independent_layouts=len(checks),exact_continuations=len(records)+1)),flush=True)


if __name__=='__main__':main()

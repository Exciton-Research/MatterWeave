#!/usr/bin/env python3
"""Native binary export checked by the unchanged source converter and exact imports."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

from matterweave import (State,Cell,BinaryDumpWriter,iter_lammps_binary_dump,
    HeatDrive,GroupTorqueDrive,NoseHoover,Langevin,AxisNPT,IsotropicNPT,
    AnisotropicNPT,TriclinicNPT,StressNPT,MDRContact,PlaneRegion,
    ChargeDynamics,ChargeEquilibration)
from matterweave.array_md import periodic_md
from benchmarks.mdr import continuation
from tests.test_dump_import import sample


def snapshot(frame):
    if isinstance(frame,State):return replace(frame,ids=tuple(range(1,len(frame.ids)+1)))
    mass=frame.settings.masses
    try:masses=tuple(mass)
    except TypeError:masses=(float(mass),)*len(frame.positions)
    return State(range(1,len(frame.positions)+1),masses,frame.positions,frame.velocities,
        frame.settings.cell or Cell(frame.settings.box),step=frame.step,types=frame.types,
        charges=frame.charges,radii=frame.radii,angular_velocities=frame.angular_velocities,
        semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta)


def compare(args,name,frames,*,times=None,checkpoint=True):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);records=[];times=[f.step*.0002 for f in frames] if times is None else times
    for endian in ('little','big'):
        path=root/(endian+'.bin')
        with BinaryDumpWriter(path,endian=endian,units='lj',chunk_atoms=1) as writer:
            for f,t in zip(frames,times):writer.write(f,time=t)
        decoded=tuple(iter_lammps_binary_dump(path))
        if len(decoded)!=len(frames):raise AssertionError('export decoded frame count')
        for f,data,t in zip(frames,decoded,times):
            if data.state!=snapshot(f) or data.header.time!=t or data.header.units!='lj':raise AssertionError('native full-precision export field or metadata')
            if hasattr(f,'forces'):
                k=data.header.columns.index('fx');np.testing.assert_array_equal(tuple(row[k:k+3] for row in data.values),f.forces)
        if endian==sys.byteorder:records=decoded;native_path=path
    completed=subprocess.run([args.converter,native_path.name],cwd=root,capture_output=True,text=True,timeout=45);(root/'converter.screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError('unchanged source converter failed')
    lines=Path(str(native_path)+'.txt').read_text().splitlines();source=[];steps=[];counts=[];cells=[];columns=[]
    for i,line in enumerate(lines):
        if line=='ITEM: TIMESTEP':steps.append(int(lines[i+1]))
        elif line=='ITEM: NUMBER OF ATOMS':counts.append(int(lines[i+1]))
        elif line.startswith('ITEM: BOX BOUNDS'):cells.append(tuple(tuple(map(float,v.split())) for v in lines[i+1:i+4]))
        elif line.startswith('ITEM: ATOMS'):
            columns.append(tuple(line.split()[2:]));source.append(tuple(tuple(map(float,v.split())) for v in lines[i+1:i+1+counts[-1]]))
    if len(source)!=len(records):raise AssertionError('source converter frame count')
    error=0.
    for f,data,rows,names,bounds,step,count in zip(frames,records,source,columns,cells,steps,counts):
        if names!=data.header.columns or step!=f.step or count!=len(f.positions):raise AssertionError('source converter header metadata')
        expected=np.array(data.values);quantized=np.array([[float(format(v,'.6g')) for v in row] for row in expected]);actual=np.array(rows)
        if not np.array_equal(actual,quantized):raise AssertionError('source converter values differ from their six-digit format')
        error=max(error,float(np.max(abs(actual-expected)/np.maximum(1.,abs(expected)))));raw=data.header.bounds;wanted=tuple(raw[3*k:3*k+3]+(raw[9+k],) for k in range(3)) if data.header.cell_kind==2 else tuple(raw[2*k:2*k+2] for k in range(3))
        if bounds!=wanted:raise AssertionError('source converter full-precision cell header')
    if error>5e-6:raise AssertionError('source converter default six-significant-digit error bound')
    if checkpoint:continuation(root/'phase.npz',frames,mid=len(frames)//2)
    row=dict(case=name,frames=len(frames),native_both_endian_exact=True,unchanged_converter_six_digit_values_exact=True,max_scaled_converter_roundoff=error,exact_restart=checkpoint);print(json.dumps(row),flush=True);return row


def trajectories(s,models,options,steps=8):
    return list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        charges=s.charges,radii=s.radii,angular_velocities=s.angular_velocities,
        semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
        potentials=models,dt=.0002,steps=steps,pressure=True,**options))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--converter',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.converter=str(Path(args.converter).resolve());args.out.mkdir(parents=True,exist_ok=True);records=[];baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93))),('npt-z',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    for shape in ('point','sphere','ellipsoid'):
        s=replace(sample(shape),cell=Cell((4.,5.,6.)));models=[GroupTorqueDrive((.0001,-.0002,.0003)),HeatDrive(.001,every=3)]
        for name,options in baths:records.append(compare(args,shape+'-'+name,trajectories(s,models,options)))
        for name,cell in (('tilted',Cell((4.,5.,6.),(.2,.1,.15))),('partial',Cell((4.,5.,6.),(.2,.1,.15),(True,False,True))),('open',Cell((4.,5.,6.),periodic=(False,)*3)),('large-winding',Cell((4.,5.,6.),(-.2,.1,-.15)))):
            current=replace(s,cell=cell)
            if name=='large-winding':current=replace(current,positions=tuple(tuple(x+d for x,d in zip(row,cell.cartesian((i*3,-i*2,i)))) for i,row in enumerate(current.positions)))
            records.append(compare(args,shape+'-'+name,trajectories(current,models,{})))
    base=sample();three=State((7,4,9),(1.,2.,3.),((1.,2.,3.),(2.,3.,4.),(3.,2.,1.)),((.1,.2,.3),(-.1,-.2,-.3),(.2,.1,-.1)),base.cell,step=20);single=State((99,),(2.,),((1.,2.,3.),),((.1,.2,.3),),base.cell,step=20);records.append(compare(args,'changing-counts-and-duplicate-steps',[base,three,single],checkpoint=False))
    contact=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,region_walls=((PlaneRegion(),None),));frames=list(periodic_md(((2.,2.,.5001),),((.01,.02,-.4),),Cell((8.,)*3,periodic=(False,)*3),masses=(1.,),radii=(.5,),angular_velocities=((.1,.2,.3),),potentials=[contact],dt=.0005,steps=10,pressure=True));records.append(compare(args,'growing-mdr-radius',frames,times=[f.step*.0005 for f in frames]))
    q=ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3);frames=list(periodic_md(((2.,2.,2.),(4.,2.,2.)),((.1,0.,0.),(.05,0.,0.)),Cell((8.,)*3),masses=(1.,)*2,charges=(.2,-.2),charge_velocities=(.1,-.1),potentials=[q],dt=.0005,steps=8,pressure=True));records.append(compare(args,'dynamic-charges',frames,times=[f.step*.0005 for f in frames]))
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    s=sample();path=args.out/'deleted-input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[dict(style='heat_drive',rate=.001,every=3)],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)]),indent=2)+'\n');run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));times=[f.step*.001 if f.step<=5 else .005+(f.step-5)*.002 for f in frames];records.append(compare(args,'changing-timestep-protocol',frames,times=times,checkpoint=False));saved=args.out/'protocol.npz';save_checkpoint(saved,frames[7]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[7:]):raise AssertionError('binary export protocol tail count')
    for a,b in zip(after,frames[7:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities)
    records[-1]['exact_restart']=True;result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',converter_sha256=hashlib.sha256(Path(args.converter).read_bytes()).hexdigest(),source_converter_controls=records);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_converter_controls=len(records),exported_frames=sum(r['frames'] for r in records),both_endian_files=2*len(records),exact_continuations=sum(r['exact_restart'] for r in records))),flush=True)


if __name__=='__main__':main()

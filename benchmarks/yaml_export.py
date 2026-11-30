#!/usr/bin/env python3
"""Matched source-schema YAML trajectories, native geometry and exact continuation."""

import argparse
import ast
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import YAMLWriter,ZeroPair,Morse,NoseHoover,IsotropicNPT
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run
from matterweave.protocol import run_protocol
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source
from benchmarks.brownian import continuation
from tests.test_cfg_writer import state,frame_cell
from tests.test_yaml_writer import documents


def source_documents(path):
    # Independent parser of the source's fixed numeric block/flow grammar.
    # It is a benchmark oracle, not a general YAML input API.
    result=[]
    for text in Path(path).read_text().split('---\n')[1:]:
        assert text.endswith('...\n');doc={};section=None
        for line in text[:-4].splitlines():
            stripped=line.strip()
            if stripped.startswith('- keywords:'):doc['thermo']=[{'keywords':[v.strip().strip("'\"") for v in stripped.split('[',1)[1].rsplit(']',1)[0].split(',') if v.strip()]}];continue
            if stripped.startswith('- data:'):doc['thermo'].append({'data':ast.literal_eval(stripped.split(':',1)[1].strip())});continue
            if stripped.startswith('- ['):doc[section].append(ast.literal_eval(stripped[2:]));continue
            key,value=line.split(':',1);value=value.strip()
            if not value:doc[key]=[];section=key
            elif key in ('keywords','boundary'):doc[key]=[v.strip().strip("'\"") for v in value[1:-1].split(',') if v.strip()]
            elif key in ('timestep','natoms'):doc[key]=int(value)
            elif key=='time':doc[key]=float(value)
            else:doc[key]=value
        result.append(doc)
    return result


def matched(args):
    records=[]
    for skew,partial,thermo,metadata,interacting in product((False,True),repeat=5):
        root=args.out/('source-'+str((skew,partial,thermo,metadata,interacting)));root.mkdir(parents=True,exist_ok=True);s=state(skew,partial);s=replace(s,positions=tuple(s.cell.cartesian(f) for f in ((.25,.2,.3),(.6,.3,.4))));write_data(root/'system.data',s,{});columns=('id','type','mass','xu','yu','zu','vx','vy','vz','q','fx','fy','fz');commands=['units lj','atom_style full','boundary p '+('f' if partial else 'p')+' p','read_data system.data','pair_style morse 1.4' if interacting else 'pair_style zero 1','pair_coeff * * .2 1.3 1.1' if interacting else 'pair_coeff * *','fix motion all nve','timestep .001','thermo 1','thermo_style custom step pe ke etotal pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump out all yaml 1 source.yaml '+' '.join(columns),'dump_modify out sort id format float %.17g'+(' time yes units yes' if metadata else '')+(' thermo yes' if thermo else ''),'run 12'];run_source(args,root,commands,10);expected=source_documents(root/'source.yaml');frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[Morse(.2,1.3,1.1,1.4) if interacting else ZeroPair(1.)],dt=.001,steps=12,pressure=True))
        with YAMLWriter(root/'native.yaml',units='lj' if metadata else None) as writer:
            for frame in frames:writer.write(frame,time=frame.step*.001 if metadata else None,potential_energy=frame.potential_energy if thermo else None,pressure=frame.pressure_tensor if thermo else None)
        actual=documents(root/'native.yaml');maximum=np.zeros(4)
        for source,native,frame in zip(expected,actual,frames):
            assert source['creator']=='LAMMPS' and native['creator']=='MatterWeave';assert source['keywords']==native['keywords'];assert source['boundary']==native['boundary'];assert source['natoms']==native['natoms'] and source['timestep']==native['timestep'];maximum[0]=max(maximum[0],float(np.max(abs(np.asarray(source['data'])-native['data']))));maximum[1]=max(maximum[1],max(abs(a-b) for sr,nr in zip(source['box'],native['box']) for a,b in zip(sr,nr)))
            if metadata:assert source['units']==native['units'];maximum[2]=max(maximum[2],abs(source['time']-native['time']))
            if thermo:
                assert source['thermo'][0]==native['thermo'][0];maximum[3]=max(maximum[3],float(np.max(abs(np.asarray(source['thermo'][1]['data'])-native['thermo'][1]['data']))))
            if not interacting:
                with localcontext() as context:
                    context.prec=100
                    for row,x,v in zip(native['data'],s.positions,s.velocities):
                        exact=[float(Decimal(a)+Decimal(frame.step)*Decimal('.001')*Decimal(b)) for a,b in zip(x,v)];np.testing.assert_allclose(row[3:6],exact,rtol=0,atol=3e-14)
        if len(expected)!=13 or len(actual)!=13 or max(maximum)>3e-14:raise AssertionError(('source YAML',root.name,maximum))
        continuation(root/'phase.npz',frames,mid=4);record=dict(case=root.name,source_frames=len(expected),owner_error=float(maximum[0]),box_error=float(maximum[1]),time_error=float(maximum[2]),thermo_error=float(maximum[3]),decimal_ballistic_check=not interacting,nonzero_force_model=interacting,exact_checkpoint=True);print(json.dumps(record),flush=True);records.append(record)
    return records


def native_controls(args):
    records=[]
    for geometry,bath in product(('point','sphere','body'),('nve','nvt','npt')):
        s=state(bath!='npt');extra=dict(radii=(.1,.2),angular_velocities=((.01,.02,.03),)*2) if geometry=='sphere' else dict(semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2) if geometry=='body' else {};options=dict(nvt=NoseHoover(.02,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.02,.001,.3,1.)) if bath=='npt' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[ZeroPair(1.)],dt=.001,steps=8,pressure=True,**extra,**options));root=args.out/('native-'+geometry+'-'+bath);root.mkdir(parents=True,exist_ok=True)
        with YAMLWriter(root/'native.yaml') as writer:
            for frame in frames:writer.write(frame,potential_energy=frame.potential_energy,pressure=frame.pressure_tensor)
        for doc,frame in zip(documents(root/'native.yaml'),frames):
            columns=doc['keywords'];np.testing.assert_array_equal([row[3:6] for row in doc['data']],frame.positions);np.testing.assert_array_equal([row[columns.index('fx'):columns.index('fx')+3] for row in doc['data']],frame.forces)
            if geometry=='body':np.testing.assert_array_equal([row[columns.index('quatw'):columns.index('quatw')+4] for row in doc['data']],frame.quaternions);np.testing.assert_array_equal([row[columns.index('tqx'):columns.index('tqx')+3] for row in doc['data']],frame.torques)
            if geometry=='sphere':np.testing.assert_array_equal([row[columns.index('radius')] for row in doc['data']],frame.radii)
        continuation(root/'phase.npz',frames,mid=3);records.append(dict(case=root.name,frames=len(frames),owner_fields_exact=True,exact_checkpoints=1))
    for body in (False,True):
        root=args.out/('protocol-'+str(body));root.mkdir(parents=True,exist_ok=True);s=state();payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,charges=s.charges,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=1.)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])
        if body:payload.update(semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2)
        path=root/'run.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);path.rename(root/'archived-run.json');frames=list(run_protocol(run,pressure=True))
        with YAMLWriter(root/'native.yaml') as writer:
            for frame in frames:writer.write(frame,potential_energy=frame.potential_energy,pressure=frame.pressure_tensor)
        assert len(documents(root/'native.yaml'))==len(frames)
        for mid in (2,3,4,6):continuation(root/('phase-'+str(mid)+'.npz'),frames,mid=mid,protocol=True)
        records.append(dict(case=root.name,frames=len(frames),duplicate_boundary_preserved=True,original_input_deleted=True,exact_checkpoints=4))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);native=native_controls(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),native_controls=len(native),exact_checkpoints=len(source)+sum(row['exact_checkpoints'] for row in native))),flush=True)


if __name__=='__main__':main()

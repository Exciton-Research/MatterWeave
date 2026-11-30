#!/usr/bin/env python3
"""Recreate source/native YAML streams, import physical fields and delete inputs."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import read_yaml,iter_yaml,write_yaml,ZeroPair
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run
from matterweave.protocol import run_protocol
from benchmarks.yaml_export import matched,native_controls,source_documents
from benchmarks.brownian import continuation
from tests.test_yaml_writer import documents
from tests.test_cfg_writer import state


def independent(path,source=False):
    raw=source_documents(path) if source else documents(path);imported=list(iter_yaml(path));assert len(raw)==len(imported);maximum=0.
    with localcontext() as context:
        context.prec=100
        for doc,data in zip(raw,imported):
            columns=doc['keywords'];rows=doc['data'];lookup={int(row[columns.index('id')]):i for i,row in enumerate(rows)};bounds=[[Decimal(v) for v in row] for row in doc['box']];xy,xz,yz=bounds[3] if len(bounds)==4 else (Decimal(0),)*3;origin=(bounds[0][0]-min(0,xy,xz,xy+xz),bounds[1][0]-min(0,yz),bounds[2][0]);assert data.state.step==doc['timestep'] and len(data.state.ids)==doc['natoms']
            for j,pid in enumerate(data.state.ids):
                row=rows[lookup[pid]];expected=[float(Decimal(row[columns.index(name)])-offset) for name,offset in zip(('xu','yu','zu'),origin)];maximum=max(maximum,float(np.max(abs(np.asarray(data.state.positions[j])-expected))));assert data.state.masses[j]==row[columns.index('mass')]
                for name,values in data.properties.items():assert values[j]==row[columns.index(name)]
                for names,actual,factor in [(('vx','vy','vz'),data.state.velocities,1.),(('shapex','shapey','shapez'),data.state.semiaxes,.5),(('quatw','quati','quatj','quatk'),data.state.quaternions,1.),(('angmomx','angmomy','angmomz'),data.state.angular_momenta,1.),(('omegax','omegay','omegaz'),data.state.angular_velocities,1.)]:
                    if actual is not None:maximum=max(maximum,float(np.max(abs(np.asarray(actual[j])-[factor*row[columns.index(name)] for name in names]))))
            if 'thermo' in doc:assert data.thermo==dict(zip(doc['thermo'][0]['keywords'],doc['thermo'][1]['data']))
    if maximum>4e-14:raise AssertionError(('imported YAML oracle',path,maximum))
    return len(imported),maximum


def imported_controls(args,baseline):
    records=[];selected=[]
    for geometry,index in product(('point','sphere','body'),(0,4)):
        selected.append((args.out/('native-'+geometry+'-nve')/'native.yaml',index,geometry+'-'+str(index),geometry))
    interacting=[args.out/row['case']/'native.yaml' for row in baseline if row['nonzero_force_model']][:2]
    selected += [(path,4,'reference-force-'+str(i),'point') for i,path in enumerate(interacting)]
    for source,index,tag,geometry in selected:
        root=args.out/('import-'+tag);root.mkdir(parents=True,exist_ok=True);target=root/'system.yaml';target.write_bytes(source.read_bytes());data=read_yaml(target,frame=index);s=data.state;extra=dict(radii=s.radii,angular_velocities=s.angular_velocities) if geometry=='sphere' else dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta) if geometry=='body' else {};direct=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[ZeroPair(1.)],dt=.001,steps=8,pressure=True,**extra));continuation(root/'direct-phase.npz',direct,mid=3);payload=dict(version=1,system=dict(file='system.yaml',format='yaml',frame=index),potentials=[dict(style='zero_pair',cutoff=1.)],dt=.001,steps=8);path=root/'run.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);target.rename(root/'archived-system.yaml');path.rename(root/'archived-run.json');s=run.state;extra=dict(radii=s.radii,angular_velocities=s.angular_velocities) if geometry=='sphere' else dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta) if geometry=='body' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True,**extra));continuation(root/'imported-phase.npz',frames,mid=3)
        for a,b in zip(direct,frames):
            for name in ('positions','velocities','forces','charges','radii','angular_velocities','semiaxes','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
            assert a.pressure_tensor==b.pressure_tensor
        if np.any(frames[0].forces):raise AssertionError('YAML stored reference force became a simulation force')
        if tag.startswith('reference-force') and not any(data.properties['fx']):raise AssertionError('reference force fixture must be nonzero')
        records.append(dict(case=root.name,frames=len(frames),selected_source_frame=index,physical_fields_exact=True,reference_forces_not_applied=True,original_inputs_deleted=True,exact_checkpoints=2))
    for body in (False,True):
        root=args.out/('import-protocol-'+str(body));root.mkdir(parents=True,exist_ok=True);s=state();s=replace(s,semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2) if body else s;target=root/'system.yaml';write_yaml(target,[s]);payload=dict(version=1,system=dict(file='system.yaml',format='yaml'),potentials=[dict(style='zero_pair',cutoff=1.)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)]);path=root/'run.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);target.rename(root/'archived-system.yaml');path.rename(root/'archived-run.json');frames=list(run_protocol(run,pressure=True))
        for mid in (2,3,4,6):continuation(root/('phase-'+str(mid)+'.npz'),frames,mid=mid,protocol=True)
        records.append(dict(case=root.name,frames=len(frames),original_inputs_deleted=True,exact_checkpoints=4))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);producer_native=native_controls(args);imports=[]
    for record in source:
        root=args.out/record['case']
        for kind in ('source','native'):
            count,error=independent(root/(kind+'.yaml'),kind=='source');imports.append(dict(case=root.name,producer=kind,imported_snapshots=count,decimal_geometry_and_physical_fields_error=error))
    for record in producer_native:
        count,error=independent(args.out/record['case']/'native.yaml');imports.append(dict(case=record['case'],producer='native',imported_snapshots=count,decimal_geometry_and_physical_fields_error=error))
    native=imported_controls(args,source);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,producer_native=producer_native,imports=imports,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),independently_imported_snapshots=sum(row['imported_snapshots'] for row in imports),native_controls=len(native),exact_checkpoints=len(source)+sum(row['exact_checkpoints'] for row in producer_native)+sum(row['exact_checkpoints'] for row in native))),flush=True)


if __name__=='__main__':main()

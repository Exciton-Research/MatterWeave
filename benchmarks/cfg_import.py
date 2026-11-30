#!/usr/bin/env python3
"""Recreate source CFG trajectories, import snapshots and continue without inputs."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import read_cfg,write_cfg,CFGWriter,ZeroPair
from matterweave.array_md import periodic_md
from matterweave.runfile import read_run
from matterweave.protocol import run_protocol
from benchmarks.cfg_export import matched
from benchmarks.brownian import continuation
from tests.test_cfg_writer import parse,state,frame_cell


BODY=('shapex','shapey','shapez','quatw','quati','quatj','quatk','angmomx','angmomy','angmomz')


def independent(path,unwrap=False):
    scale,matrix,names,owners=parse(path);data=read_cfg(path,unwrap=unwrap,periodic=(True,False,True));error=0.;expected_ids=[int(owner['auxiliary'].get('id',i+1)) for i,owner in enumerate(owners)];order=sorted(range(len(owners)),key=lambda i:expected_ids[i]);assert data.state.ids==tuple(expected_ids[i] for i in order)
    with localcontext() as context:
        context.prec=100
        for index,i in enumerate(order):
            owner=owners[i];fraction=[Decimal(v) for v in owner['fractional']];fraction=[10*v-Decimal('4.5') for v in fraction] if unwrap else fraction;factor=Decimal(1 if unwrap else scale);position=[sum(fraction[a]*Decimal(matrix[a][b])*factor for a in range(3)) for b in range(3)];error=max(error,float(np.max(abs(np.asarray(data.state.positions[index])-list(map(float,position))))));assert data.state.masses[index]==owner['mass']
            for name,values in owner['auxiliary'].items():
                assert data.properties[name][index]==values
    if error>4e-14:raise AssertionError(('independent imported CFG geometry',path,error))
    return data,error


def source_imports(args,source):
    records=[]
    for record in source:
        root=args.out/record['case'];unwrap='True'==record['case'].removeprefix('source-(').split(', ')[1];maximum=0.;count=0
        for kind in ('source','native'):
            for index in range(record['source_frames']):
                _,error=independent(root/(kind+'.'+str(index)+'.cfg'),unwrap);maximum=max(maximum,error);count+=1
        records.append(dict(case=root.name,imported_source_and_native_snapshots=count,decimal_geometry_error=maximum))
    return records


def native_imports(args):
    records=[]
    for body,unwrap in product((False,True),repeat=2):
        root=args.out/('import-native-'+str((body,unwrap)));root.mkdir(parents=True,exist_ok=True);s=state();extra=dict(semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2) if body else {};s=replace(s,**extra);columns=('id','type','vx','vy','vz','q','fx','fy','fz')+(BODY if body else ());cfg=root/'system.cfg'
        with CFGWriter(cfg,unwrap=unwrap,auxiliary=columns) as writer:writer.write(s,forces=((.1,.2,.3),(-.1,-.2,-.3)))
        data,error=independent(cfg,unwrap);s=data.state;original=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[ZeroPair(1.)],dt=.001,steps=8,pressure=True,**(dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta) if body else {})));continuation(root/'direct-phase.npz',original,mid=3)
        payload=dict(version=1,system=dict(file='system.cfg',format='cfg',unwrap=unwrap,periodic=[True,False,True]),potentials=[dict(style='zero_pair',cutoff=1.)],dt=.001,steps=8);path=root/'run.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);cfg.rename(root/'archived-system.cfg');path.rename(root/'archived-run.json');s=run.state;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=run.potentials,dt=run.dt,steps=run.steps,pressure=True,**(dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta) if body else {})));continuation(root/'imported-phase.npz',frames,mid=3)
        for a,b in zip(original,frames):
            for name in ('positions','velocities','forces','charges','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
            assert a.pressure_tensor==b.pressure_tensor
        if np.any(frames[0].forces):raise AssertionError('CFG reference forces were used as simulation forces')
        records.append(dict(case=root.name,decimal_geometry_error=error,frames=len(frames),physical_fields_exact=True,reference_forces_not_applied=True,original_inputs_deleted=True,exact_checkpoints=2))
    for body in (False,True):
        root=args.out/('import-protocol-'+str(body));root.mkdir(parents=True,exist_ok=True);s=state();extra=dict(semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2) if body else {};s=replace(s,**extra);cfg=root/'system.cfg';write_cfg(cfg,[s],unwrap=True,auxiliary=('id','type','vx','vy','vz','q')+(BODY if body else ()));payload=dict(version=1,system=dict(file='system.cfg',format='cfg',unwrap=True,periodic=[True]*3),potentials=[dict(style='zero_pair',cutoff=1.)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)]);path=root/'run.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);cfg.rename(root/'archived-system.cfg');path.rename(root/'archived-run.json');frames=list(run_protocol(run,pressure=True))
        for mid in (2,3,4,6):continuation(root/('phase-'+str(mid)+'.npz'),frames,mid=mid,protocol=True)
        records.append(dict(case=root.name,frames=len(frames),original_inputs_deleted=True,exact_checkpoints=4))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);imports=source_imports(args,source);native=native_imports(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,imports=imports,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),independent_imported_snapshots=sum(row['imported_source_and_native_snapshots'] for row in imports),native_controls=len(native),exact_checkpoints=len(source)+sum(row['exact_checkpoints'] for row in native))),flush=True)


if __name__=='__main__':main()

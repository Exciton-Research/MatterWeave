"""Fixed-atom DCD compression against source bytes and independent fixtures."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import floor
from pathlib import Path
import platform
import shutil
import struct

import numpy as np

from matterweave import Cell,State,DCDWriter,iter_dcd,read_dcd_header
from benchmarks.native_physics import reference
from benchmarks.dcd import decode
from tests.test_mie import system
from tests.test_dcd_fixed import fixture


def independent_decode(path):
    raw=path.read_bytes();endian='<' if raw[:4]==struct.pack('<I',84) else '>';offset=0;records=[]
    while offset<len(raw):
        size=struct.unpack_from(endian+'I',raw,offset)[0];end=offset+4+size
        if raw[offset:offset+4]!=raw[end:end+4]:raise AssertionError('independent fixed-DCD markers')
        records.append(raw[offset+4:end]);offset=end+4
    words=struct.unpack(endian+'9if10i',records[0][4:]);count=struct.unpack(endian+'i',records[2])[0];fixed=words[8];free=tuple(i-1 for i in struct.unpack(endian+str(count-fixed)+'i',records[3])) if fixed else tuple(range(count));index=4 if fixed else 3;previous=None;frames=[]
    for frame in range(words[0]):
        cell=struct.unpack(endian+'6d',records[index]) if words[10] else None;index+=int(bool(words[10]));n=count if not frame else len(free);axes=[struct.unpack(endian+str(n)+'f',r) for r in records[index:index+3]];index+=3
        if not frame:previous=np.array(axes).T.copy()
        else:
            for j,i in enumerate(free):previous[i]=tuple(axis[j] for axis in axes)
        frames.append((previous.copy(),cell))
    if index!=len(records) or offset!=len(raw):raise AssertionError('independent fixed-DCD frame count')
    return words,free,frames


def continuation(root,path,state):
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    input_file=root/'deleted-fixed-input.dcd';shutil.copyfile(path,input_file);source=root/'deleted-run.json';data=dict(version=1,system=dict(format='dcd',file=input_file.name,frame=2,masses=state.masses,types=state.types,periodic=state.cell.periodic),velocities=state.velocities,dt=.0001,potentials=[dict(style='lennard_jones',epsilon=.4,sigma=1.,cutoff=3.)],stages=[dict(name='motion',steps=5),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))]);source.write_text(json.dumps(data,indent=2)+'\n');run=read_run(source);source.unlink();input_file.unlink();frames=list(run_protocol(run,pressure=True));saved=root/'continuation.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[3:]):raise AssertionError('fixed-DCD embedded protocol tail count')
    for a,b in zip(after,frames[3:]):
        for field in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('fixed-DCD embedded pressure tail')
    return dict(frames=len(frames),remaining_frames=len(after),exact_restart=True)


def compare(args,geometry,group,unwrap,interval):
    name=f'{geometry}-{group}-{unwrap}-{interval}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=system();s=replace(s,positions=tuple(tuple(x+d for x,d in zip(row,(8.9,0.,0.))) for row in s.positions),cell=Cell((10.,)*3,(.8,-.4,.6) if geometry!='orthogonal' else (0.,)*3,(True,geometry!='partial',True)));selected=() if group=='none' else s.ids if group=='all' else s.ids[::2];fixed=tuple(s.ids.index(pid) for pid in selected);velocities=tuple((0.,)*3 if i in fixed else row for i,row in enumerate(s.velocities));s=replace(s,velocities=velocities);commands=['pair_style zero 3','pair_coeff * *']
    if selected:commands+=['group frozen id '+' '.join(str(i+1) for i in fixed),'velocity frozen set 0 0 0','fix stop frozen setforce 0 0 0']
    commands += [f'dump binary all dcd {interval} source.dcd','dump_modify binary unwrap '+('yes' if unwrap else 'no')];rows,atoms,cells=reference(root,args.lmp,s,{},commands,.0005,8,record_cells=True);source_header,source_frames=decode(root/'source.dcd');steps=tuple(range(0,9,interval));source_states=[State(tuple(range(1,len(s.ids)+1)),s.masses,tuple(map(tuple,a[:,1:4])),tuple(map(tuple,a[:,4:7])),cell,step=step,types=s.types) for step,a,cell in zip(steps,atoms[::interval],cells[::interval])];native_records=[];continuations=[]
    for endian in ('little','big'):
        path=root/('native-'+endian+'.dcd');path.unlink(missing_ok=True)
        with DCDWriter(path,dt=.0005,interval=interval,unwrap=unwrap,endian=endian,fixed_ids=tuple(i+1 for i in fixed)) as writer:
            for state in source_states:writer.write(state)
        h=read_dcd_header(path);words,free,decoded=independent_decode(path);loaded=list(iter_dcd(path,template=source_states[0]));max_cell=0.
        if h.fixed_atom_count!=len(fixed) or words[0]!=len(source_frames):raise AssertionError('fixed-DCD header metadata')
        for step,written,imported,source in zip(steps,decoded,loaded,source_frames):
            expected=np.asarray(s.positions)+step*.0005*np.asarray(s.velocities)
            if not unwrap:expected=np.array([s.cell.cartesian(tuple(x-floor(x) if periodic else x for x,periodic in zip(s.cell.fractional(row),s.cell.periodic))) for row in expected])
            np.testing.assert_array_equal(written[0],source['positions']);np.testing.assert_array_equal(imported.state.positions,source['positions']);np.testing.assert_array_equal(source['positions'],expected.astype(np.float32).astype(float));max_cell=max(max_cell,float(np.max(abs(np.asarray(written[1])-source['cell']))))
        if max_cell>2e-14:raise AssertionError('fixed-DCD unit-cell metadata')
        native_records.append(dict(endian=endian,fixed_atom_count=h.fixed_atom_count,free_atom_indices=h.free_atom_indices,bytes=path.stat().st_size,max_coordinate_difference=0.,max_cell_record_difference=max_cell))
        if group=='subset' and unwrap and interval==1:continuations.append(continuation(root,path,s))
    result=dict(case=name,frames=len(source_frames),native_files=native_records,source_bytes=(root/'source.dcd').stat().st_size,native_continuations=continuations);(root/'comparison.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);return result


def independent(args):
    records=[]
    for endian,cell,free in product(('<','>'),(True,False),((2,0),())):
        name=f'independent-{endian=="<"}-{cell}-{len(free)}';path=args.out/(name+'.dcd');path.write_bytes(fixture(endian,cell,free));loaded=list(iter_dcd(path,masses=1.));words,indices,decoded=independent_decode(path)
        for i,(actual,(positions,geometry)) in enumerate(zip(loaded,decoded)):
            expected=tuple(tuple(j+k*.25+(i if j in free else 0) for k in range(3)) for j in range(4));np.testing.assert_array_equal(actual.state.positions,expected);np.testing.assert_array_equal(positions,expected)
        records.append(dict(case=name,frames=len(loaded),fixed_atom_count=4-len(free),free_atom_indices=indices,max_coordinate_difference=0.))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[compare(args,*values) for values in product(('orthogonal','skew','partial'),('none','subset','all'),(True,False),(1,2,4))];checks=independent(args);result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',fixed_record_reference='https://www.ks.uiuc.edu/Research/vmd/plugins/doxygen/dcdplugin_8c-source.html',source_controls=records,independent=checks);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(r['frames'] for r in records),native_files=sum(len(r['native_files']) for r in records),independent=len(checks),exact_continuations=sum(len(r['native_continuations']) for r in records))),flush=True)


if __name__=='__main__':main()

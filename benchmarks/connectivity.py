"""Cluster, fragment and aggregate IDs against source and independent traversals."""

import argparse
from dataclasses import replace
from itertools import product,combinations
import json
from pathlib import Path
import platform
import random
import subprocess

import numpy as np

from matterweave import Cell,State,SpecialBonds,cluster_ids,fragment_ids,aggregate_ids
from tests.test_connectivity import system,traversal


def write_data(path,s,bonds):
    rows=['Connectivity control','',f'{len(s.ids)} atoms',f'{len(bonds)} bonds','1 atom types','1 bond types']
    rows += [f'0 {length:.17g} {axis}lo {axis}hi' for axis,length in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):rows+=[' '.join(map(str,s.cell.tilts))+' xy xz yz']
    rows+=['','Masses','','1 1','','Atoms # full','']+[' '.join(map(str,(pid,1,1,0.,*position))) for pid,position in zip(s.ids,s.positions)]
    if bonds:rows+=['','Bonds','']+[' '.join(map(str,(i+1,1,*edge))) for i,edge in enumerate(bonds)]
    path.write_text('\n'.join(rows)+'\n')


def observables(s,cutoff,bonds,ids=None,special=None,images=False):
    return (cluster_ids(s,cutoff,ids=ids,special_bonds=special,images=images),fragment_ids(s,bonds,ids=ids),fragment_ids(s,bonds,ids=ids,single=True),aggregate_ids(s,cutoff,bonds,ids=ids,special_bonds=special,images=images))


def compare(args,label,s,cutoff,bonds,weights='all',restricted=False,images=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s,bonds);ids=s.ids[::2] if restricted else None;lj=(0.,)*3 if weights in ('excluded','coulomb') else (.2,.4,.6) if weights=='fractional' else (1.,)*3;coul=(.7,.8,.9) if weights=='coulomb' else (0.,)*3 if weights!='all' else (1.,)*3;special=SpecialBonds(bonds,lj=lj,coul=coul) if weights!='all' else None
    lines=['units lj','atom_style full','boundary p p p','read_data system.data',f'pair_style zero {cutoff}','pair_coeff * *','bond_style harmonic','bond_coeff 1 0 1',f'neighbor {cutoff*.1:.17g} nsq','special_bonds lj '+' '.join(map(str,lj))+' coul '+' '.join(map(str,coul))]
    lines+=['group centers id '+' '.join(map(str,ids))] if restricted else ['group centers union all']
    lines += [f'compute cc centers cluster/atom {cutoff}','compute ff centers fragment/atom single no','compute fs centers fragment/atom single yes',f'compute aa centers aggregate/atom {cutoff}','dump output all custom 1 dump id c_cc c_ff c_fs c_aa','dump_modify output sort id format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(lines)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    frames=[];lines=(root/'dump').read_text().splitlines()
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([list(map(float,row.split())) for row in lines[i+1:i+1+len(s.ids)]]))
    native=observables(s,cutoff,bonds,ids,special,images);by_id={pid:tuple(0 if row[index] is None else row[index] for row in native) for index,pid in enumerate(s.ids)}
    for frame in frames:
        for row in frame:
            if tuple(map(int,row[1:]))!=by_id[int(row[0])]:raise AssertionError((label,int(row[0]),row[1:],by_id[int(row[0])]))
    (root/'native.json').write_text(json.dumps(dict(ids=tuple(s.ids),cluster=native[0],fragment=native[1],fragment_single=native[2],aggregate=native[3]),indent=2)+'\n');record=dict(case=label,frames=len(frames),atoms=len(s.ids),complete_images=images,exact_labels=True);print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=system();rng=random.Random(91);possible=list(combinations(s.ids,2))
    for index in range(40):
        edges=tuple(edge for edge in possible if rng.random()<.2);selected=tuple(pid for pid in s.ids if rng.random()<.7);expected=traversal(s.ids,edges,selected);actual=fragment_ids(s,edges,ids=selected,single=True)
        if actual!=expected:raise AssertionError('independent fragment traversal')
        bonded={pid for row in edges for pid in row};expected=tuple(value if pid in bonded else None for pid,value in zip(s.ids,expected))
        if fragment_ids(s,edges,ids=selected)!=expected:raise AssertionError('independent singleton suppression')
        records.append(dict(graph=index,bonds=edges,selected=selected,labels=actual))
    for scale in (1e-200,1e200):
        t=replace(s,cell=None,positions=tuple(tuple(v*scale for v in row) for row in s.positions));actual=cluster_ids(t,.8*scale)
        if actual!=cluster_ids(s,.8):raise AssertionError('component length-unit covariance')
        records.append(dict(scale=scale,labels=actual))
    t=replace(s,ids=(0,2**60+3,2**60+7,2**60+11,2**60+13,2**60+17,2**60+19));edges=((t.ids[1],t.ids[2]),(t.ids[2],t.ids[3]));actual=fragment_ids(t,edges)
    if actual[1:4]!=(t.ids[1],)*3:raise AssertionError('exact wide integer component IDs')
    records.append(dict(case='exact-wide-ids',labels=actual))
    count=10000;t=State(tuple(range(count,0,-1)),(1.,)*count,tuple((float(i),0.,0.) for i in range(count)),((0.,)*3,)*count);actual=fragment_ids(t,tuple(zip(t.ids[:-1],t.ids[1:])))
    if actual!=(1,)*count:raise AssertionError('long nonrecursive graph traversal')
    records.append(dict(case='long-chain',atoms=count,exact_labels=True));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),velocities=((.01,.02,.03),)*7);p=NMPair(epsilon=.01);bonds=((41,83),(97,131));records=[]
    def analyze(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return observables(current,.8,bonds)
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*7)),('body',dict(semiaxes=((.2,.3,.4),)*7,angular_momenta=((.01,.02,.03),)*7))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.00001,steps=8,pressure=True,**params,**controls));label='ensemble-'+geometry+'-'+bath;saved=args.out/(label+'.npz');continuation(saved,frames);expected=[analyze(f) for f in frames];actual=[analyze(f) for f in restart(saved,steps=4,pressure=True)]
            if actual!=expected[4:]:raise AssertionError('connectivity after exact continuation')
            (args.out/(label+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=label,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    topologies=((),((29,17),(17,41),(83,97),(97,131)),((41,83),(97,131)),((29,131),(17,97),(41,109)))
    for index,weights,restricted,cutoff,tilted in product(range(4),('all','excluded','fractional','coulomb'),(False,True),(.8,1.6),(False,True)):
        s=system();s=replace(s,cell=Cell(s.cell.lengths,(.3,-.2,.4) if tilted else (0.,)*3));records.append(compare(args,f'graph-{index}-{weights}-{restricted}-cut-{cutoff}-tilt-{tilted}',s,cutoff,topologies[index],weights,restricted))
    for cutoff,tilted in product((.3,1.8),(False,True)):
        s=State((11,7,19),(1.,)*3,((.1,.2,.3),(1.9,.2,.3),(1.,1.,1.)),((0.,)*3,)*3,Cell((2.,)*3,(.2,-.1,.3) if tilted else (0.,)*3));records.append(compare(args,f'periodic-{cutoff}-{tilted}',s,cutoff,((11,19),),images=cutoff>1.))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(row['frames'] for row in records))),flush=True)


if __name__=='__main__':main()

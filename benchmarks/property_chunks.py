"""Type/molecule/property chunk labels and explicit compression-limit audits."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import (Cell,BlockRegion,MovingRegion,OpenRegion,property_chunks,
    chunk_kinetics)
from benchmarks.boolean_regions import source_regions
from benchmarks.chunk_correlations import source_rows
from benchmarks.velocity_initialization import binary_system


PATTERNS=((1,1,2,3),(10,10,20,30),(1.9,1.1,3.7,2.4))
CONFIGS=(('type',None,None),('type',None,5))+tuple(('values',row,None) for row in PATTERNS)+tuple(('molecule',row,None) for row in PATTERNS[:2])
REGIONS=(None,BlockRegion((2.,4.,2.,3.,1.,4.)),MovingRegion(BlockRegion((2.,4.,2.,3.,1.,4.)),displacement=('.125*s',0.,0.)))


def write_data(path,s,molecules,type_count,dimension):
    declared=max(s.types) if type_count is None else type_count;lines=['Property chunk control','',f'{len(s.ids)} atoms',f'{declared} atom types',''];lines += [f'{-.5 if dimension==2 and axis=="z" else 0.} {.5 if dimension==2 and axis=="z" else length:.17g} {axis}lo {axis}hi' for axis,length in zip('xyz',s.cell.lengths)]
    if any(s.cell.tilts):lines += [' '.join(format(v,'.17g') for v in s.cell.tilts)+' xy xz yz']
    lines += ['','Masses','']+[f'{label} 1' for label in range(1,declared+1)]+['','Atoms # full','']
    for i,(label,charge,position) in enumerate(zip(s.types,s.charges,s.positions),1):lines.append(' '.join(map(str,(i,molecules[i-1] if molecules is not None else 1,label,charge,*position))))
    lines += ['','Velocities','']+[' '.join(map(str,(i,*velocity))) for i,velocity in enumerate(s.velocities,1)];path.write_text('\n'.join(lines)+'\n')


def compare(args,name,s,style,values=None,*,type_count=None,compress=False,limit=None,limit_mode='max',limit_order='after',discard='yes',ids=None,region=None,moving=False,dimension=3,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s,values if style=='molecule' else None,type_count,dimension);options=dict(style=style,type_count=type_count,compress=compress,limit=limit,limit_mode=limit_mode,limit_order=limit_order,discard=discard,ids=ids,region=region);chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style full','boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if region is not None:commands += source_regions(region,dual=False)
    if style=='values':commands += ['variable labels atom '+'+'.join(f'({float(value):.17g})*(id=={i})' for i,value in enumerate(values,1))]
    spec='v_labels' if style=='values' else style;cap='' if not limit else f' limit {limit} {limit_mode}';compression=' compress '+('yes' if compress else 'no');extra=(cap+compression if limit_order=='before' else compression+cap)+f' discard {discard}'+(' region container' if region is not None else '');commands += ['compute assignment selected chunk/atom '+spec+extra,'thermo_style custom step c_assignment','thermo_modify norm no format float %.17g','thermo 1','dump samples all custom 1 owners.dump id c_assignment','dump_modify samples sort id format float %.17g','run '+('4' if moving else '1')];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((name,(completed.stdout+completed.stderr)[-2500:]))
    rows=source_rows(completed.stdout,2);lines=(root/'owners.dump').read_text().splitlines();assigned=[]
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):assigned.append(tuple(int(row.split()[1]) for row in lines[i+1:i+1+len(s.ids)]))
    if len(rows)!=(5 if moving else 2) or len(assigned)!=len(rows):raise AssertionError('source property chunk frame count')
    native=[]
    for row,assignment in zip(rows,assigned):
        result=property_chunks(s,values,step=int(row[0]),**options);native.append(asdict(result))
        if audit:
            expected=(1,2,3,4) if audit=='nonpositive' else (1,2,2,3) if audit=='molecule-zero' else (1,1,2,3) if audit.startswith('limit-') else (1,)*4 if audit=='large-integer' else property_chunks(s,values,**dict(options,region=None)).assignments
            if assignment!=expected:raise AssertionError((name,'source audit labels',assignment,expected))
            if audit=='nonpositive' and result.assignments!=(0,0,1,2):raise AssertionError('documented nonpositive numeric label exclusion')
            if audit=='molecule-zero' and result.assignments!=(0,1,1,2):raise AssertionError('documented zero molecule exclusion')
            if audit.startswith('limit-') and (assignment[-1]<=row[1] or result.assignments!=((0,)*4 if limit_order=='before' else (1,1,2,0))):raise AssertionError('source compressed labels exceed its declared chunk count')
            if audit=='large-integer' and result.assignments!=(1,1,2,2):raise AssertionError('native retains exact supplied integer labels')
            if audit=='open' and assignment==result.assignments:raise AssertionError('open-region membership must differ')
        else:
            if assignment!=result.assignments or row[1]!=len(result.labels):raise AssertionError((name,assignment,row[1],result))
            counts=tuple(assignment.count(label) for label in result.labels)
            if counts!=result.counts:raise AssertionError('counts from source owner labels')
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(dict(chunk_counts=rows,assignments=assigned),indent=2)+'\n');record=dict(case=name,frames=len(rows))
    if audit:record['reason']=audit
    else:record.update(exact_assignments=True,exact_counts=True)
    print(json.dumps(record),flush=True);return record


def independent():
    from tests.test_property_chunks import fixture
    s=fixture();records=[];values=(10,10,20,30)
    for order,discard,limit,mode in product(('before','after'),('yes','no'),(2,15,40),('max','exact')):
        allowed=tuple(v if order=='after' or v<=limit else 0 if discard=='yes' else limit for v in values);originals=sorted(set(allowed)-{0});count=limit if mode=='exact' else min(len(originals),limit);kept=originals[:count];mapping={v:i+1 for i,v in enumerate(kept)};expected=tuple(mapping.get(v,count if v and discard=='no' else 0) for v in allowed);r=property_chunks(s,values,compress=True,limit=limit,limit_mode=mode,limit_order=order,discard=discard)
        if r.assignments!=expected or r.original_labels!=tuple(kept)+(None,)*max(0,count-len(kept)):raise AssertionError('independent original/compressed limit domains')
        records.append(dict(case='closed-limit-domain',order=order,discard=discard,limit=limit,mode=mode,exact=True))
    for first in (2**31+1,2**53+1,2**60+1):
        r=property_chunks(s,(first,first,first+1,first+1),style='molecule',compress=True)
        if r.original_labels!=(first,first+1) or r.assignments!=(1,1,2,2):raise AssertionError('independent exact sparse integer labels')
        records.append(dict(case='exact-integer-identities',first=first,exact=True))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[];region=MovingRegion(BlockRegion((2.,3.1,0.,8.,0.,8.)),displacement=('.125*s',0.,0.))
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step);results=[]
        for style,compress,reg in product(('type','values','molecule'),(False,True),(None,region)):
            values=None if style=='type' else tuple(abs(x)*3 for x,y,z in current.positions) if style=='values' else (10,10,20,30);r=property_chunks(current,values,style=style,compress=compress,region=reg);results.append(dict(labels=asdict(r),kinetics=asdict(chunk_kinetics(current,r.assignments,chunks=r.labels))))
        return results
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(frame) for frame in frames]
            if [observe(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('property chunks and consuming kinetics after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=replace(binary_system(),masses=(1.,)*4,types=(1,3,1,3));records=[];audits=[]
    for number,geometry,group,reg,compress,discard in product(range(len(CONFIGS)),('orthogonal','skew','unwrapped'),('all','half','empty'),range(3),(False,True),('yes','no')):
        style,values,declared=CONFIGS[number];s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        records.append(compare(args,f'config{number}-{geometry}-{group}-region{reg}-{compress}-{discard}',s,style,values,type_count=declared,compress=compress,discard=discard,ids=None if group=='all' else s.ids[::2] if group=='half' else (),region=REGIONS[reg],moving=reg==2))
    orthogonal=replace(base,cell=Cell(base.cell.lengths));configs=(CONFIGS[0],*CONFIGS[2:])
    for number,group,reg,compress,cap,discard in product(range(len(configs)),('all','half','empty'),range(2),(False,True),range(4),('yes','no')):
        style,values,declared=configs[number];limit,mode,order=((4,'max','after'),(4,'exact','after'),(40,'max','before'),(40,'exact','before'))[cap] if compress else ((2,'max','after'),(5,'exact','after'),(40,'max','before'),(40,'exact','before'))[cap];records.append(compare(args,f'limit-config{number}-{group}-region{reg}-{compress}-{cap}-{discard}',orthogonal,style,values,type_count=declared,compress=compress,limit=limit,limit_mode=mode,limit_order=order,discard=discard,ids=None if group=='all' else base.ids[::2] if group=='half' else (),region=REGIONS[reg]))
    planar=replace(orthogonal,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.)))
    for number,group,compress,discard in product(range(len(configs)),('all','half','empty'),(False,True),('yes','no')):
        style,values,declared=configs[number];records.append(compare(args,f'planar-config{number}-{group}-{compress}-{discard}',planar,style,values,type_count=declared,compress=compress,discard=discard,ids=None if group=='all' else base.ids[::2] if group=='half' else (),dimension=2))
    audits.append(compare(args,'audit-nonpositive-promotion',orthogonal,'values',(-1.9,.9,1.9,2.9),compress=True,audit='nonpositive'));audits.append(compare(args,'audit-molecule-zero-promotion',orthogonal,'molecule',(0,5,5,9),compress=True,audit='molecule-zero'))
    for order in ('before','after'):audits.append(compare(args,'audit-limit-'+order,orthogonal,'values',(10,10,20,30),compress=True,limit=2,limit_order=order,audit='limit-'+order))
    first=2**60+1;audits.append(compare(args,'audit-large-integer-identities',orthogonal,'values',(first,first,first+1,first+1),compress=True,audit='large-integer'));audits.append(compare(args,'audit-open-membership',orthogonal,'values',PATTERNS[0],compress=True,region=OpenRegion(REGIONS[1],(1,2)),audit='open'));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

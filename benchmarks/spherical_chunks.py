"""Spherical shell source controls, stable-distance audits and exact continuation."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,State,spherical_chunks,chunk_kinetics
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.chunk_correlations import source_rows


def compare(args,name,s,center,radii,bins=4,*,units='box',lattice=None,periodic=False,dimension=3,discard='mixed',compress=False,ids=None,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);lines=(root/'system.data').read_text().splitlines()
    if not any(s.cell.tilts):lines=[line for line in lines if not line.endswith('xy xz yz')]
    if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
    (root/'system.data').write_text('\n'.join(lines)+'\n');options=dict(units=units,lattice=lattice,periodic=periodic,dimension=dimension,discard=discard,compress=compress,ids=ids);native=spherical_chunks(s,center,radii,bins,**options);chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if lattice is not None:commands += ['lattice '+('sq' if dimension==2 else 'sc')+' 1 spacing '+' '.join(map(str,lattice))]
    columns=['count','id' if compress else 'coord1'];fields=[f'c_properties[{j}][{k}]' for j in range(1,len(native.labels)+1) for k in (1,2)];commands += ['compute assignment selected chunk/atom bin/sphere '+' '.join(map(str,(*center,*radii,bins)))+f' units {units} pbc '+('yes' if periodic else 'no')+f' discard {discard} compress '+('yes' if compress else 'no'),'compute properties all property/chunk assignment '+' '.join(columns),'thermo_style custom step c_assignment '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','dump samples all custom 1 owners.dump id c_assignment','dump_modify samples sort id format float %.17g','run 2'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((name,(completed.stdout+completed.stderr)[-2500:]))
    rows=source_rows(completed.stdout,2+len(fields));lines=(root/'owners.dump').read_text().splitlines();assigned=[]
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):assigned.append(tuple(int(row.split()[1]) for row in lines[i+1:i+1+len(s.ids)]))
    if len(rows)!=3 or len(assigned)!=3:raise AssertionError('source spherical frame count')
    if audit=='compressed-setup':
        if assigned[0]!=(0,0,1,0) or native.assignments!=(2,0,1,0) or assigned[1:]!=[native.assignments]*2:raise AssertionError('source compressed spherical setup uses compressed count while assigning original bins')
    properties=tuple(v for count,original,coordinate in zip(native.counts,native.original_labels,native.coordinates) for v in (count,original if compress else coordinate[0]));error=0.
    for row,assignment in zip(rows[1:],assigned[1:]):
        if audit and audit!='compressed-setup':
            expected=(4,2) if audit=='tilted-distance' else (1,1)
            if assignment!=expected or native.assignments!=((1,2) if audit=='tilted-distance' else (2,4)):raise AssertionError(('source shell geometry/range prediction',name,assignment,native))
        else:
            if assignment!=native.assignments or row[1]!=len(native.labels):raise AssertionError((name,assignment,native))
            if properties:error=max(error,float(np.max(abs(np.array(row[2:])-properties)/np.maximum(1.,abs(np.array(properties))))))
    if not np.isfinite(error) or error>3e-15:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');(root/'source.json').write_text(json.dumps(dict(properties=rows,assignments=assigned,columns=columns),indent=2)+'\n');record=dict(case=name,frames=2,raw_frames=len(rows))
    if audit:record['reason']=audit
    else:record.update(exact_assignments=True,max_scaled_metadata_error=error)
    print(json.dumps(record),flush=True);return record


def independent():
    from tests.test_spherical_chunks import fixture
    records=[];s=fixture()
    for discard,compress,ids in product(('yes','no','mixed'),(False,True),(None,(2,4),())):
        r=spherical_chunks(s,(0.,)*3,(1.,5.),4,discard=discard,compress=compress,ids=ids);expected=(0,1,2,3,4,0) if discard=='yes' else (1,1,2,3,4,4);chosen=set(s.ids if ids is None else ids);expected=tuple(v if pid in chosen else 0 for pid,v in zip(s.ids,expected));originals=sorted(set(expected)-{0}) if compress else range(1,5);mapping={old:i+1 for i,old in enumerate(originals)};expected=tuple(mapping.get(v,0) for v in expected)
        if r.assignments!=expected:raise AssertionError('closed shell boundaries and independent compression')
        records.append(dict(case='closed-axis-shells',discard=discard,compress=compress,ids=ids,exact=True))
    for scale in (1e-200,1.,1e200):
        s=State((0,1),(1.,)*2,((.5*scale,0.,0.),(1.5*scale,0.,0.)),((0.,)*3,)*2);r=spherical_chunks(s,(0.,)*3,(0.,2*scale),4)
        if r.assignments!=(2,4):raise AssertionError('closed shell labels across length scales')
        records.append(dict(case='closed-unit-range',scale=scale,exact=True))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));values=[]
        for periodic,compress in product((False,True),(False,True)):
            result=spherical_chunks(current,(.375,.375,.25),(.03125,.375),4,units='reduced',periodic=periodic,compress=compress);values.append(dict(shells=asdict(result),kinetics=asdict(chunk_kinetics(current,result.assignments,chunks=result.labels))))
        return values
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(frame) for frame in frames]
            if [observe(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('spherical labels and consuming kinetics after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[]
    for shape,geometry,group,compress,discard,periodic in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),(False,True),('yes','no','mixed'),(False,True)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);records.append(compare(args,f'{shape}-{geometry}-{group}-{compress}-{discard}-{periodic}',s,(.375,.375,.25),(.03125,.375),units='reduced',compress=compress,discard=discard,periodic=periodic,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    orthogonal=replace(base,cell=Cell(base.cell.lengths))
    for units,group,compress,discard,periodic in product(('box','lattice'),('all','half','empty'),(False,True),('yes','no','mixed'),(False,True)):records.append(compare(args,f'units-{units}-{group}-{compress}-{discard}-{periodic}',orthogonal,(3.,3.,2.) if units=='box' else (1.5,1.,.5),(.25,3.) if units=='box' else (.125,1.5),units=units,lattice=None if units=='box' else (2.,3.,4.),compress=compress,discard=discard,periodic=periodic,ids=None if group=='all' else base.ids[::2] if group=='half' else ()))
    edge=replace(orthogonal,positions=((.1,.2,.3),(7.9,.2,.3),(.1,7.8,.3),(.1,.2,7.7)))
    for group,compress,discard,periodic in product(('all','half','empty'),(False,True),('yes','no','mixed'),(False,True)):records.append(compare(args,f'edge-{group}-{compress}-{discard}-{periodic}',edge,(.1,.2,.3),(.25,3.),compress=compress,discard=discard,periodic=periodic,ids=None if group=='all' else edge.ids[::2] if group=='half' else ()))
    planar=replace(orthogonal,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.)))
    for shape,group,compress,discard,periodic in product(('point','sphere','body','mixed'),('all','half','empty'),(False,True),('yes','no','mixed'),(False,True)):records.append(compare(args,f'planar-{shape}-{group}-{compress}-{discard}-{periodic}',shaped(planar,shape),(3.,3.,0.),(.25,3.),compress=compress,discard=discard,periodic=periodic,dimension=2,ids=None if group=='all' else base.ids[::2] if group=='half' else ()))
    for scale in (1e-200,1e200):
        s=State((0,1),(1.,)*2,((.5*scale,0.,0.),(1.5*scale,0.,0.)),((0.,)*3,)*2,Cell((4*scale,8.,8.),periodic=(False,)*3));audits.append(compare(args,'audit-norm-'+str(scale),s,(0.,)*3,(0.,2*scale),audit='squared-norm-range'))
    s=State((0,1),(1.,)*2,((3.95,7.9,0.),(1.,1.,0.)),((0.,)*3,)*2,Cell((8.,)*3,(4.,0.,0.)));audits.append(compare(args,'audit-tilted-periodic-distance',s,(0.,)*3,(0.,.5),units='reduced',periodic=True,audit='tilted-distance'));audits.append(compare(args,'audit-compressed-setup',base,(.375,.375,.25),(.03125,.375),units='reduced',compress=True,discard='yes',ids=base.ids[::2],audit='compressed-setup'));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

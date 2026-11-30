"""Cylinder radial/axial labels, source conventions and exact continuation."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,State,BlockRegion,cylindrical_chunks,chunk_kinetics
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.boolean_regions import source_regions
from benchmarks.chunk_correlations import source_rows


def compare(args,name,s,axial,center,radii,bins=4,*,units='reduced',lattice=None,bounds=None,radial_images='none',dimension=3,discard='mixed',compress=False,ids=None,region=None,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);lines=(root/'system.data').read_text().splitlines()
    if not any(s.cell.tilts):lines=[line for line in lines if not line.endswith('xy xz yz')]
    if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
    (root/'system.data').write_text('\n'.join(lines)+'\n');native=cylindrical_chunks(s,axial,center,radii,bins,units=units,lattice=lattice,bounds=bounds,radial_images=radial_images,dimension=dimension,discard=discard,compress=compress,ids=ids,region=region);chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj','dimension 3','atom_style '+style,'boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if lattice is not None:commands += ['lattice sc 1 spacing '+' '.join(map(str,lattice))]
    if region is not None:commands += source_regions(region,dual=False)
    extent=''
    for axis,ends in ({} if bounds is None else bounds).items():extent+=' bound '+axis+' '+' '.join(str(value) if value is not None else symbol for value,symbol in zip(ends,('lower','upper')))
    columns=['count','id'] if compress else ['count','coord1','coord2'];fields=[f'c_properties[{j}][{k}]' for j in range(1,len(native.labels)+1) for k in range(1,len(columns)+1)];commands += ['compute assignment selected chunk/atom bin/cylinder '+' '.join(map(str,(*axial,*center,*radii,bins)))+f' units {units} pbc '+('yes' if radial_images=='cartesian' else 'no')+f' discard {discard} compress '+('yes' if compress else 'no')+extent+(' region container' if region is not None else ''),'compute properties all property/chunk assignment '+' '.join(columns),'thermo_style custom step c_assignment '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','dump samples all custom 1 owners.dump id c_assignment','dump_modify samples sort id format float %.17g','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((name,(completed.stdout+completed.stderr)[-2500:]))
    rows=source_rows(completed.stdout,2+len(fields));lines=(root/'owners.dump').read_text().splitlines();assigned=[]
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):assigned.append(tuple(int(row.split()[1]) for row in lines[i+1:i+1+len(s.ids)]))
    if len(rows)!=2 or len(assigned)!=2:raise AssertionError('source cylindrical frame count')
    properties=tuple(v for count,original,coordinate in zip(native.counts,native.original_labels,native.coordinates) for v in ((count,original) if compress else (count,*coordinate)));error=0.
    for row,assignment in zip(rows,assigned):
        if audit:
            expected=(1,1) if audit=='squared-norm-range' else (3,1) if audit=='primary-geometry' else (14,)*4
            closed=(3,7) if audit=='squared-norm-range' else (7,1) if audit=='primary-geometry' else (6,6,2,10)
            if assignment!=expected or native.assignments!=closed:raise AssertionError((name,'source/native cylinder audit prediction',assignment,native))
        else:
            if assignment!=native.assignments or row[1]!=len(native.labels):raise AssertionError((name,assignment,native))
            if properties:error=max(error,float(np.max(abs(np.array(row[2:])-properties)/np.maximum(1.,abs(np.array(properties))))))
    if not np.isfinite(error) or error>4e-15:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');(root/'source.json').write_text(json.dumps(dict(properties=rows,assignments=assigned,columns=columns),indent=2)+'\n');record=dict(case=name,frames=len(rows),source_dimension=3,native_dimension=dimension)
    if audit:record['reason']=audit
    else:record.update(exact_assignments=True,max_scaled_metadata_error=error)
    print(json.dumps(record),flush=True);return record


def independent():
    from tests.test_cylindrical_chunks import fixture
    base=fixture();records=[]
    for axis,discard,compress,ids in product('xyz',('yes','no','mixed'),(False,True),(None,(0,3),())):
        s=replace(base,positions=tuple((z,x,y) if axis=='x' else (x,z,y) if axis=='y' else (x,y,z) for x,y,z in base.positions));r=cylindrical_chunks(s,(axis,'lower',.5),(0.,0.),(0.,.5),2,discard=discard,compress=compress,ids=ids);chosen=set(s.ids if ids is None else ids);expected=tuple(i+1 if pid in chosen else 0 for i,pid in enumerate(s.ids));originals=sorted(set(expected)-{0}) if compress else range(1,5);mapping={old:i+1 for i,old in enumerate(originals)};expected=tuple(mapping.get(v,0) for v in expected)
        if r.assignments!=expected or sum(r.counts)!=len(chosen):raise AssertionError('closed radial/axial Cartesian grid')
        records.append(dict(case='closed-cylinder-grid',axis=axis,discard=discard,compress=compress,ids=ids,exact=True))
    for scale in (1e-200,1e200):
        s=State((0,1),(1.,)*2,((.5*scale,0.,2.),(1.5*scale,0.,2.)),((0.,)*3,)*2,Cell((4*scale,8.,8.),periodic=(False,)*3));r=cylindrical_chunks(s,('z','lower',4.),(0.,0.),(0.,2*scale),4,units='box')
        if r.assignments!=(3,7):raise AssertionError('closed cylinder distance across length units')
        records.append(dict(case='closed-unit-range',scale=scale,exact=True))
    return records


def restriction_audits(args):
    records=[];base=replace(binary_system(),cell=Cell((8.,)*3),types=(1,2,3,4))
    for name in ('radius-limit','planar-restriction'):
        root=args.out/('audit-'+name);root.mkdir(parents=True,exist_ok=True);observations=[]
        if name=='radius-limit':
            try:cylindrical_chunks(base,('z','lower',.5),(.375,.375),(0.,.625),4,radial_images='cartesian')
            except ValueError as exc:reason=str(exc)
            else:raise AssertionError('native cylinder must check its actual periodic radius')
            cases=tuple((3,'z',i) for i in range(4))
        else:cases=tuple((2,axis,0) for axis in 'xyz');reason='native supports a planar z-axis cylinder; pinned source contradicts its own 2d axis checks'
        for dimension,axis,trial in cases:
            path=root/(axis+'-'+str(trial));path.mkdir(exist_ok=True);s=base if dimension==3 else replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.)));write_data(path/'system.data',s);lines=[line for line in (path/'system.data').read_text().splitlines() if not line.endswith('xy xz yz')]
            if dimension==2:lines=[line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines]
            (path/'system.data').write_text('\n'.join(lines)+'\n');commands=['units lj',f'dimension {dimension}','atom_style atomic','boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .1 nsq',f'compute bins all chunk/atom bin/cylinder {axis} lower .5 '+('.375 .375 0 .625 4 units reduced pbc yes' if dimension==3 else '3 3 .25 3 4 units box'),'thermo_style custom step c_bins','thermo 1','dump owners all custom 1 owners.dump id c_bins','run 1'];(path/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=path,capture_output=True,text=True,timeout=45);screen=completed.stdout+completed.stderr;(path/'screen.txt').write_text(screen)
            if dimension==3:
                if completed.returncode:raise AssertionError('source oversized-radius acceptance changed')
                rows=source_rows(completed.stdout,2)
                if len(rows)!=2 or any(row[1]!=8 for row in rows):raise AssertionError('source oversized cylinder setup')
            elif not completed.returncode or ('Cannot use compute chunk/atom bin z for 2d model' if axis=='z' else 'cylinder axis must be z for 2d') not in screen:raise AssertionError('source contradictory planar axis restrictions')
            observations.append(dict(dimension=dimension,axis=axis,trial=trial,returncode=completed.returncode))
        (root/'observations.json').write_text(json.dumps(dict(reason=reason,source=observations),indent=2)+'\n');record=dict(case='audit-'+name,reason=reason,source_trials=len(observations));records.append(record);print(json.dumps(record),flush=True)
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
        for axis,images,compress in product('xyz',('none','cartesian'),(False,True)):
            result=cylindrical_chunks(current,(axis,'lower',.5),(.375,.375),(.03125,.375),4,radial_images=images,compress=compress);values.append(dict(bins=asdict(result),kinetics=asdict(chunk_kinetics(current,result.assignments,chunks=result.labels))))
        return values
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(frame) for frame in frames]
            if [observe(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('cylindrical labels and consuming kinetics after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[]
    for shape,geometry,group,axis,compress,discard,images in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),'xyz',(False,True),('yes','no','mixed'),('none','cartesian')):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);records.append(compare(args,f'{shape}-{geometry}-{group}-{axis}-{compress}-{discard}-{images}',s,(axis,'lower',.5),(.375,.375),(.03125,.375),compress=compress,discard=discard,radial_images=images,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    orthogonal=replace(base,cell=Cell(base.cell.lengths))
    for units,axis,group,compress,discard,images in product(('box','lattice'),'xyz',('all','half','empty'),(False,True),('yes','no','mixed'),('none','cartesian')):
        lattice=(2.,1.,3.) if axis=='x' else (1.,2.,3.) if axis=='y' else (1.,3.,2.);records.append(compare(args,f'units-{units}-{axis}-{group}-{compress}-{discard}-{images}',orthogonal,(axis,'lower',4. if units=='box' else .5),(3.,3.) if units=='box' else (0.,0.),(.25,3.),units=units,lattice=None if units=='box' else lattice,compress=compress,discard=discard,radial_images=images,ids=None if group=='all' else base.ids[::2] if group=='half' else ()))
    for axis,origin,bound,discard,compress in product('xyz',('lower','center','upper',.125),(None,(.2,.7),(.2,None)),('yes','no','mixed'),(False,True)):records.append(compare(args,f'bound-{axis}-{origin}-{bound}-{discard}-{compress}',orthogonal,(axis,origin,.3),(.375,.375),(.03125,.375),bounds=None if bound is None else {axis:bound},discard=discard,compress=compress))
    region=BlockRegion((2.,4.,2.,3.,1.,4.))
    for axis,group,compress in product('xyz',('all','half','empty'),(False,True)):records.append(compare(args,f'region-{axis}-{group}-{compress}',orthogonal,(axis,'lower',.5),(.375,.375),(.03125,.375),region=region,compress=compress,ids=None if group=='all' else base.ids[::2] if group=='half' else ()))
    planar=replace(orthogonal,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.)))
    for shape,units,group,compress,discard,images in product(('point','sphere','body','mixed'),('box','reduced'),('all','half','empty'),(False,True),('yes','no','mixed'),('none','cartesian')):records.append(compare(args,f'planar-{shape}-{units}-{group}-{compress}-{discard}-{images}',shaped(planar,shape),('z','lower',.5),(3.,3.) if units=='box' else (.375,.375),(.25,3.) if units=='box' else (.03125,.375),units=units,compress=compress,discard=discard,radial_images=images,dimension=2,ids=None if group=='all' else base.ids[::2] if group=='half' else ()))
    for images in ('none','cartesian'):records.append(compare(args,'planar-lattice-'+images,planar,('z','lower',.5),(0.,0.),(.25,3.),units='lattice',lattice=(1.,3.,2.),dimension=2,radial_images=images))
    for scale in (1e-200,1e200):
        s=State((0,1),(1.,)*2,((.5*scale,0.,2.),(1.5*scale,0.,2.)),((0.,)*3,)*2,Cell((4*scale,8.,8.),periodic=(False,)*3));audits.append(compare(args,'audit-norm-'+str(scale),s,('z','lower',4.),(0.,0.),(0.,2*scale),units='box',audit='squared-norm-range'))
    s=State((0,1),(1.,)*2,((10.,7.,2.),(1.,1.,2.)),((0.,)*3,)*2,Cell((8.,)*3,(4.,0.,0.)));audits.append(compare(args,'audit-tilted-primary-geometry',s,('z','lower',.5),(0.,0.),(0.,2.),audit='primary-geometry'));audits.append(compare(args,'audit-lattice-radial-scaling',orthogonal,('z','lower',.5),(1.,1.),(.125,1.5),units='lattice',lattice=(2.,3.,4.),audit='lattice-radial-scaling'));audits.extend(restriction_audits(args));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

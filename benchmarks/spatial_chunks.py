"""Spatial assignment, compression metadata and changing-cell chunk consumers."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import (Cell,BlockRegion,SphereRegion,MovingRegion,
    spatial_chunks,chunk_kinetics)
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.boolean_regions import source_regions
from benchmarks.chunk_correlations import source_rows
from tests.test_spatial_chunks import fixture


SPECS=((('x','lower',.25),),(('y','center',.3),),(('x','lower',.25),('y','upper',.5)),(('y','upper',.5),('x','lower',.25)),(('x','center',.5),('y','lower',.5),('z','upper',.5)),(('z','upper',.5),('y','lower',.5),('x','center',.5)))


def compare(args,name,s,dimensions,*,units='reduced',lattice=None,bounds=None,discard='mixed',compress=False,ids=None,region=None,moving=False,dimension=3,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);options=dict(units=units,lattice=lattice,bounds=bounds,discard=discard,compress=compress,ids=ids,region=region);first=spatial_chunks(s,dimensions,**options);nchunk=1 if audit=='lattice-bound' else len(first.labels);chosen=s.ids if ids is None else ids
    if not any(s.cell.tilts):
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line for line in lines if not line.endswith('xy xz yz'))+'\n')
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if lattice is not None:commands += ['lattice '+('sq' if dimension==2 else 'sc')+' 1 spacing '+' '.join(map(str,lattice))]
    if region is not None:commands += source_regions(region,dual=False)
    extent=''
    for axis,ends in ({} if bounds is None else bounds).items():extent+=' bound '+axis+' '+' '.join(str(value) if value is not None else symbol for value,symbol in zip(ends,('lower','upper')))
    columns=['count']+(['id'] if compress else [])+([f'coord{k}' for k in range(1,len(dimensions)+1)] if not compress or audit=='compression-coordinate' else []);fields=[] if moving else [f'c_properties[{j}][{k}]' for j in range(1,nchunk+1) for k in range(1,len(columns)+1)]
    commands += [f'compute assignment selected chunk/atom bin/{len(dimensions)}d '+' '.join(str(v) for row in dimensions for v in row)+f' units {units} discard {discard} compress '+('yes' if compress else 'no')+extent+(' region container' if region is not None else ''),'compute properties all property/chunk assignment '+' '.join(columns),'thermo_style custom step c_assignment '+ ' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','dump samples all custom 1 owners.dump id c_assignment','dump_modify samples sort id format float %.17g','run '+('4' if moving else '1')];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((name,(completed.stdout+completed.stderr)[-2500:]))
    rows=source_rows(completed.stdout,2+len(fields));lines=(root/'owners.dump').read_text().splitlines();assignments=[]
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):assignments.append(tuple(int(row.split()[1]) for row in lines[i+1:i+1+len(s.ids)]))
    if len(rows)!=(5 if moving else 2) or len(assignments)!=len(rows):raise AssertionError('source spatial assignment frame count')
    native=[];error=0.
    for row,assigned in zip(rows,assignments):
        result=spatial_chunks(s,dimensions,step=int(row[0]),**options);native.append(asdict(result));properties=[]
        for count,original,coordinate in zip(result.counts,result.original_labels,result.coordinates):properties += [count]+([original] if compress else [])+(list(coordinate) if not compress or audit=='compression-coordinate' else [])
        if audit=='compression-coordinate':
            if assigned!=result.assignments or row[1]!=len(result.labels) or tuple(row[2:])!=(1.,3.,.25,.25) or result.coordinates!=((.75,.25),):raise AssertionError('source compressed property coordinates retain the uncompressed prefix')
        elif audit=='lattice-bound':
            if assigned!=(1,0,0,0) or row[1]!=1 or tuple(row[2:])!=(1.,1.75) or result.assignments!=(0,0,1,1) or result.coordinates!=((3.75,),(5.25,)):raise AssertionError('source lattice bound scaling indexes configured position rather than physical axis')
        else:
            if assigned!=result.assignments or row[1]!=len(result.labels):raise AssertionError((name,'chunk labels/count',assigned,result))
            if properties and not moving:error=max(error,float(np.max(abs(np.array(row[2:])-properties))))
    if not np.isfinite(error) or error>4e-15:raise AssertionError((name,error,rows,native))
    (root/'native.json').write_text(json.dumps(native,indent=2)+'\n');(root/'source.json').write_text(json.dumps(dict(properties=rows,assignments=assignments,columns=columns),indent=2)+'\n');record=dict(case=name,frames=len(rows))
    if audit:record['reason']=audit
    else:record.update(exact_assignments=True,max_coordinate_error=error,properties_compared=not moving,compressed_coordinates_compared=not compress and not moving)
    print(json.dumps(record),flush=True);return record


def independent():
    s=fixture();records=[]
    for axes,origin,compress in product((('x','y'),('y','x'),('z','x','y')),('lower','center','upper'),(False,True)):
        result=spatial_chunks(s,tuple((axis,origin,.5) for axis in axes),compress=compress);labels=[]
        for row in s.positions:
            index=0
            for axis in axes:index=index*2+int(row['xyz'.index(axis)]>=4.)
            labels.append(index+1)
        originals=sorted(set(labels)) if compress else list(range(1,2**len(axes)+1));mapping={old:i+1 for i,old in enumerate(originals)};expected=tuple(mapping[label] for label in labels)
        if result.assignments!=expected or sum(result.counts)!=4:raise AssertionError('closed Cartesian half-cell numbering')
        records.append(dict(case='closed-half-cell-numbering',axes=axes,origin=origin,compress=compress,exact=True))
    for origin in ('lower','center','upper'):
        result=spatial_chunks(s,(('y',origin,.5),),units='lattice',lattice=(2.,3.,4.),bounds={'y':(1.,2.)})
        if result.coordinates!=((3.75,),(5.25,)):raise AssertionError('closed lattice-scaled bound positions')
        records.append(dict(case='closed-lattice-bound',origin=origin,exact=True))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step);values=[]
        for units,width,compress in product(('box','reduced'),(.25,.5),(False,True)):
            spec=(('y','center',width if units=='reduced' else 2.),('x','lower',width if units=='reduced' else 2.));result=spatial_chunks(current,spec,units=units,compress=compress);values.append(dict(bins=asdict(result),kinetics=asdict(chunk_kinetics(current,result.assignments,chunks=result.labels))))
        return values
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(frame) for frame in frames]
            if [observe(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('spatial labels and chunk kinetics after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[]
    for shape,geometry,group,number,compress in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),range(len(SPECS)),(False,True)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);records.append(compare(args,f'{shape}-{geometry}-{group}-spec{number}-{compress}',s,SPECS[number],compress=compress,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    s=replace(base,cell=Cell(base.cell.lengths))
    for origin,bound,discard,compress,group in product(('lower','center','upper',.125),(None,(.2,.7),(None,.7),(.2,None)),('yes','no','mixed'),(False,True),('all','half','empty')):records.append(compare(args,f'bound-{origin}-{bound}-{discard}-{compress}-{group}',s,(('x',origin,.3),),bounds=None if bound is None else {'x':bound},discard=discard,compress=compress,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    for axis,origin,compress,group in product('xyz',('lower','center'),(False,True),('all','half','empty')):records.append(compare(args,f'lattice-{axis}-{origin}-{compress}-{group}',s,((axis,origin,.5),),units='lattice',lattice=(2.,3.,4.),compress=compress,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    for axis,origin,compress,group in product('xyz',('lower','center','upper',1.),(False,True),('all','half','empty')):records.append(compare(args,f'box-{axis}-{origin}-{compress}-{group}',s,((axis,origin,2.),),units='box',compress=compress,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    for periodic,bound,discard,compress in product(((False,)*3,(True,False,True)),(None,(2.5,3.5)),('yes','no','mixed'),(False,True)):
        current=replace(s,cell=Cell(s.cell.lengths,periodic=periodic));records.append(compare(args,f'nonperiodic-{periodic}-{bound}-{discard}-{compress}',current,(('x','lower',1.),),units='box',bounds=None if bound is None else {'x':bound},discard=discard,compress=compress))
    regions=(BlockRegion((2.,4.,2.,3.,1.,4.)),SphereRegion((3.,3.,2.),1.5),MovingRegion(BlockRegion((2.,4.,2.,3.,1.,4.)),displacement=('.125*s',0.,0.)))
    for number,dimensions,compress,group in product(range(3),(SPECS[0],SPECS[2]),(False,True),('all','half','empty')):records.append(compare(args,f'region{number}-{len(dimensions)}d-{compress}-{group}',s,dimensions,region=regions[number],moving=number==2,compress=compress,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,number,compress,group in product(('point','sphere','body','mixed'),range(4),(False,True),('all','half','empty')):records.append(compare(args,f'planar-{shape}-spec{number}-{compress}-{group}',shaped(planar,shape),SPECS[number],compress=compress,ids=None if group=='all' else planar.ids[::2] if group=='half' else (),dimension=2))
    audits.append(compare(args,'audit-compressed-coordinates',fixture(),(('x','lower',.5),('y','lower',.5)),compress=True,ids=(1,),audit='compression-coordinate'));audits.append(compare(args,'audit-lattice-bound-axis',s,(('y','lower',.5),),units='lattice',lattice=(2.,3.,4.),bounds={'y':(1.,2.)},audit='lattice-bound'));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

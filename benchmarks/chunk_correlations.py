"""Chunk COM MSD/VACF trajectories, range audits and saved references."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import (Cell,State,UniformField,ChunkReference,chunk_reference,
    chunk_correlations)
from matterweave.array_md import periodic_md
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system


def source_rows(screen,width):
    rows=[];reading=False
    for line in screen.splitlines():
        row=line.split()
        if row and row[0]=='Step':reading=True
        elif row and row[0]=='Loop':reading=False
        elif reading and len(row)==width and row[0].isdigit():rows.append(tuple(map(float,row)))
    return rows


def deck(s,style,labels,ids,dimension=3):
    nchunk=max(labels);chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    commands += ['variable labels atom '+'+'.join(f'{value}*(id=={i})' for i,value in enumerate(labels,1)),f'compute labels all chunk/atom v_labels compress no limit {nchunk} exact','compute msd selected msd/chunk labels','compute vacf selected vacf/chunk labels'];fields=[f'c_{name}[{j}][{k}]' for j in range(1,nchunk+1) for name in ('msd','vacf') for k in range(1,5)];commands += ['thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1'];return commands,fields


def flatten(record):
    return tuple(v for msd,vacf in zip(record.mean_squared_displacements,record.velocity_autocorrelations) for row in (msd,vacf) for v in row)


def run_source(args,root,commands,width):
    (root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((root.name,(completed.stdout+completed.stderr)[-2500:]))
    return source_rows(completed.stdout,width)


def compare(args,label,s,labels,*,ids=None,force=(0.,0.,0.),dimension=3):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    commands,fields=deck(s,style,labels,ids,dimension);commands += ['fix field all addforce '+' '.join(map(str,force)),'fix integrate all nve','timestep .001','run 8'];rows=run_source(args,root,commands,1+len(fields))
    if len(rows)!=9:raise AssertionError('expected nine source chunk-correlation frames')
    chunks=tuple(range(1,max(labels)+1));reference=chunk_reference(s,labels,chunks=chunks,ids=ids);field=UniformField(force=force);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(field,),dt=.001,steps=8,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta));native=[]
    for frame in frames:
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step);native.append(chunk_correlations(current,labels,reference,chunks=chunks,ids=ids))
    expected=np.array([flatten(record) for record in native]);observed=np.array(rows)[:,1:];error=float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected))))
    if not np.isfinite(error) or error>3e-12:raise AssertionError((label,error,rows,native))
    record=dict(case=label,frames=len(rows),max_scaled_error=error);(root/'reference.json').write_text(json.dumps(reference.to_dict(),indent=2)+'\n');(root/'native.json').write_text(json.dumps([asdict(value) for value in native],indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(record),flush=True);return record


def range_audit(args,name,s,delta=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);labels=(1,)*len(s.ids);commands,fields=deck(s,style,labels,None);commands += ['run 0']
    current=s
    if delta is not None:
        commands += ['group shifted id 1',f'displace_atoms shifted move {delta:.17g} 0 0 units box'];current=replace(s,positions=((s.positions[0][0]+delta,*s.positions[0][1:]),*s.positions[1:]))
    commands += ['run 1','write_dump all custom owners.dump id xu yu zu vx vy vz modify sort id format float %.17g'];rows=run_source(args,root,commands,1+len(fields));reference=chunk_reference(s,labels);native=chunk_correlations(current,labels,reference);source=np.array(rows)[-1,1:]
    if delta is not None:
        expected=delta/4
        if native.displacements[0][0]!=expected or source[0]!=0.:raise AssertionError('closed sub-ULP collective displacement audit')
        record=dict(case=name,frames=1,reason='source separately rounded COM values discard small collective motion about a large origin',source_msd=source[:4].tolist(),native_msd=native.mean_squared_displacements[0],closed_displacement=expected)
    else:
        if np.all(np.isfinite(source[:4])) or not np.all(np.isfinite(flatten(native))):raise AssertionError('source dimensional total-mass overflow audit')
        record=dict(case=name,frames=1,reason='source dimensional mass sum overflows before COM/VCM division; native normalized dimensional terms remain finite',source_values=[v if np.isfinite(v) else str(v) for v in source],native_values=flatten(native))
    (root/'reference.json').write_text(json.dumps(reference.to_dict(),indent=2)+'\n');(root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=binary_system();labels=(1,1,2,2)
    for force,ids,time in product(((0.,)*3,(.01,-.02,.03)),(None,s.ids[::2],()),(0.,.001,.008)):
        reference=chunk_reference(s,labels,ids=ids);current=replace(s,positions=tuple(tuple(x+v*time+.5*f/m*time*time for x,v,f in zip(position,velocity,force)) for m,position,velocity in zip(s.masses,s.positions,s.velocities)),velocities=tuple(tuple(v+f/m*time for v,f in zip(velocity,force)) for m,velocity in zip(s.masses,s.velocities)));result=chunk_correlations(current,labels,reference,ids=ids);error=0.
        for before,delta,vacf in zip(reference.chunks,result.displacements,result.velocity_autocorrelations):
            acceleration=tuple(len(before.ids)*f/sum(before.masses) if before.ids else 0. for f in force);expected=tuple(v*time+.5*a*time*time for v,a in zip(before.velocity,acceleration));velocity=tuple(v*(v+a*time) for v,a in zip(before.velocity,acceleration));error=max(error,max(abs(a-b) for a,b in zip((*delta,*vacf[:3]),(*expected,*velocity))))
        if error>2e-15:raise AssertionError('closed constant-force chunk correlations')
        records.append(dict(case='closed-constant-force',force=force,selected=ids,time=time,max_absolute_error=error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[];labels=(1,1,2,2)
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));reference=chunk_reference(s,labels);name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);ref_path=args.out/(name+'-reference.json');ref_path.write_text(json.dumps(reference.to_dict(),indent=2)+'\n');loaded=ChunkReference.from_dict(json.loads(ref_path.read_text()))
            def observe(frame,ref):return asdict(chunk_correlations(replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step),labels,ref))
            expected=[observe(frame,reference) for frame in frames]
            if [observe(frame,loaded) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('chunk correlations with saved reference after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[]
    for shape,geometry,group,labels,force in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),((1,1,2,2),(0,1,2,0),(1,3,3,1)),((0.,)*3,(.01,-.02,.03))):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);records.append(compare(args,f'{shape}-{geometry}-{group}-{labels}-{force}',s,labels,ids=None if group=='all' else s.ids[::2] if group=='half' else (),force=force))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,group,force in product(('point','sphere','body','mixed'),('all','half','empty'),((0.,)*3,(.01,-.02,0.))):
        s=shaped(planar,shape);records.append(compare(args,f'planar-{shape}-{group}-{force}',s,(1,1,2,2),ids=None if group=='all' else s.ids[::2] if group=='half' else (),force=force,dimension=2))
    origin=float(2**45);s=State((0,1),(1.,3.),((origin,0.,0.),(origin+1.,0.,0.)),((0.,)*3,)*2,Cell((float(2**48),)*3));audits.append(range_audit(args,'audit-small-collective-shift',s,1/128));s=State((0,1),(1e308,)*2,((2.,2.,2.),(4.,2.,2.)),((1e-150,0.,0.),)*2,Cell((8.,)*3));audits.append(range_audit(args,'audit-total-mass-overflow',s));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

"""Per-chunk momentum corrections, source rescaling audits and exact restarts."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,State,chunk_momentum_correction
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.gyration import boxed
from tests.test_chunk_momentum import fixture,subset
from tests.test_momentum import oracle,disparate_rotation
from tests.test_group_rotation import near_line


def compare(args,name,s,labels,*,flags=(1,1,1),angular=False,rescale=False,ids=None,dimension=3,audit=None,scale=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);nchunk=max(labels);chosen=s.ids if ids is None else ids
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if style!='atomic':commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    extra=' omegax omegay omegaz' if s.radii is not None else ' angmomx angmomy angmomz' if s.semiaxes is not None else '';commands += ['variable labels atom '+'+'.join(f'{value}*(id=={i})' for i,value in enumerate(labels,1)),f'compute labels all chunk/atom v_labels compress no limit {nchunk} exact','fix correction selected momentum/chunk 1 labels linear '+' '.join(map(str,flags))+(' angular' if angular else '')+(' rescale' if rescale else ''),'thermo_style custom step','thermo 1','dump samples all custom 1 owners.dump id vx vy vz'+extra,'dump_modify samples sort id format float %.17g','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((name,(completed.stdout+completed.stderr)[-3000:]))
    lines=(root/'owners.dump').read_text().splitlines();frames=[]
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):frames.append(np.array([list(map(float,row.split())) for row in lines[i+1:i+1+len(s.ids)]]))
    if len(frames)!=2:raise AssertionError('expected before/after chunk correction frames')
    result=chunk_momentum_correction(s,labels,chunks=range(1,nchunk+1),ids=ids,linear=flags,angular=angular,rescale=rescale);expected=np.array(result.state.velocities);source=frames[1][:,1:4];error=float(np.max(abs(source-expected)));record=dict(case=name,frames=len(frames))
    if float(np.max(abs(frames[0][:,1:4]-s.velocities)))>3e-15:raise AssertionError('source initial chunk velocities')
    if audit=='empty-first':
        unscaled=chunk_momentum_correction(s,labels,chunks=range(1,nchunk+1),ids=ids,linear=flags,angular=angular).state.velocities;prediction_error=float(np.max(abs(source-unscaled)))
        if prediction_error>3e-15 or error<.01:raise AssertionError('first empty chunk suppresses all source rescaling')
        record.update(reason='source tests chunk zero residual energy for every chunk, skipping restoration of occupied later chunks',source_prediction_error=prediction_error,native_energy_relative_error=max(abs(c.kinetic_after/c.kinetic_before-1) for c in result.chunks if c.kinetic_before))
    elif audit in ('zero-later','rescale-ratio'):
        if np.all(np.isfinite(source)):raise AssertionError('expected source nonfinite rescaled velocities')
        record.update(reason='source first-chunk gate divides a zero-residual later chunk by zero' if audit=='zero-later' else 'source energy ratio overflows before its finite square root',nonfinite_source_components=int(np.count_nonzero(~np.isfinite(source))))
    elif audit=='near-line':
        omega=(0.,-.2,.3) if scale<=1. else (.1,-.2,.3);center=np.mean(s.positions,axis=0);prediction=np.array(s.velocities)-np.cross(omega,np.array(s.positions)-center);prediction_error=float(np.max(abs(source-prediction)))
        if prediction_error>2e-12:raise AssertionError('source chunk dimensional omega branch')
        record.update(reason='source dimensional determinant chooses different angular modes after changing length units',source_prediction_error=prediction_error,source_branch_omega=omega)
    else:
        if not np.isfinite(error) or error>4e-12:raise AssertionError((name,error,source,expected))
        record['max_absolute_error']=error
    if extra and not np.array_equal(frames[0][:,4:],frames[1][:,4:]):raise AssertionError('source chunk orbital correction changed intrinsic spin')
    (root/'native.json').write_text(json.dumps(asdict(result),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[[v if np.isfinite(v) else str(v) for v in row] for row in frame.tolist()] for frame in frames],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=fixture();labels=(1,)*4+(2,)*4
    for flags,angular,rescale in product(tuple(product((0,1),repeat=3)),(False,True),(False,True)):
        result=chunk_momentum_correction(s,labels,linear=flags,angular=angular,rescale=rescale);error=0.;factor_error=0.
        for chunk in result.chunks:
            expected,omega,factor=oracle(subset(s,chunk.ids),flags,angular,rescale);actual=subset(result.state,chunk.ids).velocities;error=max(error,float(np.max(abs(np.array(actual)-expected))),max(abs(a-b) for a,b in zip(chunk.removed_angular_velocity,omega)));factor_error=max(factor_error,abs(chunk.rescale_factor/factor-1))
        if error>1e-15 or factor_error>5e-15:raise AssertionError('100-digit per-chunk momentum projection')
        records.append(dict(case='100-digit-chunk-projection',flags=flags,angular=angular,rescale=rescale,max_absolute_error=error,rescale_relative_error=factor_error))
    for first in (1,2):
        s=disparate_rotation();result=chunk_momentum_correction(s,(first,)*8,chunks=range(1,first+1),angular=True,rescale=True);chunk=result.chunks[-1];error=abs(chunk.kinetic_after/chunk.kinetic_before-1)
        if error>4e-16 or chunk.rescale_factor<1e299:raise AssertionError('independent finite chunk energy-ratio square root')
        records.append(dict(case='disparate-energy-ratio',first_label=first,energy_relative_error=error,rescale_factor=chunk.rescale_factor))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observe(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return [asdict(chunk_momentum_correction(current,labels,chunks=(1,2,3),ids=ids,linear=flags,angular=angular,rescale=True)) for labels,ids,(flags,angular) in product(((1,1,2,2),(0,1,3,1)),(None,(0,2)),(((1,1,1),False),((1,0,1),True)))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observe(frame) for frame in frames]
            if [observe(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('chunk correction after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[];audits=[];flagsets=((1,1,1),(1,0,1),(0,0,0))
    for shape,geometry,group,labels,flags,angular in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),((1,1,1,1),(1,1,2,2),(0,1,1,1)),flagsets,(False,True)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape)
        for rescale in ((False,True) if group=='all' else (False,)):
            records.append(compare(args,f'{shape}-{geometry}-{group}-{labels}-{flags}-{angular}-{rescale}',s,labels,flags=flags,angular=angular,rescale=rescale,ids=None if group=='all' else s.ids[::2] if group=='half' else ()))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,group,flags,angular in product(('point','sphere','body','mixed'),('all','half','empty'),flagsets,(False,True)):
        s=shaped(planar,shape)
        for rescale in ((False,True) if group=='all' else (False,)):
            records.append(compare(args,f'planar-{shape}-{group}-{flags}-{angular}-{rescale}',s,(1,1,2,2),flags=flags,angular=angular,rescale=rescale,ids=None if group=='all' else s.ids[::2] if group=='half' else (),dimension=2))
    s=replace(base,velocities=((1.,.25,.5),(-1.,.5,.25),(1.,.25,.5),(-1.,.5,.25)));audits.append(compare(args,'audit-empty-first',s,(2,2,2,2),rescale=True,audit='empty-first'));s=State(range(3),(1.,)*3,((1.,1.,1.),(2.,1.,1.),(3.,1.,1.)),((1.,0.,0.),(-1.,0.,0.),(2.,0.,0.)),Cell((8.,)*3));audits.append(compare(args,'audit-zero-later',s,(1,1,2),rescale=True,audit='zero-later'))
    for scale in (.1,1.,10.):
        s=boxed(near_line(),scale);s=replace(s,velocities=tuple(tuple(v*scale for v in row) for row in s.velocities));audits.append(compare(args,'audit-near-line-'+str(scale),s,(1,)*len(s.ids),flags=(0,0,0),angular=True,audit='near-line',scale=scale))
    s=replace(boxed(disparate_rotation()),cell=Cell((16.,)*3));audits.append(compare(args,'audit-rescale-ratio',s,(1,)*8,angular=True,rescale=True,audit='rescale-ratio'));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

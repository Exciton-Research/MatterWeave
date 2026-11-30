"""Chunk charge and permanent moments against generic and TIP4P source styles."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import Cell,State,DipoleCut,chunk_dipoles,dipole_moment
from benchmarks.dipole_analysis import write_dipoles
from benchmarks.native_physics import write_data as write_full
from benchmarks.mass_rotation import shaped
from benchmarks.velocity_initialization import binary_system
from benchmarks.chunk_correlations import source_rows
from tests.test_charge_sites import system as water_system,model as water_model,BONDS,WATERS
from tests.test_dipole_analysis import oracle


LAB=((.1,.2,.3),(-.2,.3,.1),(.3,-.1,.2),(.2,.1,-.3))


def body_table(s):
    return tuple((t,.1*t,.05*(t-1),-.03*t) if any(axes) else (t,0.,0.,0.) for t,axes in zip(s.types,s.semiaxes))


def flatten(result,whole):
    return tuple(v for chunk in result.chunks for v in (chunk.charge,*chunk.vector,chunk.magnitude))+(*whole.vector,whole.magnitude)


def compare(args,name,s,labels,*,center='mass',ids=None,moments=None,body=None,tip4p=None,dimension=3,audit=None):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True);chosen=s.ids if ids is None else ids;options=dict(center=center,ids=ids,dipoles=moments,body_dipoles=body,charge_sites=tip4p);nchunk=max(labels)
    if tip4p is not None:
        topology=dict(bonds=tuple((*row,1) for row in BONDS),angles=tuple((a,o,b,1) for o,a,b in WATERS));write_full(root/'system.data',s,topology);style='full';commands=['pair_style tip4p/cut 1 2 1 1 .15 4.5','pair_coeff * *','bond_style harmonic','bond_coeff 1 0 1','angle_style harmonic','angle_coeff 1 0 105','special_bonds lj/coul 0 0 0'];compute='dipole/tip4p'
    else:
        lab=DipoleCut(3.,body).space_dipoles(s) if body is not None else moments if moments is not None else ((0.,)*3,)*len(s.ids);write_dipoles(root/'system.data',s,lab);style='hybrid sphere dipole';commands=['pair_style zero 1','pair_coeff * *'];compute='dipole'
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';deck=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','processors 1 1 1','atom_modify sort 0 0.0','read_data system.data']
    if tip4p is None:deck += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    fields=[value for j in range(1,nchunk+1) for value in (f'c_charge[{j}]',*(f'c_moment[{j}][{k}]' for k in range(1,5)))]+[*(f'c_whole[{k}]' for k in range(1,4)),'c_whole']
    deck += [*commands,'neighbor .1 nsq',group,'variable labels atom '+'+'.join(f'{label}*(id=={i})' for i,label in enumerate(labels,1)),f'compute labels all chunk/atom v_labels compress no limit {nchunk} exact','compute q all property/atom q','compute charge selected reduce/chunk labels sum c_q',f'compute moment selected {compute}/chunk labels {center}',f'compute whole selected {compute} {center}','thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(deck)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((name,(completed.stdout+completed.stderr)[-3000:]))
    rows=source_rows(completed.stdout,1+len(fields))
    if len(rows)!=2:raise AssertionError('expected two source chunk dipole frames')
    result=chunk_dipoles(s,labels,chunks=range(1,nchunk+1),**options);whole=dipole_moment(s,**options);expected=np.array(flatten(result,whole));observed=np.array(rows)[:,1:];record=dict(case=name,frames=len(rows))
    if audit:
        if audit=='translated charged cancellation':
            reference=oracle(s,ids,center,moments);native_error=max(abs(a-b) for a,b in zip(result.chunks[0].vector,reference));source_error=max(abs(a-b) for a,b in zip(rows[0][2:5],reference))
            if native_error>3e-16 or source_error<1e-3:raise AssertionError('chunk charged cancellation audit')
            record.update(native_error=native_error,source_error=source_error)
        elif rows[0][5]==result.chunks[0].magnitude:raise AssertionError('expected source chunk squared-norm range loss')
        record.update(reason=audit,source_values=[v if np.isfinite(v) else str(v) for v in rows[0][1:]],native_values=expected.tolist())
    else:
        error=float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected))))
        if not np.isfinite(error) or error>4e-13:raise AssertionError((name,error,rows,result,whole))
        record['max_scaled_error']=error
    (root/'native.json').write_text(json.dumps(dict(chunks=asdict(result),whole=asdict(whole)),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];rng=Random(617)
    for case in range(12):
        s=State(range(7),tuple(rng.uniform(.5,3.) for i in range(7)),tuple(tuple(rng.uniform(-3.,3.) for k in range(3)) for i in range(7)),((0.,)*3,)*7,charges=tuple(rng.uniform(-1.,1.) for i in range(7)));moments=tuple(tuple(rng.uniform(-.3,.3) for k in range(3)) for i in range(7));labels=(1,1,2,3,3,0,1)
        for center,ids in product(('mass','geometry'),(None,(0,2,5))):
            result=chunk_dipoles(s,labels,chunks=(1,2,3,4),ids=ids,center=center,dipoles=moments);error=max(abs(a-b) for chunk in result.chunks for a,b in zip(chunk.vector,oracle(s,chunk.ids,center,moments)))
            if error>2e-15:raise AssertionError('100-digit per-chunk moment')
            records.append(dict(case=case,center=center,ids=ids,max_absolute_error=error))
    s=water_system();sites=water_model().site_positions(s)
    for center,ids in product(('mass','geometry'),(None,(0,3))):
        result=chunk_dipoles(s,(1,2,2,1,3,3,0,0),ids=ids,center=center,charge_sites=water_model());error=max(abs(a-b) for chunk in result.chunks for a,b in zip(chunk.vector,oracle(s,chunk.ids,center,sites=sites)))
        if error>2e-15:raise AssertionError('independent TIP4P chunk correction')
        records.append(dict(case='implicit-charge-sites',center=center,ids=ids,max_absolute_error=error))
    for scale in (1e-200,1.,1e200):
        s=State((0,1),(1.,1.),((0.,)*3,(scale,scale,scale)),((0.,)*3,)*2,charges=(1/scale,-1/scale));result=chunk_dipoles(s,(1,1));error=max(abs(v+1.) for v in result.chunks[0].vector)
        if error>3e-16:raise AssertionError('closed reciprocal charge/length chunk moment')
        records.append(dict(case='closed-charge-pair',scale=scale,max_absolute_error=error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    from tests.test_mofff import system
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[];body=((1,.1,.2,.3),(2,.2,-.1,.3))
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return [asdict(chunk_dipoles(current,labels,chunks=(1,2,3),ids=ids,center=center,body_dipoles=body if current.semiaxes is not None else None,dipoles=None if current.semiaxes is not None else LAB)) for labels,center,ids in product(((1,1,2,2),(0,1,3,1)),('mass','geometry'),(None,(0,2)))]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('chunk dipoles after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=replace(binary_system(),types=(1,2,3,4),charges=(.3,-.2,.1,-.2));records=[];audits=[]
    configurations=(('point','none'),('point','lab'),('sphere','none'),('sphere','lab'),('body','none'),('body','lab'),('body','body'),('mixed','none'),('mixed','lab'),('mixed','body'))
    for (shape,intrinsic),geometry,group,center,labels in product(configurations,('orthogonal','skew','unwrapped'),('all','half','empty'),('mass','geometry'),((1,1,2,2),(0,1,2,0),(1,3,3,1))):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);records.append(compare(args,f'{shape}-{intrinsic}-{geometry}-{group}-{center}-{labels}',s,labels,center=center,ids=None if group=='all' else s.ids[::2] if group=='half' else (),moments=LAB if intrinsic=='lab' else None,body=body_table(s) if intrinsic=='body' else None))
    for geometry,group,center,labels in product(('orthogonal','skew','unwrapped'),('all','oxygen','charged','empty'),('mass','geometry'),((1,1,1,2,2,2,3,3),(1,2,2,1,3,3,0,0),(1,1,1,3,3,3,0,2))):
        s=water_system()
        if geometry!='orthogonal':s=replace(s,cell=Cell((12.,)*3,(1.,-.5,.8)))
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        records.append(compare(args,f'tip4p-{geometry}-{group}-{center}-{labels}',s,labels,center=center,ids=None if group=='all' else (0,3) if group=='oxygen' else (0,3,6) if group=='charged' else (),tip4p=water_model()))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for (shape,intrinsic),group,center in product(configurations,('all','half','empty'),('mass','geometry')):
        s=shaped(planar,shape);records.append(compare(args,f'planar-{shape}-{intrinsic}-{group}-{center}',s,(1,1,2,2),center=center,ids=None if group=='all' else s.ids[::2] if group=='half' else (),moments=LAB if intrinsic=='lab' else None,body=body_table(s) if intrinsic=='body' else None,dimension=2))
    s=State((0,1),(1e-300,1e300),((1e300,0.,0.),(0.,)*3),((0.,)*3,)*2,Cell((2e300,8.,8.)),charges=(0.,1e300));records.append(compare(args,'dimensional-mass-ratio',s,(1,1)))
    for scale in (1e-200,1e200):audits.append(compare(args,'audit-norm-'+str(scale),replace(base,charges=(0.,)*4),(1,1,1,1),moments=((scale,scale,scale),)+((0.,)*3,)*3,audit='squared norm range loss'))
    s=State(range(3),(1.,2.,1.),tuple(tuple(v+2.**45 for v in row) for row in ((0.,1.,2.),(2.,3.,4.),(4.,1.,0.))),((0.,)*3,)*3,Cell((2.**48,)*3),charges=(.5,.25,-.125));audits.append(compare(args,'audit-charged-translation',s,(1,1,1),center='geometry',audit='translated charged cancellation'));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

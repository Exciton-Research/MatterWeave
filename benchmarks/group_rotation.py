"""Collective angular velocity, source rank decisions and exact continuation."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import State,Cell,group_rotation,inertia_tensor,angular_momentum
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.gyration import boxed
from tests.test_group_rotation import rotating,near_line,axes_cloud,system


def compare(args,label,s,ids=None,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s);chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj','atom_style '+style,'boundary p p p','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]+['variable w'+axis+' equal omega(selected,'+axis+')' for axis in 'xyz']+['thermo_style custom step v_wx v_wy v_wz','thermo_modify norm no format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[]
    for line in completed.stdout.splitlines():
        values=line.split()
        if len(values)==4 and values[0] in ('0','1'):rows.append(tuple(map(float,values)))
    if len(rows)!=2:raise AssertionError('expected two source angular-velocity frames')
    r=group_rotation(s,ids=ids);error=float(np.max(abs(np.array(rows)[:,1:]-r.angular_velocity)))
    if not audit and (not np.isfinite(error) or error>2e-11):raise AssertionError((label,error,rows,r))
    record=dict(case=label,frames=len(rows),rank=r.rank,max_absolute_error=error)
    if audit:
        xx,yy,zz,xy,yz,xz=inertia_tensor(s);determinant=xx*yy*zz;expected=list(r.angular_velocity)
        if determinant<=1e-6 and xx<1e-6*max(xx,yy,zz):expected[0]=0.
        residual=float(np.max(abs(np.array(rows)[:,1:]-expected)))
        if residual>2e-11:raise AssertionError(('source unit-dependent rank prediction',label,residual))
        record.update(source_prediction_error=residual,source_velocity=rows[0][1:],native_velocity=r.angular_velocity,inertia_determinant=determinant)
    (root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');(root/'native.json').write_text(json.dumps(dict(orbital=asdict(r),intrinsic=asdict(group_rotation(s,ids=ids,intrinsic=True))),indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];rng=Random(59)
    for case in range(20):
        positions=tuple(tuple(rng.uniform(-3,3) for k in range(3)) for i in range(8));velocities=tuple(tuple(rng.uniform(-1,1) for k in range(3)) for i in range(8));masses=tuple(rng.uniform(.1,5) for i in range(8));s=State(range(8),masses,positions,velocities);r=group_rotation(s);xx,yy,zz,xy,yz,xz=inertia_tensor(s);matrix=np.array(((xx,xy,xz),(xy,yy,yz),(xz,yz,zz)));expected=np.linalg.solve(matrix,angular_momentum(s));error=float(np.max(abs(expected-r.angular_velocity)));energy_error=abs(r.kinetic_energy-.5*float(expected@np.array(angular_momentum(s))))
        if max(error,energy_error)>2e-14:raise AssertionError('independent collective rotation solve')
        records.append(dict(case=case,omega_error=error,energy_error=energy_error))
    for shape,intrinsic in product(('point','sphere','body','mixed'),(False,True)):
        s=shaped(system(),shape);r=group_rotation(s,intrinsic=intrinsic);xx,yy,zz,xy,yz,xz=inertia_tensor(s,intrinsic=intrinsic);matrix=np.array(((xx,xy,xz),(xy,yy,yz),(xz,yz,zz)));expected=np.linalg.solve(matrix,angular_momentum(s,intrinsic=intrinsic));error=float(np.max(abs(expected-r.angular_velocity)))
        if error>2e-15:raise AssertionError('finite collective rotation solve')
        records.append(dict(case='finite-spin',shape=shape,intrinsic=intrinsic,omega_error=error))
    for lengths,expected,rank in (((1.,2.,3.),(.1,-.2,.3),3),((1.,0.,0.),(0.,-.2,.3),2)):
        s=rotating(axes_cloud(lengths));r=group_rotation(s);error=max(abs(a-b) for a,b in zip(r.angular_velocity,expected));energy_error=abs(r.kinetic_energy-s.kinetic_energy)
        if r.rank!=rank or max(error,energy_error)>4e-16:raise AssertionError('closed full/linear rigid rotation')
        records.append(dict(case='closed-rigid-rotation',rank=rank,omega_error=error,energy_error=energy_error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return [asdict(group_rotation(current,intrinsic=intrinsic)) for intrinsic in (False,True)]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('collective rotation after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for shape,geometry,group in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','single','empty')):
        s=replace(system(),masses=(1.,2.,3.,4.));s=replace(s,cell=Cell(s.cell.lengths)) if geometry=='orthogonal' else s
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else (s.ids[1],) if group=='single' else ();records.append(compare(args,f'{shape}-{geometry}-{group}',s,ids))
    for lengths in ((1.,2.,3.),(1.,0.,0.)):records.append(compare(args,'closed-'+str(lengths),boxed(rotating(axes_cloud(lengths)))))
    audits=[]
    for scale in (.1,1.,10.):
        s=near_line();s=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions),velocities=tuple(tuple(v*scale for v in row) for row in s.velocities),cell=Cell((20.,)*3));audits.append(compare(args,'audit-near-line-scale-'+str(scale),s,audit=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

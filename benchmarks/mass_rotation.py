"""Group inertia and angular momentum, including finite particle source controls."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,fsum,pi,sin
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,inertia_tensor,angular_momentum
from benchmarks.ellipsoids import write_data as write_ellipsoids
from benchmarks.sphere_contacts import write_data as write_spheres
from benchmarks.snap import write_data as write_atomic
from tests.test_mass_rotation import system,point_oracle,multiply_tensor


def shaped(s,shape):
    if shape=='sphere':return replace(s,radii=(.2,.3,.4,.5),angular_velocities=((.1,.2,.3),)*4)
    if shape in ('body','mixed'):
        axes=((.2,.3,.4),(.3,.4,.2),(.4,.2,.3),(.3,.3,.3));axes=((0.,)*3,*axes[1:]) if shape=='mixed' else axes;momenta=tuple((.01,.02,.03) if any(row) else (0.,)*3 for row in axes)
        return replace(s,semiaxes=axes,quaternions=tuple((cos(.1*(i+1)),0.,0.,sin(.1*(i+1))) for i in range(4)),angular_momenta=momenta)
    return s


def write_data(path,s):
    if s.semiaxes is not None:style='ellipsoid';write_ellipsoids(path,s)
    elif s.radii is not None:
        style='sphere';write_spheres(path,s);lines=path.read_text().splitlines();start=lines.index('Atoms # sphere')+2
        for offset,(mass,radius) in enumerate(zip(s.masses,s.radii)):
            fields=lines[start+offset].split();fields[3]=repr(mass/(4*pi*radius**3/3));lines[start+offset]=' '.join(fields)
        path.write_text('\n'.join(lines)+'\n')
    else:
        class Metadata:
            _labels=dict.fromkeys(range(1,len(s.ids)+1),'A')
        style='atomic';write_atomic(path,Metadata(),s)
    return style


def compare(args,label,s,ids=None):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';fields=[f'c_inertia[{k}]' for k in range(1,7)]+['v_l'+axis for axis in 'xyz'];commands=['units lj','atom_style '+style,'boundary p p p','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group,'compute inertia selected inertia']+['variable l'+axis+' equal angmom(selected,'+axis+')' for axis in 'xyz']+['thermo_style custom step '+' '.join(fields),'thermo_modify norm no format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    rows=[]
    for line in completed.stdout.splitlines():
        row=line.split()
        if len(row)==10 and row[0] in ('0','1'):rows.append(tuple(map(float,row)))
    if len(rows)!=2:raise AssertionError('expected two source rotational measurements')
    values=inertia_tensor(s,ids=ids)+angular_momentum(s,ids=ids);error=float(np.max(abs(np.array(rows)[:,1:]-values)/np.maximum(1.,abs(np.array(values)))))
    if not np.isfinite(error) or error>2e-12:raise AssertionError((label,error,rows,values))
    (root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');(root/'native.json').write_text(json.dumps(dict(inertia=values[:6],angular_momentum=values[6:],point_inertia=inertia_tensor(s,ids=ids,intrinsic=False),orbital_momentum=angular_momentum(s,ids=ids,intrinsic=False)),indent=2)+'\n');record=dict(case=label,frames=len(rows),max_scaled_error=error);print(json.dumps(record),flush=True);return record


def independent():
    records=[];s=replace(system(),masses=(1.,2.,3.,4.))
    for ids in (None,s.ids[::2],(),(s.ids[0],)):
        tensor,momentum=point_oracle(s,ids);values=inertia_tensor(s,ids=ids)+angular_momentum(s,ids=ids);error=max(abs(a-b) for a,b in zip(values,tensor+momentum))
        if error>2e-15:raise AssertionError('100-digit point moments')
        records.append(dict(case='100-digit-point',ids=ids,max_absolute_error=error))
    for shape in ('point','sphere','body','mixed'):
        state=shaped(s,shape);point,momentum=point_oracle(state);intrinsic=tuple(a-b for a,b in zip(inertia_tensor(state),point));spin=tuple(a-b for a,b in zip(angular_momentum(state),momentum));expected=[0.]*6;expected_spin=[0.]*3
        if state.radii is not None:
            scalar=fsum(.4*m*r*r for m,r in zip(state.masses,state.radii));expected[:3]=[scalar]*3;expected_spin=[scalar*w for w in (.1,.2,.3)]
        elif state.semiaxes is not None:
            for index,(mass,(a,b,c),momentum) in enumerate(zip(state.masses,state.semiaxes,state.angular_momenta)):
                first,second,third=(mass*(b*b+c*c)/5,mass*(a*a+c*c)/5,mass*(a*a+b*b)/5);co=cos(.2*(index+1));si=sin(.2*(index+1));row=(co*co*first+si*si*second,si*si*first+co*co*second,third,co*si*(first-second),0.,0.)
                for k,value in enumerate(row):expected[k]+=value
                for k,value in enumerate(momentum):expected_spin[k]+=value
        error=max(abs(a-b) for a,b in zip(intrinsic+spin,tuple(expected)+tuple(expected_spin)))
        if error>4e-15:raise AssertionError('closed intrinsic rotation')
        records.append(dict(case='parallel-axis-decomposition',shape=shape,intrinsic_inertia=intrinsic,spin=spin,max_absolute_error=error))
    # Pure orbital rigid rotation: L=I*omega, K=omega.L/2.
    s=system();center=tuple(fsum(row[k] for row in s.positions)/4 for k in range(3));omega=(.1,-.2,.3);positions=tuple(tuple(v-c for v,c in zip(row,center)) for row in s.positions);velocities=tuple((omega[1]*r[2]-omega[2]*r[1],omega[2]*r[0]-omega[0]*r[2],omega[0]*r[1]-omega[1]*r[0]) for r in positions);s=replace(s,velocities=velocities);momentum=angular_momentum(s);predicted=multiply_tensor(inertia_tensor(s),omega);error=max(abs(a-b) for a,b in zip(momentum,predicted));energy_error=abs(s.kinetic_energy-.5*fsum(a*b for a,b in zip(omega,momentum)))
    if max(error,energy_error)>5e-16:raise AssertionError('rigid rotation identities')
    records.append(dict(case='rigid-rotation',momentum_error=error,energy_error=energy_error));return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observable(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return [dict(inertia=inertia_tensor(current,ids=ids),angular_momentum=angular_momentum(current,ids=ids)) for ids in (None,s.ids[::2])]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;path=args.out/(name+'.npz');continuation(path,frames);expected=[observable(frame) for frame in frames]
            if [observable(frame) for frame in restart(path,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('group rotational measurements after exact restart')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for shape,geometry,group in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','single','empty')):
        s=replace(system(),masses=(1.,2.,3.,4.));s=replace(s,cell=Cell(s.cell.lengths)) if geometry=='orthogonal' else s
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        s=shaped(s,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else (s.ids[1],) if group=='single' else ();records.append(compare(args,f'{shape}-{geometry}-{group}',s,ids))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),independent=len(result['independent']),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

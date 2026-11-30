#!/usr/bin/env python3
"""Plain XYZ source labels/buffers, full-precision coordinates and streaming imports."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import State,Cell,XYZWriter,iter_xyz
from benchmarks.native_physics import write_data as write_points
from benchmarks.sphere_contacts import write_data as write_spheres
from matterweave import iter_lammps_dump


def rows(path):
    lines=path.read_text().splitlines();records=[];i=0
    while i<len(lines):
        count=int(lines[i]);comment=lines[i+1];atoms=[line.split() for line in lines[i+2:i+2+count]]
        if len(atoms)!=count or any(len(atom)!=4 for atom in atoms):raise AssertionError('independent plain XYZ row grammar')
        records.append((comment,tuple(atom[0] for atom in atoms),np.asarray([list(map(float,atom[1:])) for atom in atoms])));i+=count+2
    return records


def source_control(args,shape,geometry,group,mode,buffer):
    name=f'{shape}-{geometry}-{group}-{mode}-buffer{buffer}';root=args.out/name;root.mkdir(parents=True,exist_ok=True);cell=Cell((4.,5.,6.),(.6,-.4,.3) if geometry in ('tilted','partial') else (0.,)*3,(True,False,True) if geometry=='partial' else (False,)*3 if geometry=='open' else (True,)*3);state=State((0,1,2,3),(12.,1.,12.,1.),((.8123456789,2.123456789,3.0123456789),(1.9123456789,2.2345678912,3.123456789),(2.723456789,3.0123456789,2.123456789),(3.2345678912,2.123456789,2.4345678912)),((.123456789,-.056789123,.023456789),(-.234567891,.045678912,-.034567891),(.034567891,.023456789,-.045678912),(-.023456789,.034567891,.012345678)),cell,types=(1,2,1,2))
    if shape=='sphere':state=replace(state,radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);write_spheres(root/'system.data',state);style='sphere'
    else:write_points(root/'system.data',state,{});style='full'
    commands=['units lj','atom_style '+style,'boundary '+' '.join('p' if flag else 'f' for flag in cell.periodic),'atom_modify sort 0 0','read_data system.data','pair_style zero .1','pair_coeff * *','neighbor .3 nsq','neigh_modify every 1 delay 0 check no']
    if shape=='sphere':commands.extend(f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(state.masses,1))
    commands.extend(['group selected id '+('1 2 3 4' if group=='all' else '1 3'),'reset_timestep 17','timestep .001','fix evolve all nve','thermo 3','dump raw selected custom 3 raw.dump id type mass x y z vx vy vz','dump_modify raw sort id first yes format float %.17g'])
    labels=None if mode=='numeric' else {1:'bead_A',2:'bead_B'} if mode=='custom' else {1:'C',2:'H'}
    if mode=='labels':commands.append('labelmap atom 1 C 2 H')
    for tag,full in (('short',False),('full',True)):
        commands.extend([f'dump {tag} selected xyz 3 {tag}.xyz',f'dump_modify {tag} first yes buffer '+('yes' if buffer else 'no')+' time yes'])
        if mode=='labels':commands.append(f'dump_modify {tag} types labels')
        elif labels is not None:commands.append(f'dump_modify {tag} element '+labels[1]+' '+labels[2])
        if full:commands.append(f'dump_modify {tag} format line "%s %.17g %.17g %.17g"')
    commands.append('run 9');(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError(completed.stdout[-4000:]+completed.stderr)
    raw=list(iter_lammps_dump(root/'raw.dump'));short=rows(root/'short.xyz');full=rows(root/'full.xyz');path=root/'native.xyz'
    with XYZWriter(path,type_labels=labels or ()) as writer:
        for data,(comment,_,_) in zip(raw,full):writer.write(data,time=float(comment.split(' Time: ')[1]))
    native=rows(path);roundoff=0.;analytic=0.
    if len(raw)!=4 or len(native)!=len(raw):raise AssertionError('source/native XYZ count')
    for index,(data,small,wide,out) in enumerate(zip(raw,short,full,native)):
        if out[1]!=wide[1] or small[1]!=wide[1] or not np.array_equal(out[2],wide[2]) or not np.array_equal(out[2],data.state.positions):raise AssertionError('source full-precision XYZ labels/coordinates')
        rounded=np.array([[float(format(v,'.6g')) for v in row] for row in out[2]])
        if not np.array_equal(rounded,small[2]):raise AssertionError('source default XYZ six-digit values')
        if float(out[0].split(' Time: ')[1])!=float(wide[0].split(' Time: ')[1]):raise AssertionError('explicit XYZ time metadata')
        elapsed=(data.state.step-raw[0].state.step)*.001;expected=np.asarray(raw[0].state.positions)+elapsed*np.asarray(raw[0].state.velocities);analytic=max(analytic,float(np.max(abs(out[2]-expected))));roundoff=max(roundoff,float(np.max(abs(out[2]-small[2]))))
    if analytic>2e-14 or roundoff>2e-5:raise AssertionError('closed free-flight and source formatting bounds')
    if mode in ('element','labels'):
        for data,ref in zip(iter_xyz(path,mass_by_element=(('C',12.),('H',1.)),type_by_element=(('C',1),('H',2))),raw):
            np.testing.assert_array_equal(data.state.positions,ref.state.positions)
    row=dict(case=name,frames=len(raw),source_default_and_full_format_exact=True,native_double_coordinates_exact=True,max_source_default_roundoff=roundoff,max_closed_free_flight_error=analytic,chemical_stream_import_exact=mode in ('element','labels'));print(json.dumps(row),flush=True);return row


def native_controls(args):
    from tests.test_projected_minimization import system
    from matterweave import GroupTorqueDrive,HeatDrive,NoseHoover,Langevin,AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
    from benchmarks.extxyz_export import motion
    records=[];baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93))),('npt-z',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    for shape in ('point','sphere','body','mixed'):
        reference,state,spring=system(shape);models=[spring,GroupTorqueDrive((.0001,-.0002,.0003)),HeatDrive(.001,every=3)]
        for name,options in baths:
            root=args.out/(shape+'-'+name);root.mkdir(parents=True,exist_ok=True);frames=motion(state,models,options);path=root/'native.xyz'
            with XYZWriter(path,type_labels={1:'C',2:'H'}) as writer:
                for frame in frames:writer.write(frame)
            decoded=list(iter_xyz(path,mass_by_element=(('C',12.),('H',1.))))
            if len(decoded)!=len(frames):raise AssertionError('native XYZ frame count')
            for frame,data in zip(frames,decoded):
                np.testing.assert_array_equal(data.state.positions,frame.positions)
                if data.state.radii is not None or data.state.semiaxes is not None or data.state.cell is not None or any(any(v for v in row) for row in data.state.velocities):raise AssertionError('plain XYZ remains coordinate-only')
            records.append(dict(case=shape+'-'+name,frames=len(frames),centers_exact=True,coordinate_only_import_explicit=True))
    return records


def imported_workflow(args):
    from math import exp
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    root=args.out/'deleted-coordinate-protocol';root.mkdir(parents=True,exist_ok=True);state=State((0,1),(12.,1.),((1.,2.,3.),(2.1,2.,3.)),((0.,)*3,)*2,types=(1,2),step=17);path=root/'input.xyz'
    with XYZWriter(path,type_labels={1:'C',2:'H'}) as writer:writer.write(state)
    (root/'archived-input.xyz').write_bytes(path.read_bytes());source=root/'input.json';payload=json.dumps(dict(version=1,system=dict(file=path.name,format='xyz',mass_by_element=[['C',12.],['H',1.]]),box=[8.,8.,8.],dt=.001,potentials=[dict(style='morse',depth=.2,alpha=1.,length=1.,cutoff=2.)],stages=[dict(name='free',steps=3),dict(name='thermal',steps=4,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n';source.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(source);path.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));target=.2*(exp(-.1)**2-2*exp(-.1));error=abs(frames[0].potential_energy-target)
    if error>1e-15:raise AssertionError('independent Morse energy at imported coordinate state')
    path=root/'protocol.xyz'
    with XYZWriter(path,type_labels={1:'C',2:'H'}) as writer:
        for frame in frames:writer.write(frame)
    decoded=list(iter_xyz(path,mass_by_element=(('C',12.),('H',1.))))
    if len(decoded)!=len(frames):raise AssertionError('protocol XYZ frame count')
    for data,frame in zip(decoded,frames):np.testing.assert_array_equal(data.state.positions,frame.positions)
    saved=root/'phase.npz';save_checkpoint(saved,frames[2]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[2:]):raise AssertionError('deleted XYZ input protocol continuation count')
    for a,b in zip(after,frames[2:]):
        for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if a.pressure_tensor!=b.pressure_tensor or a.potential_energy!=b.potential_energy:raise AssertionError('deleted XYZ input protocol energy/pressure')
    return dict(case='deleted-coordinate-protocol',frames=len(frames),centers_exact=True,coordinate_only_import_explicit=True,exact_deleted_input_checkpoint=True,initial_analytic_morse_energy_error=error)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);records=[]
    for values in product(('point','sphere'),('orthogonal','tilted','partial','open'),('all','half'),('numeric','element','custom','labels'),(False,True)):records.append(source_control(args,*values))
    native=native_controls(args);native.append(imported_workflow(args));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,native_export_controls=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(row['frames'] for row in records),native_controls=len(native),native_frames=sum(row['frames'] for row in native))),flush=True)


if __name__=='__main__':main()

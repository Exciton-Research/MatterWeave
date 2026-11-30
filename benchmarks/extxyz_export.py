#!/usr/bin/env python3
"""Extended XYZ export checked against unchanged source and native physical snapshots."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import (State,Cell,ExtendedXYZWriter,iter_extxyz,read_extxyz,
    iter_lammps_dump,GroupTorqueDrive,HeatDrive,NoseHoover,Langevin,AxisNPT,
    IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT,Morse,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.extxyz_import import compare as source_import,analytic
from benchmarks.mdr import continuation
from tests.test_projected_minimization import system


def source_controls(args,name,cell):
    # The established source deck emits all eight vel/force/mass variants and
    # a separate full-precision custom trace from the same physical states.
    source_import(args,name,cell,save_screen=True);root=args.out/name;raw=list(iter_lammps_dump(root/'raw.dump'));raw=[replace(data,state=replace(data.state,cell=cell)) for data in raw];lines=(root/'raw.dump').read_text().splitlines();forces=[]
    for i,line in enumerate(lines):
        if line.startswith('ITEM: ATOMS'):forces.append(tuple(tuple(map(float,row.split()[-3:])) for row in lines[i+1:i+4]))
    records=[];model=Morse(depth=.4,alpha=1.3,length=1.1,cutoff=1.8)
    for i,(vel,force,mass) in enumerate(product((False,True),repeat=3)):
        source_options={} if mass else dict(mass_by_element=(('C',12.),('H',1.)));source=list(iter_extxyz(root/('d'+str(i)+'.xyz'),**source_options));path=root/('native-d'+str(i)+'.xyz')
        with ExtendedXYZWriter(path,type_elements={1:'C',2:'H'},preserve_ids=True,velocities=vel,forces=force,masses=mass) as writer:
            for data,ref,f in zip(source,raw,forces):writer.write(ref,forces=f,time=float(data.attributes['Time']),potential_energy=float(data.attributes['Potential_energy']))
        native=list(iter_extxyz(path,**source_options));roundoff=0.;physical=0.
        for data,ref,original,f in zip(native,source,raw,forces):
            wanted=replace(original.state,velocities=original.state.velocities if vel else ((0.,)*3,)*3)
            if data.state!=wanted or data.elements!=ref.elements:raise AssertionError('full-precision extended XYZ native physical snapshot')
            for field in ('pos',)+ (('vel',) if vel else ())+(('forces',) if force else ()):
                values=np.asarray(data.properties[field]);rounded=np.asarray([[float(format(value,'.6g')) for value in row] for row in values])
                if not np.array_equal(rounded,ref.properties[field]):raise AssertionError(('source extended XYZ six-digit values',name,i,field))
                roundoff=max(roundoff,float(np.max(abs(values-ref.properties[field]))))
            if force:np.testing.assert_array_equal(data.properties['forces'],f)
            if data.state.cell!=ref.state.cell or data.attributes['Potential_energy']!=format(float(ref.attributes['Potential_energy']),'.17g'):raise AssertionError('source/export reference metadata')
            energy,af=analytic(data.state);result=evaluate(data.state,[model]);physical=max(physical,abs(result.energy-energy),float(np.max(abs(np.asarray(result.forces)-af))),abs(result.energy-float(data.attributes['Potential_energy'])))
        if physical>2e-12 or roundoff>2e-5:raise AssertionError('source physical agreement and documented six-digit output bounds')
        row=dict(case=name+'-d'+str(i),frames=len(native),native_full_precision_exact=True,source_six_digit_values_exact=True,max_source_output_roundoff=roundoff,max_analytic_or_source_energy_error=physical);print(json.dumps(row),flush=True);records.append(row)
    return records


def snapshot(frame):
    mass=frame.settings.masses
    try:masses=tuple(mass)
    except TypeError:masses=(float(mass),)*len(frame.positions)
    constraint=frame.settings.constraints
    return State(range(1,len(frame.positions)+1),masses,frame.positions,frame.velocities,frame.settings.cell or Cell(frame.settings.box),step=frame.step,types=frame.types,charges=frame.charges,radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta,charge_velocities=frame.charge_velocities,removed_dof=len(constraint.bonds) if constraint is not None else 0)


def motion(state,models,options,steps=8):
    return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,radii=state.radii,angular_velocities=state.angular_velocities,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,charge_velocities=state.charge_velocities,potentials=models,dt=.0002,steps=steps,pressure=True,**options))


def native_controls(args):
    records=[];independent=[];baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93))),('npt-z',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('z',)))),('npt-iso',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('npt-aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('npt-tri',dict(npt=TriclinicNPT(.1,.001,.3,1.))),('npt-stress',dict(npt=StressNPT(.1,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.)))))
    for shape in ('point','sphere','body','mixed'):
        reference,state,spring=system(shape);models=[spring,GroupTorqueDrive((.0001,-.0002,.0003)),HeatDrive(.001,every=3)]
        for name,options in baths:
            tag=shape+'-'+name;root=args.out/tag;root.mkdir(parents=True,exist_ok=True);frames=motion(state,models,options);path=root/'native.xyz'
            with ExtendedXYZWriter(path) as writer:
                for frame in frames:writer.write(frame)
            decoded=list(iter_extxyz(path))
            if len(decoded)!=len(frames):raise AssertionError('native exported frame count')
            for frame,data in zip(frames,decoded):
                if data.state!=snapshot(frame):raise AssertionError(('complete native extended XYZ fields',tag,frame.step))
                np.testing.assert_array_equal(data.properties['forces'],frame.forces)
            # Coordinate formats start fresh ensemble variables and force caches.
            # Compare the same fresh start, then checkpoint that imported run.
            after=motion(decoded[-1].state,models,options);reference_after=motion(snapshot(frames[-1]),models,options)
            for a,b in zip(after,reference_after):
                for key in ('positions','velocities','forces','radii','angular_velocities','semiaxes','quaternions','angular_momenta','charges','charge_velocities'):
                    if getattr(a,key) is not None:np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                if a.pressure_tensor!=b.pressure_tensor or a.potential_energy!=b.potential_energy:raise AssertionError('fresh imported dynamics agreement')
            continuation(root/'fresh-import.npz',after,mid=4);row=dict(case=tag,frames=len(frames),native_snapshot_exact=True,fresh_import_dynamics_exact=True,exact_checkpoint_of_fresh_import=True);records.append(row)
        for index,cell in enumerate((None,Cell((4.,5.,6.),(-.2,.1,-.15)),Cell((4.,5.,6.),(.3,-.2,.1),(True,False,True)))):
            state=replace(state,cell=cell,step=17,charge_velocities=(.01,-.02,.03,-.04));path=args.out/(shape+'-literal-'+str(index)+'.xyz')
            with ExtendedXYZWriter(path) as writer:writer.write(state)
            actual=read_extxyz(path).state
            if actual!=replace(state,ids=(1,2,3,4)):raise AssertionError('literal geometry and charge-velocity snapshot')
            independent.append(dict(case='literal-native-physical-state',shape=shape,geometry=index,all_fields_exact=True))
    return records,independent


def extra_native_controls(args):
    from matterweave import ChargeDynamics,ChargeEquilibration
    from matterweave.native import potential_spec
    from matterweave.runfile import read_run
    from matterweave.protocol import run_protocol
    from matterweave.checkpoint import save_checkpoint,restart
    records=[];root=args.out/'dynamic-charges';root.mkdir(parents=True,exist_ok=True);state=State((0,1),(1.,2.),((2.,2.,2.),(3.5,2.,2.)),((.01,.02,.03),(-.01,-.02,-.03)),Cell((8.,)*3),types=(1,2),charges=(.2,-.2),charge_velocities=(.01,-.01));models=[ChargeDynamics(ChargeEquilibration(((1,-1.,8.),(2,1.,8.)),cutoff=3.),mass=.2)];frames=motion(state,models,{});path=root/'native.xyz'
    with ExtendedXYZWriter(path) as writer:
        for frame in frames:writer.write(frame)
    decoded=list(iter_extxyz(path))
    for frame,data in zip(frames,decoded):
        if data.state!=snapshot(frame):raise AssertionError('charge coordinates and velocities survive native export')
    after=motion(decoded[-1].state,models,{});expected=motion(snapshot(frames[-1]),models,{})
    for a,b in zip(after,expected):
        for key in ('positions','velocities','forces','charges','charge_velocities'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        if a.pressure_tensor!=b.pressure_tensor or a.potential_energy!=b.potential_energy:raise AssertionError('fresh imported charge dynamics agreement')
    continuation(root/'fresh-import.npz',after,mid=4);records.append(dict(case='dynamic-charges',frames=len(frames),native_snapshot_exact=True,fresh_import_dynamics_exact=True,exact_checkpoint_of_fresh_import=True))
    from matterweave import Rattle,UniformField
    constraint=Rattle(((0,1,1.),));state=State((0,1),(1.,2.),((2.,2.,2.),(3.,2.,2.)),((.01,.02,.03),)*2,Cell((8.,)*3));models=[UniformField(force=(0.,.001,0.),particles=(0,)),UniformField(force=(0.,-.001,0.),particles=(1,))]
    for name,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('langevin',dict(thermostat=Langevin(.1,.3,93)))):
        tag='constrained-'+name;root=args.out/tag;root.mkdir(parents=True,exist_ok=True);options=dict(options,constraints=constraint);frames=motion(state,models,options);path=root/'native.xyz'
        with ExtendedXYZWriter(path) as writer:
            for frame in frames:writer.write(frame)
        decoded=list(iter_extxyz(path))
        for frame,data in zip(frames,decoded):
            if data.state!=snapshot(frame) or data.state.removed_dof!=1:raise AssertionError('constrained snapshot degree count')
        after=motion(decoded[-1].state,models,options);expected=motion(snapshot(frames[-1]),models,options)
        for a,b in zip(after,expected):
            for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
            if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('fresh constrained import pressure')
        continuation(root/'fresh-import.npz',after,mid=4);records.append(dict(case=tag,frames=len(frames),native_snapshot_exact=True,fresh_import_dynamics_exact=True,exact_checkpoint_of_fresh_import=True))
    root=args.out/'deleted-body-protocol';root.mkdir(parents=True,exist_ok=True);reference,state,spring=system('body');path=root/'input.xyz'
    with ExtendedXYZWriter(path) as writer:writer.write(state)
    (root/'archived-input.xyz').write_bytes(path.read_bytes());source=root/'input.json';payload=json.dumps(dict(version=1,system=dict(file=path.name,format='extxyz'),dt=.0001,potentials=[potential_spec(spring),potential_spec(GroupTorqueDrive((.001,-.002,.003)))],stages=[dict(name='free',steps=3),dict(name='thermal',steps=4,dt=.0002,nvt=dict(temperature=.1,tdamp=.3))]),indent=2)+'\n';source.write_text(payload);(root/'archived-input.json').write_text(payload);run=read_run(source);path.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));export=root/'protocol.xyz'
    with ExtendedXYZWriter(export) as writer:
        for frame in frames:writer.write(frame)
    for frame,data in zip(frames,iter_extxyz(export)):
        if data.state!=snapshot(frame):raise AssertionError('export retains native protocol boundary snapshot')
    saved=root/'phase.npz';save_checkpoint(saved,frames[2]);after=list(restart(saved,steps=None,pressure=True))
    if len(after)!=len(frames[2:]):raise AssertionError('deleted body export input protocol continuation count')
    for a,b in zip(after,frames[2:]):
        for key in ('positions','velocities','forces','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
        if a.pressure_tensor!=b.pressure_tensor:raise AssertionError('deleted body export input protocol pressure phase')
    records.append(dict(case='deleted-body-protocol',frames=len(frames),native_snapshot_exact=True,deleted_input_protocol_exact=True,exact_protocol_checkpoint=True));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);records=[]
    for name,cell in (('orthogonal',Cell((4.,5.,6.))),('triclinic',Cell((4.,5.,6.),(.6,-.4,.3))),('partial',Cell((4.,5.,6.),(.6,-.4,.3),(True,False,True))),('open',Cell((4.,5.,6.),periodic=(False,)*3))):records.extend(source_controls(args,name,cell))
    native,checks=native_controls(args);native.extend(extra_native_controls(args));result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_export_controls=records,native_export_controls=native,independent=checks);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),matched_frames=sum(row['frames'] for row in records),native_controls=len(native),native_frames=sum(row['frames'] for row in native),independent=len(checks),exact_checkpoints_of_fresh_imports=sum(bool(row.get('exact_checkpoint_of_fresh_import')) for row in native),exact_protocol_checkpoints=sum(bool(row.get('exact_protocol_checkpoint')) for row in native))),flush=True)


if __name__=='__main__':main()

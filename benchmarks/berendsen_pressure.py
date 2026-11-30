#!/usr/bin/env python3
"""Source Berendsen cell trajectories, independent pressure law and full cached restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import (BerendsenPressure,Morse,ZeroPair,Cell,State,Evaluation,NoseHoover,Langevin,evaluate,pressure_tensor)
from matterweave.array_md import periodic_md
from matterweave.dumpfile import iter_lammps_dump
from matterweave.native import potential_spec
from matterweave.runfile import read_run
from matterweave.protocol import run_protocol
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from matterweave.checkpoint import save_checkpoint,restart
from tests.test_berendsen_pressure import system,oracle


def continuation(path,frames,mid=4,protocol=False,pressure=True):
    save_checkpoint(path,frames[mid]);tail=list(restart(path,steps=None if protocol else frames[-1].step-frames[mid].step,pressure=pressure));expected=frames[mid:]
    if len(tail)!=len(expected):raise AssertionError('pressure continuation frame count')
    for a,b in zip(tail,expected):
        for name in ('positions','velocities','forces','charges','charge_velocities','radii','angular_velocities','semiaxes','quaternions','angular_momenta','torques'):
            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        np.testing.assert_array_equal(a.settings.box,b.settings.box)
        if a.settings.cell!=b.settings.cell or a.settings.dt!=b.settings.dt or a.settings.potentials!=b.settings.potentials:raise AssertionError('pressure continuation cell/settings')
        if any(getattr(a,k)!=getattr(b,k) for k in ('step','potential_energy','kinetic_energy','rotational_kinetic_energy','pressure_tensor','integrator_state','extended_energy','charge_kinetic_energy','protocol_state')):raise AssertionError('complete pressure physical/force continuation')


MODES=((('x','y','z'),'xyz'),(('x','y','z'),'none'),(('x','y'),'xy'),(('x','z'),'xz'),(('y','z'),'yz'),(('x',),'none'))


def matched(args):
    records=[];steps=12
    for index,(mode,ramp,interacting,partial,modulus,dt) in enumerate(product(MODES,(False,True),(False,True),(False,True),(.7,10.),(.001,.004))):
        axes,couple=mode;root=args.out/('source-'+str(index));root.mkdir(parents=True,exist_ok=True);s=system();s=replace(s,cell=replace(s.cell,periodic=(True,False,True))) if axes==('x',) else s;first,last=(.02,-.03) if ramp else (.05,.05);p=BerendsenPressure(first,.2,modulus=modulus,axes=axes,couple=couple,final_pressure=last if ramp else None,ramp_steps=steps if ramp else None,dilate_particles=(0,1) if partial else None);pair=Morse(.2,1.3,1.1,3.5) if interacting else ZeroPair(3.5);write_data(root/'system.data',s,{});control=' '.join(axis+' '+str(first)+' '+str(last)+' .2' for axis in axes)+' couple '+couple+' modulus '+str(modulus)+(' dilate partial' if partial else '');commands=['units lj','atom_style full','boundary '+' '.join('p' if value else 'f' for value in s.cell.periodic),'read_data system.data','pair_style morse 3.5' if interacting else 'pair_style zero 3.5','pair_coeff * * .2 1.3 1.1' if interacting else 'pair_coeff * *','group selected id 1 2','fix motion all nve','fix pressure '+('selected' if partial else 'all')+' press/berendsen '+control,'timestep '+str(dt),'thermo 1','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id type mass xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run '+str(steps)];thermo=run_source(args,root,commands,10);source=list(iter_lammps_dump(root/'owners.dump'));forces=dump_rows(root/'owners.dump',4);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[pair,p],dt=dt,steps=steps,pressure=True));maximum=np.zeros(7);phase_difference=0.
        for expected,raw,values,frame in zip(source,forces,thermo,frames):
            maximum=np.maximum(maximum,(float(np.max(abs(np.asarray(expected.state.positions)-frame.positions))),float(np.max(abs(np.asarray(expected.state.velocities)-frame.velocities))),float(np.max(abs(raw[:,-3:]-frame.forces))),abs(frame.potential_energy-values[1]),abs(frame.kinetic_energy-values[2]),float(np.max(abs(np.asarray(expected.state.cell.lengths)-frame.settings.box))),float(np.max(abs(np.asarray(frame.pressure_tensor)-values[4:])))))
            if interacting and frame.step:
                physical=State(s.ids,s.masses,frame.positions,frame.velocities,expected.state.cell,types=s.types);phase_difference=max(phase_difference,abs(evaluate(physical,(pair,)).energy-frame.potential_energy))
        if len(frames)!=13 or len(source)!=13 or max(maximum)>3e-12:raise AssertionError(('source Berendsen pressure',index,maximum))
        if interacting and phase_difference<1e-8:raise AssertionError('cached force-phase fixture must differ from a fresh post-remap evaluation')
        continuation(root/'phase.npz',frames,mid=4);payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,periodic=s.cell.periodic,potentials=[potential_spec(pair),potential_spec(p)],dt=dt,steps=steps);(root/'native-input.json').write_text(json.dumps(payload,indent=2)+'\n');record=dict(case=root.name,axes=axes,couple=couple,ramp=ramp,interacting=interacting,partial=partial,modulus=modulus,dt=dt,source_frames=len(source),**dict(zip(('position_error','velocity_error','force_error','energy_error','kinetic_error','cell_error','pressure_error'),map(float,maximum))),fresh_post_remap_energy_difference=phase_difference,exact_checkpoint=True);print(json.dumps(record),flush=True);records.append(record)
    return records


def independent(args):
    records=[];s=system();result=Evaluation(-.5,((0.,)*3,)*4,(.6,.3,.9,.1,.2,.3))
    for couple,partial,dt in product(('none','xyz','xy','xz','yz'),(False,True),(.001,.004)):
        p=BerendsenPressure(.15,.3,modulus=1.7,couple=couple,dilate_particles=(0,1) if partial else None);response=p.response(s,result,dt);positions,lengths=oracle(s,result,p,dt);error=max(float(np.max(abs(np.asarray(response.state.positions)-positions))),float(np.max(abs(np.asarray(response.state.cell.lengths)-lengths))))
        if error>3e-15:raise AssertionError('100-digit pressure law/cell remap')
        records.append(dict(couple=couple,partial=partial,dt=dt,decimal_error=error))
    s=State((0,1),(1e-200,1.),((0.,)*3,)*2,((1e-50,0.,0.),(0.,)*3),Cell((1e100,)*3));p=BerendsenPressure(0.,1.,modulus=1.,axes=('x',),couple='none',dilate_particles=(0,));response=p.response(s,Evaluation(0.,((0.,)*3,)*2,(0.,)*6),1e300)
    with localcontext() as context:
        context.prec=500;D=Decimal;expected=D(1e300)*D(1e-200)*D(1e-50)**2/(6*D(1e100)**2);relative=abs(response.state.positions[1][0]/float(expected)-1)
    if relative>3e-15 or not response.state.positions[1][0]>0:raise AssertionError('finite dimensional pressure increment lost')
    records.append(dict(case='finite origin shift despite rounded unit dilation',dilation=response.dilation,inactive_shift=response.state.positions[1][0],relative_error=relative));return records


def native_controls(args):
    records=[];s=system()
    for geometry,bath,observed in product(('point','sphere','body'),('nve','nvt','langevin'),(False,True)):
        extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if geometry=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4) if geometry=='body' else {};options=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(thermostat=Langevin(.01,.3,819)) if bath=='langevin' else {};p=BerendsenPressure(.02,.2,modulus=1.,final_pressure=-.03,ramp_steps=12,dilate_particles=(0,1));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[Morse(.2,1.3,1.1,3.5),p],dt=.001,steps=12,pressure=observed,**extra,**options));root=args.out/('native-'+str((geometry,bath,observed)));root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=4,pressure=observed);records.append(dict(case=root.name,frames=len(frames),exact_checkpoint=True))
    for geometry in ('point','sphere','body'):
        root=args.out/('protocol-'+geometry);root.mkdir(parents=True,exist_ok=True);payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[potential_spec(Morse(.2,1.3,1.1,3.5)),potential_spec(BerendsenPressure(.02,.2,modulus=1.,final_pressure=-.03,ramp_steps=7))],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])
        if geometry=='sphere':payload.update(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4)
        if geometry=='body':payload.update(semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4)
        path=root/'run.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);path.rename(root/'archived-run.json');frames=list(run_protocol(run,pressure=True))
        for mid in (2,3,4,6):continuation(root/('phase-'+str(mid)+'.npz'),frames,mid=mid,protocol=True)
        records.append(dict(case=root.name,frames=len(frames),original_input_deleted=True,exact_checkpoints=4))
    return records


def source_dof_audits(args):
    records=[];s=State((0,),(1.,),((1.,1.,1.),),((.4,.2,.1),),Cell((8.,9.,10.)))
    for corrected in (False,True):
        root=args.out/('source-one-owner-dof-'+str(corrected));root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s,{});commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero 3.5','pair_coeff * *','fix motion all nve','fix pressure all press/berendsen iso 0 0 .2 modulus 1']+(['compute_modify pressure_temp extra/dof 0'] if corrected else [])+['timestep .003','thermo 1','thermo_style custom step vol pxx pyy pzz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id type mass xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,5);actual=list(iter_lammps_dump(root/'owners.dump'))[-1].state;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[ZeroPair(3.5),BerendsenPressure(0.,.2,modulus=1.)],dt=.003,steps=1,pressure=True));error=float(np.max(abs(np.asarray(actual.cell.lengths)-frames[-1].settings.box)));change=float(np.max(abs(np.asarray(actual.cell.lengths)-s.cell.lengths)))
        if corrected and error>3e-14 or not corrected and change!=0.:raise AssertionError('actual source single-owner scalar-temperature convention')
        records.append(dict(corrected_extra_dof=corrected,source_cell_change=change,native_source_cell_difference=error,interpretation='source default scalar temperature has zero DOF for one owner; native uses the full mechanical kinetic pressure'))
    return records


def source_image_audit(args):
    root=args.out/'source-partial-image-audit';root.mkdir(parents=True,exist_ok=True);s=system();s=replace(s,positions=tuple((row[0]+(s.cell.lengths[0] if i==2 else 0.),row[1],row[2]) for i,row in enumerate(s.positions)));write_data(root/'system.data',s,{});commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style morse 3.5','pair_coeff * * .2 1.3 1.1','group selected id 1 2','fix motion all nve','fix pressure selected press/berendsen iso .05 .05 .2 modulus 1 dilate partial','timestep .003','thermo 1','thermo_style custom step pe pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id type mass xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,8);source=list(iter_lammps_dump(root/'owners.dump'))[-1].state;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[Morse(.2,1.3,1.1,3.5),BerendsenPressure(.05,.2,modulus=1.,dilate_particles=(0,1))],dt=.003,steps=1,pressure=True));native=frames[-1];difference=source.positions[2][0]-native.positions[2,0];change=native.settings.box[0]-s.cell.lengths[0]
    if abs(difference-change)>3e-14 or abs(difference)<1e-5:raise AssertionError('actual source partial-image convention audit')
    return dict(inactive_owner=2,initial_image_x=1,source_native_unwrapped_difference=float(difference),cell_length_change=float(change),identity_error=float(abs(difference-change)),interpretation='native retains continuous unwrapped inactive coordinates; source reconstructs stored image counters using the resized cell')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);analytic=independent(args);native=native_controls(args);audits=source_dof_audits(args);image=source_image_audit(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,native=native,source_dof_audits=audits,source_image_audit=image);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),independent_controls=len(analytic),native_controls=len(native),source_dof_audits=len(audits),source_image_audits=1,exact_checkpoints=len(source)+len(native)-3+12)),flush=True)


if __name__=='__main__':main()

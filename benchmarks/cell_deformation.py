#!/usr/bin/env python3
"""Matched prescribed cell/tilt rates, affine geometry, baths and cached continuation."""

import argparse
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import CellDeformation,Morse,ZeroPair,Cell,State,NoseHoover,Langevin,evaluate
from matterweave.array_md import periodic_md
from matterweave.dumpfile import iter_lammps_dump
from matterweave.native import potential_spec
from matterweave.runfile import read_run
from matterweave.protocol import run_protocol
from benchmarks.native_physics import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.berendsen_pressure import continuation
from tests.test_berendsen_pressure import system
from tests.test_cell_deformation import oracle


MODES=(
    ((('x','vel',.2),),()),
    ((('x','vel',.2),('y','vel',-.1),('z','vel',.05)),()),
    ((('x','trate',.02),('y','trate',-.01),('z','trate',-.01)),()),
    ((),(('xy','vel',.07),)),
    ((),(('xy','vel',.07),('xz','vel',-.03),('yz','vel',.02))),
    ((),(('xy','trate',.02),)),
    ((('x','vel',.2),('z','trate',-.02)),(('xy','vel',.07),('yz','vel',-.03))),
    ((),(('xy','trate',.02),('xz','trate',-.03),('yz','trate',.04))))


def sample(mode,skew):
    s=system();has_true_tilt=any(style=='trate' for _,style,_ in mode[1]);tilts=(.3,-.2,.1) if skew else (.15,-.1,.05) if has_true_tilt else (0.,)*3;return replace(s,cell=replace(s.cell,tilts=tilts))


def matched(args,modes=None,control_factory=None,source_preamble=None,sample_factory=None):
    records=[];steps=12;modes=MODES if modes is None else modes
    for index,(mode,skew,remap,partial,interacting,dt) in enumerate(product(modes,(False,True),('x','none'),(False,True),(False,True),(.001,.004))):
        root=args.out/('source-'+str(index));root.mkdir(parents=True,exist_ok=True);s=sample(mode,skew) if sample_factory is None else sample_factory(mode,skew);p=CellDeformation.from_state(s,*mode,remap=remap,particles=(0,1) if partial else None);pair=Morse(.2,1.3,1.1,3.5) if interacting else ZeroPair(3.5);write_data(root/'system.data',s,{});control=' '.join(name+' '+style+' '+str(rate) for name,style,rate in (*p.axial_rates,*p.tilt_rates));p,control=control_factory(s,mode,remap,partial,dt,steps) if control_factory is not None else (p,control);commands=['units lj','atom_style full','boundary p p p','read_data system.data']+(['change_box all triclinic'] if not any(s.cell.tilts) else [])+['pair_style morse 3.5' if interacting else 'pair_style zero 3.5','pair_coeff * * .2 1.3 1.1' if interacting else 'pair_coeff * *','group selected id 1 2','fix motion all nve','fix deformation '+('selected' if partial else 'all')+' deform 1 '+control+' units box remap '+remap+' flip no','timestep '+str(dt),'thermo 1','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id type mass xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run '+str(steps)];commands[commands.index('fix motion all nve')+1:commands.index('fix motion all nve')+1]=source_preamble(p) if source_preamble is not None else [];thermo=run_source(args,root,commands,10);source=list(iter_lammps_dump(root/'owners.dump'));forces=dump_rows(root/'owners.dump',4);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[pair,p],dt=dt,steps=steps,pressure=True));maximum=np.zeros(7);phase_difference=0.
        for expected,raw,values,frame in zip(source,forces,thermo,frames):
            maximum=np.maximum(maximum,(float(np.max(abs(np.asarray(expected.state.positions)-frame.positions))),float(np.max(abs(np.asarray(expected.state.velocities)-frame.velocities))),float(np.max(abs(raw[:,-3:]-frame.forces))),abs(frame.potential_energy-values[1]),abs(frame.kinetic_energy-values[2]),float(np.max(abs(np.asarray(expected.state.cell.lengths+expected.state.cell.tilts)-tuple(frame.settings.cell.lengths+frame.settings.cell.tilts)))),float(np.max(abs(np.asarray(frame.pressure_tensor)-values[4:])))))
            if interacting and frame.step:phase_difference=max(phase_difference,abs(evaluate(State(s.ids,s.masses,frame.positions,frame.velocities,frame.settings.cell,types=s.types),(pair,)).energy-frame.potential_energy))
        if len(frames)!=13 or len(source)!=13 or max(maximum)>3e-12:raise AssertionError(('source cell deformation',index,maximum))
        continuation(root/'phase.npz',frames,mid=4);payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,potentials=[potential_spec(pair),potential_spec(p)],dt=dt,steps=steps);(root/'native-input.json').write_text(json.dumps(payload,indent=2)+'\n');record=dict(case=root.name,volume_axes=getattr(p,'volume_axes',()),axial=getattr(p,'axial_rates',getattr(p,'axial',())),tilt=getattr(p,'tilt_rates',getattr(p,'tilt',getattr(p,'shear_rates',()))),skew=skew,remap=remap,partial=partial,interacting=interacting,dt=dt,source_frames=len(source),**dict(zip(('position_error','velocity_error','force_error','energy_error','kinetic_error','cell_error','pressure_error'),map(float,maximum))),fresh_post_remap_energy_difference=phase_difference,exact_checkpoint=True);print(json.dumps(record),flush=True);records.append(record)
    return records


def independent(args):
    records=[]
    for index,(mode,remap,partial) in enumerate(product(MODES,('x','none'),(False,True))):
        s=sample(mode,True);p=CellDeformation(*mode,remap=remap,particles=(0,1) if partial else None);actual=p.response(s,.004).state;positions,lengths,tilts=oracle(s,p,.004);error=max(float(np.max(abs(np.asarray(actual.positions)-positions))),float(np.max(abs(np.asarray(actual.cell.lengths+actual.cell.tilts)-tuple(lengths+tilts)))))
        if error>3e-15:raise AssertionError('100-digit affine/partial deformation law')
        records.append(dict(case=index,remap=remap,partial=partial,decimal_error=error))
    s=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1e300,1e-100,1e-100)));p=CellDeformation((('x','trate',1e-300),),remap='none');response=p.response(s,1e-300);relative=abs(response.state.positions[0][0]/5e-301-1.)
    if relative>4e-15 or not response.state.positions[0][0]>0.:raise AssertionError('finite dimensional true-rate increment')
    records.append(dict(case='finite near-unit true-rate origin shift',inactive_shift=response.state.positions[0][0],relative_error=relative));return records


def native_controls(args,control=None,observer=None,operators=None):
    records=[];s=system();p=control if control is not None else CellDeformation((('x','vel',.2),('z','trate',-.02)),(('xy','vel',.07),('yz','vel',-.03)),particles=(0,1));operators=(p,) if operators is None else tuple(operators)
    for geometry,bath,observed in product(('point','sphere','body'),('nve','nvt','langevin'),(False,True)):
        extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if geometry=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4) if geometry=='body' else {};options=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(thermostat=Langevin(.01,.3,819)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[Morse(.2,1.3,1.1,3.5),*operators],dt=.001,steps=12,pressure=observed,**extra,**options));root=args.out/('native-'+str((geometry,bath,observed)));root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=4,pressure=observed);records.append(dict(case=root.name,frames=len(frames),exact_checkpoint=True,**(dict(observations=[observer(f) for f in frames]) if observer is not None else {})))
    for geometry in ('point','sphere','body'):
        root=args.out/('protocol-'+geometry);root.mkdir(parents=True,exist_ok=True);payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[potential_spec(Morse(.2,1.3,1.1,3.5)),*(potential_spec(operation) for operation in operators)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])
        if geometry=='sphere':payload.update(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4)
        if geometry=='body':payload.update(semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4)
        path=root/'run.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);path.rename(root/'archived-run.json');frames=list(run_protocol(run,pressure=True))
        for mid in (2,3,4,6):continuation(root/('phase-'+str(mid)+'.npz'),frames,mid=mid,protocol=True)
        records.append(dict(case=root.name,frames=len(frames),original_input_deleted=True,exact_checkpoints=4,**(dict(observations=[observer(f) for f in frames]) if observer is not None else {})))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);analytic=independent(args);native=native_controls(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['source_frames'] for row in source),independent_controls=len(analytic),native_controls=len(native),exact_checkpoints=len(source)+len(native)-3+12)),flush=True)


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Source flow-aware rescaling/relaxation, action laws and complete continuation."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np

from matterweave import (CellFlow,FlowTemperatureControl,TemperatureRescale,
    BerendsenTemperature,Morse,ZeroPair,flow_kinetics)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.cell_deformation import native_controls
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.native_physics import write_data
from benchmarks.berendsen_pressure import continuation
from tests.test_berendsen_pressure import system
from tests.test_flow_thermal import snapshot


def controller(mode,partial,internal,ramp):
    options=dict(particles=(0,1) if partial else None,axes=(True,False,True) if internal=='partial' else (True,)*3,remove_com=internal=='com')
    if ramp:options.update(final_temperature=.05,ramp_steps=12)
    return TemperatureRescale(.03,every=2,window=.0001,fraction=.7,**options) if mode=='rescale' else BerendsenTemperature(.03,.1,**options)


def matched(args):
    records=[]
    for index,(mode,first,skew,partial,internal,interacting,dt,ramp,remap) in enumerate(product(('rescale','berendsen'),(False,True),(False,True),(False,True),('plain','partial','com'),(False,True),(.001,.004),(False,True),('x','none'))):
        root=args.out/('source-'+str(index));root.mkdir(parents=True,exist_ok=True);s=system();s=replace(s,cell=replace(s.cell,tilts=(.3,-.2,.1) if skew else (0.,)*3));flow=CellFlow(shear_rates=(.015,-.007,.011),remap=remap);control=controller(mode,partial,internal,ramp);bath=FlowTemperatureControl(control,flow);operators=[flow,bath] if first else [bath,flow];pair=Morse(.2,1.3,1.1,3.5) if interacting else ZeroPair(3.5);write_data(root/'system.data',s,{});base='temp' if internal=='plain' else 'temp/partial 1 0 1' if internal=='partial' else 'temp/com';last='.05' if ramp else '.03';deform='fix deformation all deform 1 x trate 0 y trate 0 z trate 0 xy erate/rescale .015 xz erate/rescale -.007 yz erate/rescale .011 units box remap '+remap+' flip no';couple='fix bath selected '+('temp/rescale 2 .03 '+last+' .0001 .7' if mode=='rescale' else 'temp/berendsen .03 '+last+' .1');actions=[deform,couple] if first else [couple,deform];commands=['units lj','atom_style full','boundary p p p','read_data system.data']+(['change_box all triclinic'] if not skew else [])+['pair_style morse 3.5' if interacting else 'pair_style zero 3.5','pair_coeff * * .2 1.3 1.1' if interacting else 'pair_coeff * *','group selected id 1 2' if partial else 'group selected union all','fix motion all nve','compute internal selected '+base,'compute action selected temp/deform temp internal','compute completed_internal selected '+base,'compute completed selected temp/deform temp completed_internal',*actions,'fix_modify bath temp action','timestep '+str(dt),'thermo 1','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz c_completed c_completed[1] c_completed[2] c_completed[3] c_completed[4] c_completed[5] c_completed[6] lx ly lz xy xz yz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id type mass xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 12'];rows=run_source(args,root,commands,23);source=dump_rows(root/'owners.dump',4);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[pair,*operators],dt=dt,steps=12,pressure=True));maximum=np.zeros(9)
        if len(rows)!=13 or len(source)!=13:raise AssertionError('source trajectory frame count')
        for raw,values,frame in zip(source,rows,frames):
            state=snapshot(frame);thermal=flow_kinetics(state,flow,ids=control.particles,axes=control.axes,remove_com=control.remove_com);maximum=np.maximum(maximum,(float(np.max(abs(np.asarray(state.positions)-raw[:,3:6]))),float(np.max(abs(np.asarray(state.velocities)-raw[:,6:9]))),float(np.max(abs(frame.forces-raw[:,9:12]))),abs(frame.potential_energy-values[1]),abs(frame.kinetic_energy-values[2]),abs(frame.settings.cell.volume-values[3]),float(np.max(abs(np.asarray(frame.pressure_tensor)-values[4:10]))),max(abs(thermal.temperature-values[10]),float(np.max(abs(np.asarray(thermal.tensor)-values[11:17])))),float(np.max(abs(np.asarray(frame.settings.cell.lengths+frame.settings.cell.tilts)-values[17:23])))))
        if np.max(maximum)>3e-12:raise AssertionError('matched source flow thermostat trajectories and completed thermal observation')
        continuation(root/'phase.npz',frames,mid=4);payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,potentials=[potential_spec(pair),*(potential_spec(p) for p in operators)],dt=dt,steps=12);(root/'native-input.json').write_text(json.dumps(payload,indent=2)+'\n');record=dict(case=root.name,mode=mode,cell_first=first,skew=skew,partial=partial,internal=internal,interacting=interacting,dt=dt,ramp=ramp,remap=remap,source_frames=len(rows),**dict(zip(('position_error','velocity_error','force_error','energy_error','kinetic_error','volume_error','pressure_error','thermal_error','cell_error'),map(float,maximum))),exact_checkpoint=True);print(json.dumps(record),flush=True);records.append(record)
    return records


def independent(args):
    records=[];D=Decimal;s=replace(system(),step=2);flow=CellFlow((.02,-.015,-.005),(.015,-.007,.011))
    for index,(mode,partial,internal,ramp,dt) in enumerate(product(('rescale','berendsen'),(False,True),('plain','partial','com'),(False,True),(.001,.004))):
        control=controller(mode,partial,internal,ramp);p=FlowTemperatureControl(control,flow);r=p.response(s,dt);before=flow_kinetics(s,flow,ids=control.particles,axes=control.axes,remove_com=control.remove_com)
        with localcontext() as context:
            context.prec=100;target=D(.03)+(D(.05)-D(.03))*D(2)/D(12) if ramp else D(.03);weight=D(.7) if mode=='rescale' else D(dt)/D(.1);effective=(1-weight)*D(before.temperature)+weight*target;factor=(effective/D(before.temperature)).sqrt();positions=s.positions;gradient=flow.velocity_gradient;lengths=s.cell.lengths;expected=[]
            for i,(pid,v) in enumerate(zip(s.ids,s.velocities)):
                if control.particles is not None and pid not in control.particles:expected.append(v);continue
                bias=tuple(sum(D(positions[i][j])*D(gradient[j][k]) for j in range(k,3))-D(lengths[k])*D(gradient[k][k])/2 for k in range(3));expected.append(tuple(float(b+D(c)+factor*D(u)) if active else value for b,c,u,active,value in zip(bias,before.center_velocity,before.thermal_velocities[i],before.axes,v)))
        error=max(abs(r.effective_temperature-float(effective)),abs(r.factor-float(factor)),float(np.max(abs(np.asarray(r.state.velocities)-expected))))
        if error>3e-15:raise AssertionError('independent 100-digit flow temperature action law')
        records.append(dict(case=index,mode=mode,internal=internal,partial=partial,ramp=ramp,dt=dt,decimal_error=error))
    return records


def native(args):
    records=[]
    for mode,first in product(('rescale','berendsen'),(False,True)):
        out=args.out/('native-'+mode+'-'+str(first));out.mkdir(parents=True,exist_ok=True);flow=CellFlow(shear_rates=(.015,-.007,.011),remap='none');bath=FlowTemperatureControl(controller(mode,True,'com',True),flow);operators=[flow,bath] if first else [bath,flow];records.extend(native_controls(SimpleNamespace(out=out),operators=operators))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);analytic=independent(args);controls=native(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,native=controls);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(r['source_frames'] for r in source),independent_controls=len(analytic),native_controls=len(controls),exact_checkpoints=len(source)+120)),flush=True)


if __name__=='__main__':main()

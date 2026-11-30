#!/usr/bin/env python3
"""Flow-aware CSVR/CSLD cooling, conditional laws and isolated source bias audits."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from math import exp
from pathlib import Path
import platform
import re
from types import SimpleNamespace

import numpy as np

from matterweave import (CellFlow,FlowTemperatureControl,CanonicalVelocityRescale,CSLDTemperature,
    Morse,ZeroPair,flow_kinetics,flow_velocity_bias)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from benchmarks.cell_deformation import native_controls
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.native_physics import write_data
from benchmarks.berendsen_pressure import continuation
from benchmarks.canonical_rescale import moment_check
from tests.test_berendsen_pressure import system
from tests.test_flow_thermal import snapshot


CLASSES=(CanonicalVelocityRescale,CSLDTemperature)


def matched(args):
    records=[];cases=(row for row in product(CLASSES,(False,True),(False,True),(False,True),('plain','partial','com'),(False,True),(.001,.004),('x','none')) if row[0] is not CSLDTemperature or row[4]!='com')
    for index,(cls,first,skew,partial,internal,interacting,dt,remap) in enumerate(cases):
        root=args.out/('source-'+str(index));root.mkdir(parents=True,exist_ok=True);s=system();s=replace(s,cell=replace(s.cell,tilts=(.3,-.2,.1) if skew else (0.,)*3));flow=CellFlow(shear_rates=(.015,-.007,.011),remap=remap);control=cls(0.,.1,719,particles=(0,1) if partial else None,axes=(True,False,True) if internal=='partial' else (True,)*3,remove_com=internal=='com');bath=FlowTemperatureControl(control,flow);operators=[flow,bath] if first else [bath,flow];pair=Morse(.2,1.3,1.1,3.5) if interacting else ZeroPair(3.5);write_data(root/'system.data',s,{});base='temp' if internal=='plain' else 'temp/partial 1 0 1' if internal=='partial' else 'temp/com';deform='fix deformation all deform 1 x trate 0 y trate 0 z trate 0 xy erate/rescale .015 xz erate/rescale -.007 yz erate/rescale .011 units box remap '+remap+' flip no';couple='fix bath selected temp/'+('csvr' if cls is CanonicalVelocityRescale else 'csld')+' 0 0 .1 271828';actions=[deform,couple] if first else [couple,deform];commands=['units lj','atom_style full','boundary p p p','read_data system.data']+(['change_box all triclinic'] if not skew else [])+['pair_style morse 3.5' if interacting else 'pair_style zero 3.5','pair_coeff * * .2 1.3 1.1' if interacting else 'pair_coeff * *','group selected id 1 2' if partial else 'group selected union all','fix motion all nve','compute internal selected '+base,'compute action selected temp/deform temp internal','compute complete_internal selected '+base,'compute completed selected temp/deform temp complete_internal',*actions,'fix_modify bath temp action','timestep '+str(dt),'thermo 1','thermo_style custom step pe ke vol pxx pyy pzz pxy pxz pyz c_completed c_completed[1] c_completed[2] c_completed[3] c_completed[4] c_completed[5] c_completed[6] lx ly lz xy xz yz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id type mass xu yu zu vx vy vz fx fy fz','dump_modify owners sort id format float %.17g','run 12'];rows=run_source(args,root,commands,23);raw=dump_rows(root/'owners.dump',4);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[pair,*operators],dt=dt,steps=12,pressure=True));maximum=np.zeros(9)
        if len(rows)!=13 or len(raw)!=13:raise AssertionError('flow stochastic source frame count')
        for values,owners,frame in zip(rows,raw,frames):
            state=snapshot(frame);thermal=flow_kinetics(state,flow,ids=control.particles,axes=control.axes,remove_com=control.remove_com);maximum=np.maximum(maximum,(float(np.max(abs(frame.positions-owners[:,3:6]))),float(np.max(abs(frame.velocities-owners[:,6:9]))),float(np.max(abs(frame.forces-owners[:,9:12]))),abs(frame.potential_energy-values[1]),abs(frame.kinetic_energy-values[2]),abs(frame.settings.cell.volume-values[3]),float(np.max(abs(np.asarray(frame.pressure_tensor)-values[4:10]))),max(abs(thermal.temperature-values[10]),float(np.max(abs(np.asarray(thermal.tensor)-values[11:17])))),float(np.max(abs(np.asarray(frame.settings.cell.lengths+frame.settings.cell.tilts)-values[17:23])))))
        if np.max(maximum)>3e-12:raise AssertionError('matched zero-bath flow stochastic trajectory')
        continuation(root/'phase.npz',frames,mid=4);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,potentials=[potential_spec(pair),*(potential_spec(p) for p in operators)],dt=dt,steps=12),indent=2)+'\n');record=dict(case=root.name,mode='csvr' if cls is CanonicalVelocityRescale else 'csld',cell_first=first,skew=skew,partial=partial,internal=internal,interacting=interacting,dt=dt,remap=remap,target=0.,source_frames=len(rows),**dict(zip(('position_error','velocity_error','force_error','energy_error','kinetic_error','volume_error','pressure_error','thermal_error','cell_error'),map(float,maximum))),exact_checkpoint=True);print(json.dumps(record),flush=True);records.append(record)
    return records


def conditional(energies,cls,old,target,ratio,dof,dimension):
    c=exp(-ratio)
    if cls is CanonicalVelocityRescale:
        a=(1-c)*target/2;noncentral=c*old/a;mean=c*old+(1-c)*dof*target/2;variance=2*a*a*(dof+2*noncentral);fourth=48*a**4*(dof+4*noncentral)+3*variance*variance
    else:
        q=(1-c*c)*dof*target/2;mean=c*c*old+q;variance=4*c*c*old*q/dimension;fourth=3*variance*variance*dimension/(dimension+2)
    return moment_check(energies,mean,variance,fourth)


def statistics(args):
    records=[];count=2048;dt=.01;target=.03;tau=.1
    for cls,rate,internal in product(CLASSES,(.015,2.),('plain','partial','com')):
        s=replace(system(),step=1);flow=CellFlow(shear_rates=(rate,0.,0.));bias=flow_velocity_bias(s,flow);s=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,offset)) for row,offset in zip(s.velocities,bias)));options=dict(axes=(True,False,True) if internal=='partial' else (True,)*3,remove_com=internal=='com');before=flow_kinetics(s,flow,**options);energies=[FlowTemperatureControl(cls(target,tau,index+1,**options),flow).response(s,dt).after.energy for index in range(count)];dimension=sum(options['axes'])*(len(s.ids)-int(options['remove_com']));record=dict(case=cls.__name__+'-'+str(rate)+'-'+internal,mode=cls.__name__,rate=rate,internal=internal,**conditional(energies,cls,before.energy,target,dt/tau,before.degrees_of_freedom,dimension));root=args.out/record['case'];root.mkdir(parents=True,exist_ok=True);(root/'native.json').write_text(json.dumps(dict(energies=energies,statistics=record),indent=2)+'\n');print(json.dumps(record),flush=True);records.append(record)
    root=args.out/'source-csvr-conditional';root.mkdir(parents=True,exist_ok=True);s=system();s=replace(s,cell=replace(s.cell,tilts=(.3,0.,0.)),velocities=tuple((2*row[1]+.1,0.,0.) for row in s.positions));flow=CellFlow(shear_rates=(2.,0.,0.));before=flow_kinetics(s,flow);write_data(root/'system.data',s,{});commands=['units lj','atom_style full','atom_modify sort 0 0','boundary p p p','read_data system.data','pair_style zero .001','pair_coeff * *','neighbor .001 nsq','fix motion all nve','fix deformation all deform 1 x trate 0 y trate 0 z trate 0 xy erate/rescale 2 xz erate/rescale 0 yz erate/rescale 0 units box remap none flip no','compute internal all temp','compute action all temp/deform temp internal','compute complete_internal all temp','compute completed all temp/deform temp complete_internal','fix bath all temp/csvr .03 .03 .1 271828','fix_modify bath temp action','variable streamx atom 2*y+0.1','timestep .01','thermo 1','thermo_style custom step c_completed','thermo_modify norm no format float %.17g','variable sample loop '+str(count),'label sample','velocity all set v_streamx 0 0 units box','run 1 post no','print "FLOW_SAMPLE $(4.5*c_completed:%.17g)"','next sample','jump SELF sample'];run_source(args,root,commands,2);source=[float(v) for v in re.findall(r'^FLOW_SAMPLE ([^\n]+)',(root/'screen.txt').read_text(),re.M)];native=[FlowTemperatureControl(CanonicalVelocityRescale(target,tau,index+1),flow).response(replace(s,step=1),dt).after.energy for index in range(count)]
    if len(source)!=count:raise AssertionError('source conditional flow sample count')
    record=dict(case=root.name,source=conditional(source,CanonicalVelocityRescale,before.energy,target,dt/tau,before.degrees_of_freedom,12),native=conditional(native,CanonicalVelocityRescale,before.energy,target,dt/tau,before.degrees_of_freedom,12),source_native_random_streams_differ=True);(root/'statistics.json').write_text(json.dumps(dict(source_energies=source,native_energies=native,statistics=record),indent=2)+'\n');print(json.dumps(record),flush=True);records.append(record);return records


def independent(args):
    records=[];D=Decimal;s=replace(system(),step=2);flow=CellFlow((.02,-.015,-.005),(.015,-.007,.011))
    for index,(cls,partial,com,dt) in enumerate(product(CLASSES,(False,True),(False,True),(.001,.004))):
        control=cls(.03,.1,719,particles=(0,1) if partial else None,axes=(True,False,True) if partial else (True,)*3,remove_com=com);r=FlowTemperatureControl(control,flow).response(s,dt)
        with localcontext() as context:
            context.prec=100;c=(-D(dt)/D(.1)).exp()
            if cls is CanonicalVelocityRescale:
                a=(1-c)*D(.03)/2;first=(c*D(r.before.energy)).sqrt()+a.sqrt()*D(r.gaussian);expected=first*first+a*D(r.chi_square);error=abs(r.after.energy-float(expected))
            else:
                expected=(1-c*c)*D(r.before.degrees_of_freedom)*D(.03)/2;zero=replace(s,velocities=flow_velocity_bias(s,flow));noise=FlowTemperatureControl(control,flow).response(zero,dt);error=abs(noise.after.energy-float(expected))
        if error>3e-15:raise AssertionError('100-digit flow stochastic energy transition')
        records.append(dict(case=index,mode=cls.__name__,partial=partial,remove_com=com,dt=dt,decimal_error=error))
    return records


def source_audits(args):
    records=[];flow=CellFlow(shear_rates=(2.,0.,0.),remap='none');s=system();s=replace(s,cell=replace(s.cell,tilts=(.3,0.,0.)))
    for mode,seed in product(('noise-normalization','zero-bath-com'),range(8181,8189)):
        root=args.out/('source-audit-'+mode+'-'+str(seed));root.mkdir(parents=True,exist_ok=True);com=mode=='zero-bath-com';target=0. if com else .03;initial=replace(s,velocities=tuple((2*row[1]+(.1 if com else 0.),.2 if com else 0.,.3 if com else 0.) for row in s.positions));write_data(root/'system.data',initial,{});base='temp/com' if com else 'temp';commands=['units lj','atom_style full','boundary p p p','read_data system.data','pair_style zero 3.5','pair_coeff * *','fix motion all nve','fix deformation all deform 1 x trate 0 y trate 0 z trate 0 xy erate/rescale 2 xz erate/rescale 0 yz erate/rescale 0 units box remap none flip no','compute internal all '+base,'compute action all temp/deform temp internal','compute complete_internal all '+base,'compute completed all temp/deform temp complete_internal','fix bath all temp/csld '+str(target)+' '+str(target)+' .1 '+str(seed),'fix_modify bath temp action','timestep .01','thermo 1','thermo_style custom step c_completed','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id type mass xu yu zu vx vy vz','dump_modify owners sort id format float %.17g','run 1'];run_source(args,root,commands,2);raw=dump_rows(root/'owners.dump',4)[-1];cell=replace(s.cell,tilts=(.48,0.,0.));source=replace(initial,positions=raw[:,3:6],velocities=raw[:,6:9],cell=cell);prepared=replace(initial,positions=raw[:,3:6],cell=cell,step=1);control=CSLDTemperature(target,.1,seed,remove_com=com);native=FlowTemperatureControl(control,flow).response(prepared,.01);observed=flow_kinetics(source,flow,remove_com=com);before=flow_kinetics(prepared,flow,remove_com=com);expected=.5*before.degrees_of_freedom*.03*(1-exp(-.2)) if not com else 0.;source_shift=max(abs(a-b) for a,b in zip(observed.center_velocity,before.center_velocity)) if com else 0.;native_shift=max(abs(a-b) for a,b in zip(native.after.center_velocity,before.center_velocity)) if com else 0.
        if com:
            if source_shift<.001 or native_shift>3e-15:raise AssertionError('source CSLD COM audit under flow')
        elif abs(observed.energy-expected)<.001 or abs(native.after.energy-expected)>3e-15:raise AssertionError('source CSLD normalizes shifted random field while native normalizes thermal noise')
        record=dict(case=root.name,mode=mode,seed=seed,source_energy=observed.energy,native_energy=native.after.energy,normalized_noise_energy=expected,source_com_shift=source_shift,native_com_shift=native_shift);(root/'audit.json').write_text(json.dumps(record,indent=2)+'\n');records.append(record)
    return records


def native(args):
    records=[]
    for cls,first in product(CLASSES,(False,True)):
        out=args.out/('native-'+cls.__name__+'-'+str(first));out.mkdir(parents=True,exist_ok=True);flow=CellFlow(shear_rates=(.015,-.007,.011),remap='none');bath=FlowTemperatureControl(cls(.03,.1,719,particles=(0,1),remove_com=True,final_temperature=.05,ramp_steps=12),flow);records.extend(native_controls(SimpleNamespace(out=out),operators=[flow,bath] if first else [bath,flow]))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);analytic=independent(args);statistical=statistics(args);audits=source_audits(args);controls=native(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,statistical=statistical,source_bias_audits=audits,native=controls);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(r['source_frames'] for r in source),independent_controls=len(analytic),statistical_controls=len(statistical),source_bias_audits=len(audits),native_controls=len(controls),exact_checkpoints=len(source)+120)),flush=True)


if __name__=='__main__':main()

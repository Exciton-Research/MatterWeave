#!/usr/bin/env python3
"""Source flow temperature/rescaling, independent moments and observed restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
from math import isfinite
import json
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,State,CellFlow,flow_velocity_bias,flow_kinetics,flow_temperature_rescaling
from matterweave.native import potential_spec
from benchmarks.cell_flow import CONFIGS
from benchmarks.cell_deformation import native_controls
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.native_physics import write_data
from tests.test_berendsen_pressure import system
from tests.test_flow_thermal import snapshot


FLOWS=(*CONFIGS,((.02,.02,.02),(.015,-.007,.011)),((.02,-.015,-.005),(.015,-.007,.011)))
MODES=('plain','partial','com')


def options(mode,partial):return dict(ids=(0,1) if partial else None,axes=(True,False,True) if mode=='partial' else None,remove_com=mode=='com')


def sample(skew,translated):
    s=system();s=replace(s,cell=replace(s.cell,tilts=(.3,-.2,.1) if skew else (0.,)*3))
    return replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.vectors[0])) for row in s.positions)) if translated else s


def matched(args):
    records=[]
    for index,((axial,shear),skew,partial,mode,translated,target) in enumerate(product(FLOWS,(False,True),(False,True),MODES,(False,True),(None,.03))):
        root=args.out/('source-'+str(index));root.mkdir(parents=True,exist_ok=True);s=sample(skew,translated);p=CellFlow(axial,shear,remap='none');write_data(root/'system.data',s,{});base='temp' if mode=='plain' else 'temp/partial 1 0 1' if mode=='partial' else 'temp/com';selected='group selected id 1 2' if partial else 'group selected union all';commands=['units lj','atom_style full','boundary p p p','read_data system.data']+(['change_box all triclinic'] if not skew else [])+['pair_style zero 3.5','pair_coeff * *',selected,'fix motion all nve','fix deformation all deform 1 '+' '.join(axis+' trate '+str(rate) for axis,rate in zip('xyz',axial))+' '+' '.join(axis+' erate/rescale '+str(rate) for axis,rate in zip(('xy','xz','yz'),shear))+' units box remap none flip no','compute internal selected '+base,'compute flow selected temp/deform temp internal','thermo 1','thermo_style custom step c_flow c_flow[1] c_flow[2] c_flow[3] c_flow[4] c_flow[5] c_flow[6] ke','thermo_modify norm no format float %.17g','run 0']+(['velocity selected scale '+str(target)+' temp flow bias yes','run 0'] if target is not None else [])+['write_dump all custom owners.dump id type mass xu yu zu vx vy vz modify sort id format float %.17g'];rows=run_source(args,root,commands,9);settings=options(mode,partial);before=flow_kinetics(s,p,**settings);scaled=flow_temperature_rescaling(s,p,target,**settings) if target is not None else None;after=s if scaled is None else scaled.state;observations=(before,) if scaled is None else (before,scaled.after);error=0.
        for raw,observed in zip(rows,observations):error=max(error,abs(raw[1]-observed.temperature),float(np.max(abs(np.asarray(raw[2:8])-observed.tensor))))
        actual=dump_rows(root/'owners.dump',4)[0];velocity_error=float(np.max(abs(actual[:,6:9]-after.velocities)));energy_error=abs(rows[-1][-1]-after.kinetic_energy)
        if len(rows)!=len(observations) or max(error,velocity_error,energy_error)>3e-13:raise AssertionError('matched source flow temperature, tensor and bias-preserving rescaling')
        payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,potentials=[dict(style='zero_pair',cutoff=3.5),potential_spec(p)],dt=.001,steps=0);(root/'native-input.json').write_text(json.dumps(payload,indent=2)+'\n');(root/'observation.json').write_text(json.dumps(dict(options=settings,target=target,bias=flow_velocity_bias(s,p,ids=settings['ids']),before=dict(temperature=before.temperature,energy=before.energy,tensor=before.tensor,degrees_of_freedom=before.degrees_of_freedom),after_velocities=after.velocities),indent=2)+'\n');record=dict(case=root.name,axial=axial,shear=shear,skew=skew,partial=partial,mode=mode,translated=translated,target=target,source_observations=len(rows),kinetic_error=error,velocity_error=velocity_error,laboratory_energy_error=energy_error);print(json.dumps(record),flush=True);records.append(record)
    return records


def independent(args):
    records=[];D=Decimal
    for index,((axial,shear),skew,partial,mode) in enumerate(product(FLOWS,(False,True),(False,True),MODES)):
        s=sample(skew,False);p=CellFlow(axial,shear);settings=options(mode,partial);ids=s.ids if not partial else (0,1);axes=(True,False,True) if mode=='partial' else (True,)*3;actual=flow_kinetics(s,p,**settings);scaled=flow_temperature_rescaling(s,p,.03,**settings)
        with localcontext() as context:
            context.prec=100;bias=[];thermal=[];mass=[]
            for pid,row,v,m in zip(s.ids,s.positions,s.velocities,s.masses):
                x,y,z=map(D,row);gx,gy,gz=map(D,axial);xy,xz,yz=map(D,shear);field=(x*gx+y*xy+z*xz-D(s.cell.lengths[0])*gx/2,y*gy+z*yz-D(s.cell.lengths[1])*gy/2,z*gz-D(s.cell.lengths[2])*gz/2);bias.append(field)
                if pid in ids:mass.append(D(m));thermal.append(tuple(D(value)-b for value,b in zip(v,field)))
            center=tuple(sum(m*v[k] for m,v in zip(mass,thermal))/sum(mass) for k in range(3)) if mode=='com' else (D(0),)*3;thermal=[tuple(v-c for v,c in zip(row,center)) for row in thermal];tensor=tuple(sum(m*v[i]*v[j] for m,v in zip(mass,thermal)) if axes[i] and axes[j] else D(0) for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)));energy=sum(tensor[:3])/2;temperature=2*energy/(sum(axes)*(len(ids)-1));factor=(D(.03)/temperature).sqrt();velocities=[];at=0
            for pid,v,field in zip(s.ids,s.velocities,bias):
                if pid in ids:velocities.append(tuple(float(b+c+factor*u) if active else value for b,c,u,active,value in zip(field,center,thermal[at],axes,v)));at+=1
                else:velocities.append(v)
        error=max(abs(actual.temperature-float(temperature)),abs(actual.energy-float(energy)),float(np.max(abs(np.asarray(actual.tensor)-list(map(float,tensor))))),float(np.max(abs(np.asarray(scaled.state.velocities)-velocities))))
        if error>3e-15:raise AssertionError('100-digit flow thermal moments and bias-preserving rescaling')
        records.append(dict(case=index,mode=mode,partial=partial,decimal_error=error))
    return records


def ranges(args):
    s=State((0,),(1.,),((5e307,0.,0.),),((.1,0.,0.),),Cell((1e308,1e-154,1e-154)));p=CellFlow((1e308,0.,0.));root=args.out/'source-range-origin';root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',s,{})
    commands=['units lj','atom_style full','atom_modify sort 0 0','boundary p p p','read_data system.data','change_box all triclinic','pair_style zero 1e-155','pair_coeff * *','neighbor 1e-155 nsq','fix motion all nve','fix deformation all deform 1 x trate 1e308 y trate 0 z trate 0 xy erate/rescale 0 xz erate/rescale 0 yz erate/rescale 0 units box remap none flip no','compute internal all temp','compute_modify internal extra/dof 0','compute flow all temp/deform temp internal','thermo_style custom step c_flow c_flow[1] c_flow[2] c_flow[3] c_flow[4] c_flow[5] c_flow[6]','thermo_modify norm no format float %.17g','run 0'];rows=run_source(args,root,commands,8);bias=flow_velocity_bias(s,p);values=flow_kinetics(s,p,extra_dof=0)
    if all(isfinite(v) for v in rows[-1][1:]) or bias!=((0.,0.,0.),) or abs(values.temperature-.01/3)>3e-18:raise AssertionError('finite origin cancellation with positive thermal degrees of freedom')
    first=dict(case='finite velocity after overflowing dimensional origin',source_row=[v if isfinite(v) else str(v) for v in rows[-1]],source_nonfinite=True,native_bias=bias,native_energy=values.energy,native_temperature=values.temperature,degrees_of_freedom=values.degrees_of_freedom)
    (root/'audit.json').write_text(json.dumps(first,indent=2)+'\n');s=State((0,),(1.,),((1e300,3e299,.3),),((.1,0.,0.),),Cell((1e-300,1e300,1.),(1e300,0.,0.)));bias=flow_velocity_bias(s,CellFlow((1e-300,0.,0.)),origin_velocity=(0.,0.,0.));error=abs(bias[0][0]-.3)
    if error>3e-15:raise AssertionError('finite primary-cell streaming field after fractional overflow')
    return [first,dict(case='finite field after fractional coordinate overflow',bias=bias,absolute_error=error)]


def observation(frame):
    s=snapshot(frame);p=next(p for p in frame.settings.potentials if isinstance(p,CellFlow));values=flow_kinetics(s,p);return dict(step=frame.step,temperature=values.temperature,energy=values.energy,tensor=values.tensor,degrees_of_freedom=values.degrees_of_freedom)


def main():
    if len(set(FLOWS))!=len(FLOWS):raise AssertionError('each source flow requires distinct rates')
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);analytic=independent(args);range_controls=ranges(args);native=native_controls(args,control=CellFlow((.02,-.015,-.005),(.015,-.007,.011),particles=(0,1)),observer=observation);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,range_controls=range_controls,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_observations=sum(row['source_observations'] for row in source),independent_controls=len(analytic),range_controls=len(range_controls),native_controls=len(native),native_observations=sum(len(row['observations']) for row in native),exact_checkpoints=30)),flush=True)


if __name__=='__main__':main()

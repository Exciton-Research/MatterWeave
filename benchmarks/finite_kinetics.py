"""Finite-particle source temperatures and independent world spin tensors."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import State,finite_kinetics,ramp_velocity_bias
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.velocity_initialization import binary_system
from tests.test_finite_kinetics import body_oracle


def compare(args,label,s,*,ids=None,mode='all',dimension=3,bias=None,extra=None,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)));style=write_data(root/'system.data',s)
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]+[f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)];options=dict(ids=ids,mode=mode,dimension=dimension,extra_dof=extra)
    if bias=='com':commands += ['compute flowing selected temp/com'];options['remove_com']=True
    if bias=='partial':commands += ['compute flowing selected temp/partial 1 0 '+('1' if dimension==3 else '0')];options['axes']=(1,0,dimension==3)
    if bias=='ramp':commands += ['compute flowing selected temp/ramp vx -.1 .2 y 1 4 units box'];options['bias']=ramp_velocity_bias(s,'x',(-.1,.2),'y',(1.,4.),ids=ids)
    commands += ['compute measure selected temp/'+('sphere' if s.radii is not None else 'asphere')+' dof '+mode+(' bias flowing' if bias else '')]
    if extra is not None:commands += [f'compute_modify measure extra/dof {extra}']
    commands += ['thermo_style custom step c_measure '+' '.join(f'c_measure[{k}]' for k in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-2500:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        row=line.split()
        if row and row[0]=='Step':reading=True
        elif row and row[0]=='Loop':reading=False
        elif reading and len(row)==8 and row[0] in ('0','1'):rows.append(tuple(map(float,row)))
    if len(rows)!=2:raise AssertionError('expected two static source frames')
    native=finite_kinetics(s,**options);record=dict(case=label,frames=len(rows));expected=np.array((native.temperature,*native.source_tensor));observed=np.array(rows)[:,1:]
    if audit:
        if np.all(np.isfinite(observed[:,0])):raise AssertionError('expected source squared-spin overflow')
        if not np.all(np.isfinite(expected)):raise AssertionError('finite native spin moments')
        tensor_error=float(np.max(abs(observed[:,1:]-expected[1:])/np.maximum(1.,abs(expected[1:]))))
        if tensor_error>3e-15:raise AssertionError('source ordered tensor spin moments remain finite')
        record.update(reason='source scalar squares angular velocity before multiplying inertia',source_temperature=str(observed[0,0]),native_temperature=native.temperature,max_scaled_source_tensor_error=tensor_error)
    else:
        error=float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected))))
        if not np.isfinite(error) or error>3e-12:raise AssertionError((label,error,rows,native))
        record['max_scaled_error']=error
    (root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');(root/'source.json').write_text(json.dumps([[v if np.isfinite(v) else str(v) for v in row] for row in rows],indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[];base=binary_system()
    for axes in (((.2,.3,.4),)*4,((.3,.3,.3),)*4):
        s=replace(shaped(base,'body'),semiaxes=axes);energy,tensor=body_oracle(s);result=finite_kinetics(s,mode='rotate');error=max(abs(a-b) for a,b in zip((result.energy,*result.tensor),(energy,*tensor)))
        if error>3e-16:raise AssertionError('100-digit finite-body spin tensor')
        records.append(dict(case='100-digit-body',axes=axes[0],max_absolute_error=error))
    for mass,spin in ((1e-200,1e100),(1e200,1e-100)):
        s=State((0,),(mass,),((0.,)*3,),((0.,)*3,),radii=(1.,),angular_velocities=((spin,0.,0.),));r=finite_kinetics(s,mode='rotate');error=abs(r.energy-.2)
        if error>6e-17:raise AssertionError('sphere mass/spin units')
        records.append(dict(case='sphere-spin-units',mass=mass,spin=spin,max_absolute_error=error))
        s=State((0,),(mass,),((0.,)*3,),((0.,)*3,),semiaxes=((1.,)*3,),angular_momenta=((1/spin,0.,0.),));r=finite_kinetics(s,mode='rotate');error=abs(r.energy-1.25)
        if error>5e-16:raise AssertionError('body mass/momentum units')
        records.append(dict(case='body-spin-units',mass=mass,max_absolute_error=error))
    mixed=shaped(base,'mixed');r=finite_kinetics(mixed);pieces=[finite_kinetics(mixed,ids=(pid,),extra_dof=0.) for pid in mixed.ids];error=abs(r.energy-sum(value.energy for value in pieces))
    if error>5e-17:raise AssertionError('mixed point/body additivity')
    records.append(dict(case='mixed-point-body-additivity',max_absolute_error=error));return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[]
    for shape,group,mode,bias,extra in product(('sphere','body'),('all','half','empty'),('all','rotate'),(None,'com','partial','ramp'),(None,0.)):
        s=shaped(base,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'{shape}-{group}-{mode}-{bias}-{extra}',s,ids=ids,mode=mode,bias=bias,extra=extra))
    for shape,group,mode,bias in product(('sphere','body'),('all','half','empty'),('all','rotate'),(None,'com','partial','ramp')):
        s=shaped(base,shape);s=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions),velocities=tuple((x,y,0.) for x,y,z in s.velocities),cell=type(s.cell)((8.,8.,1.),(1.,0.,0.)))
        s=replace(s,angular_velocities=((0.,0.,.3),)*4) if shape=='sphere' else replace(s,angular_momenta=((0.,0.,.03),)*4);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'planar-{shape}-{group}-{mode}-{bias}',s,ids=ids,mode=mode,bias=bias,dimension=2))
    s=replace(shaped(base,'mixed'),types=(1,2,3,4));records.append(compare(args,'mixed-selected-finite-slots',s,ids=s.ids[1:]))
    audit=replace(base,masses=(1e-200,)*4,radii=(1.,)*4,angular_velocities=((1e200,0.,0.),)*4);audits=[compare(args,'audit-squared-spin-overflow',audit,mode='rotate',audit=True)];result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent());(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']))),flush=True)


if __name__=='__main__':main()

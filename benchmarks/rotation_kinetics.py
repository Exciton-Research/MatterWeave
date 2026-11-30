"""Source temp/rotate, closed thermal fields and singular-inertia audits."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import fsum,hypot
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,rotation_kinetics
from benchmarks.mass_rotation import write_data,shaped
from benchmarks.native_physics import write_data as write_full
from benchmarks.gyration import boxed
from benchmarks.velocity_initialization import binary_system
from tests.test_rotation_kinetics import rotating_fixture
from tests.test_group_rotation import near_line


def compare(args,label,s,*,ids=None,dimension=3,extra=None,constraints=False,audit_scale=None):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);s=replace(s,types=tuple(range(1,len(s.ids)+1)))
    if constraints:write_full(root/'system.data',s,dict(bonds=((0,1,1),(2,3,2))));style='full'
    else:style=write_data(root/'system.data',s)
    if dimension==2:
        lines=(root/'system.data').read_text().splitlines();(root/'system.data').write_text('\n'.join(line if not line.endswith('zlo zhi') else '-.5 .5 zlo zhi' for line in lines)+'\n')
    chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';commands=['units lj',f'dimension {dimension}','atom_style '+style,'boundary p p p','atom_modify sort 0 0.0','read_data system.data','pair_style zero 1','pair_coeff * *','neighbor .1 nsq',group]
    if style not in ('atomic','full'):commands += [f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)]
    if constraints:commands += ['bond_style harmonic']+[f'bond_coeff {label} 0 {hypot(*s.displacement(i,j)):.17g}' for label,(i,j) in enumerate(((0,1),(2,3)),1)]+['fix locks all shake 1e-8 100 0 b 1 2']
    commands += ['compute measure selected temp/rotate']
    if extra is not None:commands += [f'compute_modify measure extra/dof {extra}']
    commands += ['thermo_style custom step c_measure '+' '.join(f'c_measure[{k}]' for k in range(1,7)),'thermo_modify norm no format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-2500:]))
    rows=[];reading=False
    for line in completed.stdout.splitlines():
        row=line.split()
        if row and row[0]=='Step':reading=True
        elif row and row[0]=='Loop':reading=False
        elif reading and len(row)==8 and row[0] in ('0','1'):rows.append(tuple(map(float,row)))
    if len(rows)!=2:raise AssertionError('expected two static rotational-temperature frames')
    native=rotation_kinetics(s,ids=ids,dimension=dimension,extra_dof=extra,constraint_dof=2 if constraints else 0);expected=np.array((native.temperature,*native.tensor));observed=np.array(rows)[:,1:];error=float(np.max(abs(observed-expected)/np.maximum(1.,abs(expected))));record=dict(case=label,frames=len(rows),max_scaled_error=error)
    if audit_scale is not None:
        omega=np.array((0.,-.2,.3) if audit_scale<=1 else (.1,-.2,.3));positions=np.array(s.positions);velocity=np.array(s.velocities);residual=velocity-np.mean(velocity,axis=0)-np.cross(omega,positions-np.mean(positions,axis=0));tensor=tuple(float(np.sum(residual[:,a]*residual[:,b])) for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)));prediction=np.array((sum(tensor[:3])/(3*len(s.ids)-3),*tensor));prediction_error=float(np.max(abs(observed-prediction)))
        if prediction_error>3e-16 or native.energy>1e-23:raise AssertionError('source determinant rank prediction')
        record.update(reason='source dimensional determinant changes retained rotation modes with length units',source_branch_omega=omega.tolist(),source_prediction_error=prediction_error,native_residual_energy=native.energy)
    elif not np.isfinite(error) or error>3e-12:raise AssertionError((label,error,rows,native))
    (root/'native.json').write_text(json.dumps(asdict(native),indent=2)+'\n');(root/'source.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for scale,thermal,boost in product((.1,1.,10.),(0.,.02),((0.,)*3,(2.,-3.,4.))):
        s=rotating_fixture(scale,thermal);s=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,boost)) for row in s.velocities));r=rotation_kinetics(s);expected=3*thermal**2;error=abs(r.energy-expected)
        if error>1e-16:raise AssertionError('closed radial thermal energy after rigid motion')
        records.append(dict(case='closed-radial-thermal-field',length_scale=scale,thermal=thermal,boost=boost,max_absolute_error=error))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);base=binary_system();records=[]
    for shape,geometry,group,boost,extra in product(('point','sphere','body','mixed'),('orthogonal','skew','unwrapped'),('all','half','empty'),(False,True),(None,0.)):
        s=replace(base,cell=Cell(base.cell.lengths)) if geometry=='orthogonal' else base
        if geometry=='unwrapped':s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        if boost:s=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,(2.,-3.,4.))) for row in s.velocities))
        s=shaped(s,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'{shape}-{geometry}-{group}-{boost}-{extra}',s,ids=ids,extra=extra))
    planar=replace(base,positions=tuple((x,y,0.) for x,y,z in base.positions),velocities=tuple((x,y,0.) for x,y,z in base.velocities),cell=Cell((8.,8.,1.),(1.,0.,0.)))
    for shape,group,extra in product(('point','sphere','body','mixed'),('all','half','empty'),(None,0.)):
        s=shaped(planar,shape);ids=None if group=='all' else s.ids[::2] if group=='half' else ();records.append(compare(args,f'planar-{shape}-{group}-{extra}',s,ids=ids,dimension=2,extra=extra))
    for thermal in (0.,.02):
        s=rotating_fixture(thermal=thermal);s=replace(s,positions=tuple(tuple(v+4. for v in row) for row in s.positions),cell=Cell((16.,)*3));records.append(compare(args,f'closed-radial-{thermal}',s))
    for extra in (None,0.):records.append(compare(args,f'actual-shake-{extra}',base,extra=extra,constraints=True))
    audits=[]
    for scale in (.1,1.,10.):
        s=boxed(near_line(),scale);s=replace(s,velocities=tuple(tuple(v*scale for v in row) for row in s.velocities));audits.append(compare(args,'audit-near-line-'+str(scale),s,audit_scale=scale))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent());(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),source_audits=len(audits),independent=len(result['independent']))),flush=True)


if __name__=='__main__':main()

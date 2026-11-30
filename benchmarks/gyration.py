"""Unwrapped mass centers and principal shapes against source and exact moments."""

import argparse
from dataclasses import asdict,replace
from itertools import product
import json
from math import isfinite
from pathlib import Path
import platform
from random import Random
import subprocess

import numpy as np

from matterweave import State,Cell,gyration,center_of_mass_velocity
from tests.test_gyration import axes_cloud,oracle,system


def boxed(s,scale=1.):
    return replace(s,positions=tuple(tuple((v+5)*scale for v in row) for row in s.positions),cell=Cell((20*scale,)*3))


def compare(args,label,s,ids=None,audit=False):
    root=args.out/label;root.mkdir(parents=True,exist_ok=True);cell=s.cell;rows=['Mass moments','',f'{len(s.ids)} atoms',f'{len(s.ids)} atom types','']
    rows += [f'0 {length} {axis}lo {axis}hi' for length,axis in zip(cell.lengths,'xyz')]
    if any(cell.tilts):rows += [' '.join(map(str,cell.tilts))+' xy xz yz']
    rows += ['','Masses','']+[f'{i+1} {m}' for i,m in enumerate(s.masses)]+['','Atoms # atomic','']+[' '.join(map(str,(i+1,i+1,*x))) for i,x in enumerate(s.positions)]+['','Velocities','']+[' '.join(map(str,(i+1,*v))) for i,v in enumerate(s.velocities)];(root/'system.data').write_text('\n'.join(rows)+'\n');chosen=s.ids if ids is None else ids;group='group selected id '+' '.join(str(s.ids.index(pid)+1) for pid in chosen) if chosen else 'group selected empty';scale=min(cell.lengths)/20
    fields=['c_center['+str(k)+']' for k in range(1,4)]+['c_rg']+['c_rg['+str(k)+']' for k in range(1,7)]+['c_shape['+str(k)+']' for k in range(1,7)]+['v_v'+axis for axis in 'xyz'];commands=['units lj','atom_style atomic','boundary '+' '.join('p' if p else 'f' for p in cell.periodic),'read_data system.data',f'pair_style zero {scale}','pair_coeff * *',f'neighbor {scale*.1} nsq',group,'compute center selected com','compute rg selected gyration','compute shape selected gyration/shape rg']+['variable v'+axis+' equal vcm(selected,'+axis+')' for axis in 'xyz']+['thermo_style custom step '+' '.join(fields),'thermo_modify format float %.17g','thermo 1','run 1'];(root/'in.run').write_text('\n'.join(commands)+'\n');completed=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45);(root/'screen.txt').write_text(completed.stdout+completed.stderr)
    if completed.returncode:raise RuntimeError((label,(completed.stdout+completed.stderr)[-3000:]))
    source=[]
    for line in completed.stdout.splitlines():
        row=line.split()
        if len(row)==len(fields)+1 and row[0] in ('0','1'):source.append(tuple(map(float,row)))
    if len(source)!=2:raise AssertionError('expected two source mass-property frames')
    r=gyration(s,ids=ids);velocity=center_of_mass_velocity(s,ids=ids);actual=np.array((*r.center,r.radius,*r.tensor,*r.shape,*velocity));errors=np.max(abs(np.array(source)[:,1:]-actual),axis=0);scaled=errors/np.maximum(1.,abs(actual))
    if not audit and (not np.all(np.isfinite(scaled)) or max(scaled)>8e-13):raise AssertionError((label,errors,actual,source))
    if audit and all(isfinite(row[16]) for row in source):raise AssertionError('expected undefined source shape anisotropy')
    normalization=np.array([max(1.,*map(abs,r.center))]*3+[max(1.,r.radius)]+[max(1.,*map(abs,r.tensor))]*6+[max(1.,*map(abs,r.shape[:5]))]*5+[1.]+[max(1.,*map(abs,velocity))]*3);audit_errors=np.delete(errors/normalization,15)
    if audit and (not np.all(np.isfinite(audit_errors)) or max(audit_errors)>8e-13):raise AssertionError('unexpected source difference outside shape anisotropy')
    (root/'source.json').write_text(json.dumps([[v if isfinite(v) else str(v) for v in row] for row in source],indent=2)+'\n');(root/'native.json').write_text(json.dumps(dict(gyration=asdict(r),velocity=velocity),indent=2)+'\n');record=dict(case=label,frames=len(source),selected_count=len(r.ids),max_scaled_error=float(max(scaled)) if not audit else None)
    if audit:record.update(source_anisotropy_nonfinite=True,native_anisotropy=r.relative_anisotropy,other_group_scaled_error=float(max(audit_errors)))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[];rng=Random(47)
    for case in range(20):
        positions=tuple(tuple(rng.uniform(-3,3) for k in range(3)) for i in range(8));masses=tuple(rng.uniform(.1,5) for i in positions);s=State(range(8),masses,positions,((0.,)*3,)*8);r=gyration(s);mass,center,tensor,velocity=oracle(s);error=max(abs(a-b) for a,b in zip(r.center+r.tensor,center+tensor));matrix=np.array([[tensor[0],tensor[3],tensor[4]],[tensor[3],tensor[1],tensor[5]],[tensor[4],tensor[5],tensor[2]]]);eigen=np.linalg.eigvalsh(matrix)[::-1];eigen_error=float(np.max(abs(eigen-r.eigenvalues)))
        if error>4e-15 or eigen_error>1e-14:raise AssertionError(('independent moments',case,error,eigen_error))
        records.append(dict(case=case,decimal_moment_error=error,numpy_eigenvalue_error=eigen_error))
    for lengths in ((1.,1.,1.),(1.,2.,3.),(0.,0.,3.),(1.,2.,0.)):
        r=gyration(axes_cloud(lengths));expected=tuple(sorted((v*v/3 for v in lengths),reverse=True));error=max(abs(a-b) for a,b in zip(r.eigenvalues,expected))
        if error>5e-16:raise AssertionError('closed principal values')
        records.append(dict(case='axis-cloud',lengths=lengths,eigenvalues=r.eigenvalues,anisotropy=r.relative_anisotropy,max_error=error))
    return records


def continuations(args):
    from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
    from matterweave.array_md import periodic_md
    from matterweave.checkpoint import restart
    from benchmarks.particle_expressions import continuation
    s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);records=[]
    def observables(frame):
        current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return [dict(gyration=asdict(gyration(current,ids=ids)),velocity=center_of_mass_velocity(current,ids=ids)) for ids in (None,s.ids[::2])]
    for shape,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
        for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**options));name='ensemble-'+shape+'-'+bath;saved=args.out/(name+'.npz');continuation(saved,frames);expected=[observables(f) for f in frames]
            if [observables(f) for f in restart(saved,steps=4,pressure=True)]!=expected[4:]:raise AssertionError('mass properties after exact continuation')
            (args.out/(name+'.json')).write_text(json.dumps(expected,indent=2)+'\n');records.append(dict(case=name,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for lengths,group in product(((1.,1.,1.),(1.,2.,3.),(0.,0.,3.),(1.,2.,0.),(1.,1e-7,0.)),('all','half')):
        s=boxed(axes_cloud(lengths));records.append(compare(args,'axis-'+'-'.join(map(str,lengths))+'-'+group,s,None if group=='all' else s.ids[::2]))
    for mass_factor,cell_kind,group in product((.1,1.,3.),('orthogonal','skew','unwrapped'),('all','half')):
        s=replace(system(),masses=tuple(mass_factor*(i+1) for i in range(4)));s=replace(s,cell=Cell(s.cell.lengths)) if cell_kind=='orthogonal' else s
        if cell_kind=='unwrapped':s=replace(s,positions=tuple(tuple(x+y for x,y in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        records.append(compare(args,f'cluster-{mass_factor}-{cell_kind}-{group}',s,None if group=='all' else s.ids[::2]))
    s=boxed(axes_cloud());audits=[compare(args,'singleton',s,(s.ids[0],),audit=True),compare(args,'audit-empty-shape',s,(),audit=True),compare(args,'audit-zero-size',boxed(axes_cloud((0.,)*3)),audit=True)]
    for scale in (1e-100,1e100):audits.append(compare(args,'audit-anisotropy-scale-'+str(scale),boxed(axes_cloud(),scale),audit=True))
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,source_audits=audits,independent=independent(),native_continuations=continuations(args));(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),independent=len(result['independent']),source_audits=len(audits),exact_continuations=len(result['native_continuations']))),flush=True)


if __name__=='__main__':main()

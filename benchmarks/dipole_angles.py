"""Dipole restraints: source force/torque controls, full cell work and restart."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,hypot,pi,sin
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.dipoles import aligned_state,snapshot
from benchmarks.particle_expressions import continuation
from tests.test_dipole_angles import model,system,write_data


def reference(root,lmp,s,p,steps,bath='nve',dt=.0001):
    root.mkdir(parents=True,exist_ok=True);write_data(root/'system.data',p,s,source=True)
    lines=['units lj','atom_style hybrid sphere dipole molecular','boundary p p p','angle_style dipole','read_data system.data',
        'mass * 1',*[f'set atom {i} mass {mass:.17g}' for i,mass in enumerate(s.masses,1)],
        'pair_style zero 3.5','pair_coeff * *','neighbor .3 bin','neigh_modify every 1 delay 0 check yes',
        'compute trans all ke','compute rot all erotate/sphere','compute center_temperature all temp',
        'compute_modify center_temperature extra/dof 0','compute tensor all pressure center_temperature']
    if bath=='npt':
        lines+=['fix integrate all npt/sphere temp .1 .1 .3 iso .001 .001 1 tchain 3 pchain 3 mtk no fixedpoint 0 0 0 update dipole/dlm',
            'compute_modify integrate_temp extra/dof 0','fix_modify integrate press tensor']
    elif bath=='nvt':lines+=['fix integrate all nvt/sphere temp .1 .1 .3 tchain 3 update dipole/dlm','compute_modify integrate_temp extra/dof 0']
    else:lines+=['fix integrate all nve/sphere update dipole/dlm']
    lines+=['thermo_style custom step pe c_trans c_rot press pxx pyy pzz pxy pxz pyz',
        'thermo_modify press tensor norm no format float %.17g','thermo 1',
        'dump frames all custom 1 dump id xu yu zu vx vy vz fx fy fz mux muy muz omegax omegay omegaz tqx tqy tqz',
        'dump_modify frames sort id format float %.17g',f'timestep {dt}',f'run {steps}']
    (root/'in.run').write_text('\n'.join(lines)+'\n')
    result=subprocess.run([lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45)
    if result.returncode:raise RuntimeError(result.stdout[-5000:]+result.stderr)
    thermo=np.array([list(map(float,line.split())) for line in result.stdout.splitlines() if len(line.split())==11 and line.split()[0].isdigit()])
    atoms=[];cells=[];lines=iter((root/'dump').read_text().splitlines())
    for step in range(steps+1):
        if next(lines)!='ITEM: TIMESTEP' or int(next(lines))!=step:raise AssertionError('source dump step')
        if next(lines)!='ITEM: NUMBER OF ATOMS' or int(next(lines))!=3:raise AssertionError('source dump count')
        next(lines);bounds=[list(map(float,next(lines).split())) for _ in range(3)]
        cells.append(Cell(tuple(row[1]-row[0] for row in bounds)))
        next(lines);atoms.append(np.array([list(map(float,next(lines).split())) for _ in range(3)]))
    if len(thermo)!=len(atoms):raise AssertionError('source frame count')
    (root/'thermo.json').write_text(json.dumps(thermo.tolist())+'\n')
    return thermo,atoms,cells


def profiles():
    p=model();reversed=replace(p,angles=((2,1,0,1),),dipoles=((1,.3,.2,.1),(2,.2,.1,.3)))
    return (('ordinary',p),('target-zero',replace(p,coefficients=((1,.4,0.),))),('target-pi',replace(p,coefficients=((1,.4,pi),))),
        ('signed',replace(p,coefficients=((1,-.4,.8),))),('reversed',reversed),
        ('paired',replace(reversed,angles=(*p.angles,*reversed.angles))))


def analytic(s,p):
    forces=np.zeros((3,3));torques=np.zeros((3,3));virial=np.zeros((3,3));energy=0.
    params={row[0]:row[1:] for row in p.coefficients};moments=p.space_dipoles(s)
    for i,j,dummy,label in p.angles:
        w=np.array(s.displacement(j,i));length=np.linalg.norm(w);u=w/length;v=np.array(moments[i]);v/=np.linalg.norm(v)
        k,target=params[label];c=float(np.dot(u,v));delta=c-cos(target);energy+=k*delta*delta
        force=-2*k*delta*(v-c*u)/length;torque=2*k*delta*np.cross(u,v)
        forces[j]+=force;forces[i]-=force;torques[i]+=torque;virial+=np.outer(w,force)
    return energy,forces,torques,virial


def compare(args,label,p,bath='static',s=None,dt=.0001,steps=None):
    name=label+'-'+bath;root=args.out/name;s=s or system();steps=(0 if bath=='static' else 12) if steps is None else steps
    rows,atoms,cells=reference(root,args.lmp,s,p,steps,bath,dt)
    controls=dict(nvt=NoseHoover(.1,.3,tchain=3)) if bath=='nvt' else dict(npt=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)) if bath=='npt' else {}
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,semiaxes=s.semiaxes,
        quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=(p,),dt=dt,steps=steps,pressure=True,**controls))
    errors=np.zeros(10);same=np.zeros(3);raw_pressure=0.;corrections=[]
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        current=snapshot(f,s);source=aligned_state(s,p,a,cell);independent=analytic(source,p)
        moment=independent[3];correction=np.array([moment[i,j] for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])/cell.volume
        pressure=t[5:11]+correction;raw_pressure=max(raw_pressure,float(np.max(abs(np.array(f.pressure_tensor)-t[5:11]))))
        corrections.append(dict(source_missing_virial=moment.tolist(),pressure_correction=correction.tolist()))
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),
            np.max(abs(np.array(p.space_dipoles(current))-a[:,10:13])),np.max(abs(np.array(current.spin_angular_velocities)-a[:,13:16])),
            np.max(abs(f.torques-a[:,16:19])),abs(f.potential_energy-t[1]),abs(f.rotational_kinetic_energy-t[3]),
            np.max(abs(np.array(f.pressure_tensor)-pressure)),np.max(abs(np.array(current.cell.vectors)-cell.vectors))])
        actual=evaluate(source,(p,));same=np.maximum(same,[np.max(abs(np.array(actual.forces)-a[:,7:10])),
            np.max(abs(np.array(actual.torques)-a[:,16:19])),abs(actual.energy-t[1])])
    if max(errors)>2e-8 or max(same)>3e-13:raise AssertionError((name,errors,same))
    if steps:continuation(root/'restart.npz',frames)
    (root/'virial-corrections.json').write_text(json.dumps(corrections,indent=2)+'\n')
    record=dict(case=name,frames=len(frames),dt=dt,exact_restart=bool(steps),
        max_errors=dict(zip(('position','velocity','force','dipole','angular_velocity','torque','energy','rotational_energy','pressure','cell'),map(float,errors))),
        same_state_force=float(same[0]),same_state_torque=float(same[1]),same_state_energy=float(same[2]),raw_source_pressure_error=raw_pressure)
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for label,p in profiles():
        for gamma in (.1,.4,.9,1.8,2.9):
            s=system();s=replace(s,positions=(s.positions[0],(2.+1.3*cos(gamma),2.+1.3*sin(gamma),2.2),s.positions[2]))
            energy,forces,torques,virial=analytic(s,p);actual=evaluate(s,(p,),virial=True)
            upper=[virial[i,j] for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
            lower=[virial[i,j] for i,j in ((1,0),(2,0),(2,1))]
            error=max(abs(actual.energy-energy),np.max(abs(np.array(actual.forces)-forces)),np.max(abs(np.array(actual.torques)-torques)),
                np.max(abs(np.array(actual.virial)-upper)),np.max(abs(np.array(actual.virial_lower)-lower)))
            if error>5e-15:raise AssertionError(('analytic',label,gamma,error))
            records.append(dict(case=label,angle=gamma,max_error=float(error)))
    return records


def audits(args):
    records=[]
    for sign in (-1,1):
        p=replace(model(),dipoles=((1,1.,0.,0.),(2,0.,0.,0.)))
        s=replace(system(),positions=((2.,2.,2.),(2.+sign,2.,2.),(3.,3.,2.)),quaternions=((1.,0.,0.,0.),)*3)
        root=args.out/('audit-collinear-'+str(sign));rows,atoms,cells=reference(root,args.lmp,s,p,0)
        a=evaluate(s,(p,),virial=True);expected=.4*(sign-cos(.8))**2
        if rows[0,1]!=0. or abs(a.energy-expected)>5e-16:raise AssertionError('source zero-torque energy omission')
        records.append(dict(case='collinear-'+str(sign),raw_source_energy=float(rows[0,1]),native_energy=a.energy,
            analytic_energy=expected,max_source_torque=float(np.max(abs(atoms[0][:,16:19])))))
    return records


def native_controls(args):
    rows=[];refinement=[];s,p=system(),model()
    for geometry,axes in (('sphere',s.semiaxes),('body',((.4,.5,.7),)*3)):
        for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),
                ('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,semiaxes=axes,
                quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=(p,),dt=.0002,steps=8,pressure=True,**controls))
            name='ensemble-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,semiaxes=axes,
                quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=(p,),dt=dt,steps=round(.04/dt)))
            e=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(v-e[0]) for v in e))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',geometry,drifts,ratios))
        refinement.append(dict(geometry=geometry,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for label,p in profiles():
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
        for i,gamma in enumerate((.3,.7,1.4,2.7)):
            s=system();s=replace(s,positions=(s.positions[0],(2.+1.3*cos(gamma),2.+1.3*sin(gamma),2.2),s.positions[2]))
            rows.append(compare(args,label+'-scan-'+str(i),p,s=s))
    source_refinement=[]
    for dt in (.002,.001,.0005):source_refinement.append(compare(args,'integrator-'+str(dt),model(),'nve',dt=dt,steps=round(.02/dt)))
    native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,integrator_controls=source_refinement,independent=independent(),numerical_audits=audits(args),
        native_ensembles=native,refinement=refinement,exact_continuations=sum(row['exact_restart'] for row in rows)+len(native)+3)
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows)+3,source_frames=sum(r['frames'] for r in rows+source_refinement),
        exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

"""Gaussian angular free energies, source comparisons and numerical-limit audits."""

import argparse
from dataclasses import replace
import json
from math import atan2, cos, hypot, isfinite, pi, sin
from pathlib import Path
import platform
import subprocess

import numpy as np

from matterweave import GaussianAngles, Cell, evaluate, NoseHoover, IsotropicNPT, Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_gaussian_angles import model, write_data, decimal_reference
from tests.test_angle_extensions import system


def profiles():
    return (('single',GaussianAngles(((0,1,2,1),),((1,.4,((.02,.3,1.2),)),))),
        ('bimodal',model()),
        ('trimodal',GaussianAngles(((0,1,2,1),),((1,.4,((.02,.2,.6),(.04,.3,1.5),(.01,.25,2.3))),))),
        ('negative-temperature',GaussianAngles(((0,1,2,1),),((1,-.2,((.02,.3,1.2),)),))))


def compare(args,label,p,bath='static',theta=1.1):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system(theta);data=root/'molecule.data';write_data(data,p,s)
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
               'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,steps,
        data_file=data,pre_commands=('angle_style gaussian',),fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=(p,),dt=.0001,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.array(f.pressure_tensor)-t[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>3e-10:raise AssertionError((name,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    result=dict(case=name,frames=len(frames),exact_restart=bool(steps),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def limits(args):
    records=[]
    cases=(('small-sine-zero',profiles()[0][1],1e-5),('small-sine-pi',profiles()[0][1],pi-1e-5),
        ('underflow',GaussianAngles(((0,1,2,1),),((1,.4,((.02,1e-4,1.2),)),)),1.1),
        ('prefactor-overflow',GaussianAngles(((0,1,2,1),),((1,.4,((1e308,.01,1.1),)),)),1.1))
    for name,p,theta in cases:
        root=args.out/('audit-'+name);root.mkdir(parents=True,exist_ok=True)
        s=system(theta);write_data(root/'molecule.data',p,s)
        commands=['units lj','atom_style full','boundary p p p','angle_style gaussian','read_data molecule.data',
            'pair_style zero 3.5','pair_coeff * *','thermo_style custom step pe','thermo_modify norm no format float %.17g',
            'dump frames all custom 1 dump id fx fy fz','dump_modify frames sort id format float %.17g','run 0']
        (root/'in.run').write_text('\n'.join(commands)+'\n')
        source=subprocess.run([args.lmp,'-in','in.run','-log','none'],cwd=root,capture_output=True,text=True,timeout=45)
        (root/'source-output.txt').write_text(source.stdout+source.stderr)
        actual=evaluate(s,(p,),virial=True)
        a,b=s.displacement(0,1),s.displacement(2,1)
        u=np.array(a)/hypot(*a);v=np.array(b)/hypot(*b)
        angle=atan2(float(np.linalg.norm(np.cross(u,v))),float(u@v))
        expected_energy,derivative=decimal_reference(p,angle)
        energy_error=abs(actual.energy-expected_energy)/max(1.,abs(expected_energy))
        if energy_error>3e-13:raise AssertionError((name,'independent energy',energy_error))
        # Tangential work is -dE/dtheta, independent of the Cartesian force formula.
        tangent=np.cross(np.cross(u,v),v)
        tangent/=np.linalg.norm(tangent)
        work=hypot(*b)*float(np.array(actual.forces[2])@tangent)
        work_error=abs(work+derivative)/max(1.,abs(derivative))
        if work_error>3e-12:raise AssertionError((name,'independent angular work',work_error))
        row=dict(case=name,source_returncode=source.returncode,native_energy=actual.energy,
            native_max_force=max(abs(x) for f in actual.forces for x in f),
            analytic_scaled_energy_error=energy_error,analytic_scaled_work_error=work_error)
        dump=root/'dump'
        if dump.exists():
            lines=dump.read_text().splitlines();start=next((i for i,line in enumerate(lines) if line.startswith('ITEM: ATOMS')),None)
            if start is not None:
                forces=np.array([list(map(float,line.split()[1:])) for line in lines[start+1:start+4]])
                row['source_forces_finite']=bool(np.isfinite(forces).all())
                if row['source_forces_finite']:row['raw_source_max_force_error']=float(np.max(abs(forces-np.array(actual.forces))))
        records.append(row);print(json.dumps(row),flush=True)
    return records


def independent():
    records=[]
    for label,p in profiles():
        for theta in (.05,.4,1.1,1.7,2.1,3.):
            actual=p._terms[0].angular(theta)[:2];expected=decimal_reference(p,theta)
            error=max(abs(a-b)/max(1.,abs(b)) for a,b in zip(actual,expected))
            if error>3e-14:raise AssertionError((label,theta,error))
            records.append(dict(case=label,theta=theta,max_scaled_error=error))
    return records


def dimensional_units(args):
    records=[]
    for units,boltzmann in (('real',.0019872067),('metal',8.617343e-5)):
        root=args.out/('units-'+units);root.mkdir(parents=True,exist_ok=True)
        p=model();p=replace(p,boltzmann=boltzmann,coefficients=((1,300.,p.coefficients[0][2]),))
        s=replace(system(),velocities=((0.,)*3,)*3);data=root/'molecule.data';write_data(data,p,s)
        rows,atoms=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,0,
            data_file=data,pre_commands=('angle_style gaussian',),units=units)
        a=evaluate(s,(p,))
        errors=dict(energy=abs(a.energy-rows[0,1]),force=float(np.max(abs(np.array(a.forces)-atoms[0][:,7:10]))))
        if max(errors.values())>3e-12:raise AssertionError((units,errors))
        records.append(dict(case='units-'+units,frames=1,boltzmann=boltzmann,max_errors=errors))
    return records


def native_controls(args):
    s,p=system(),model();records=[]
    for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*3)),
            ('body',dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3))):
        for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**control))
            name='ensemble-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames)
            records.append(dict(case=name,exact_restart=True))
    drifts=[]
    for dt in (.0004,.0002,.0001):
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.01/dt)))
        energies=[f.potential_energy+f.kinetic_energy for f in frames]
        drifts.append(max(abs(e-energies[0]) for e in energies))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('Gaussian angle NVE refinement',drifts,ratios))
    return records,dict(max_energy_drifts=drifts,ratios=ratios)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);records=[]
    for label,p in profiles():
        for bath in ('nve','nvt','npt'):records.append(compare(args,label,p,bath))
        for i,theta in enumerate((.05,.4,1.1,1.7,2.1,3.)):records.append(compare(args,label+'-angle-'+str(i),p,theta=theta))
    records.extend(dimensional_units(args))
    audits=limits(args);native,refinement=native_controls(args)
    report=dict(python=platform.python_version(),numpy=np.__version__,
        lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',source_controls=records,native_ensembles=native,
        independent=independent(),numerical_audits=audits,refinement=refinement,
        exact_continuations=sum(r.get('exact_restart',False) for r in records)+len(native))
    (args.out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(records),source_frames=sum(r['frames'] for r in records),
        exact_continuations=report['exact_continuations'])),flush=True)


if __name__=='__main__':main()

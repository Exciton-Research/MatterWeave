"""Additional proper torsions, matched source dynamics and small-shape audit."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import atan2,cos,exp,expm1,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import (CosineShiftExpDihedrals,NoseHoover,IsotropicNPT,Langevin,Cell,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from tests.test_dihedral_models import system,models,SCHEMAS,write_data,reference_law


def source_correction(s,m):
    """Exact manual law minus the source's small-shape energy and force."""
    if type(m) is not CosineShiftExpDihedrals or abs(m.coefficients[0][-1])>=.001:
        return 0.,np.zeros((4,3))
    _,depth,target,shape=m.coefficients[0]
    left=np.asarray(s.displacement(0,1));axis=np.asarray(s.displacement(2,1));right=np.asarray(s.displacement(3,2))
    first=np.cross(axis,left);last=np.cross(axis,right);length=float(np.linalg.norm(axis))
    phi=atan2(length*float(first@right),float(first@last));delta=phi-target;c=cos(delta);sine=sin(delta)
    b=(1+c)/2
    exact=-depth*b if not shape else -depth*expm1(shape*b)/expm1(shape)
    torque=-.5*depth*sine if not shape else -.5*depth*shape*exp(shape*b)/expm1(shape)*sine
    raw=-.125*depth*(1+c)*(4+shape*(c-1));raw_torque=.5*depth*(-sine+.5*shape*c)
    fi=-length*first/float(first@first);fl=length*last/float(last@last)
    shift=float(left@axis)/(length*length)*fi+float(right@axis)/(length*length)*fl
    gradient=np.asarray((fi,shift-fi,-shift-fl,fl))
    return exact-raw,(torque-raw_torque)*gradient


def compare(args,m,label='full',bath='nve',phi=.8,steps=16):
    name=type(m).__name__+'-'+label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system(phi);style,_=SCHEMAS[type(m)];data=root/'molecule.data';write_data(data,m,s)
    options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3)
        fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    dt=.0005
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],dt,steps,
        data_file=data,pre_commands=('dihedral_style '+style,),fixes=fixes,record_cells=True,independent_thermo=True)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),dt=dt,steps=steps,pressure=True,**options))
    errors=np.zeros(7);corrected=np.zeros(2);corrections=[]
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        source=replace(s,positions=a[:,1:4],cell=cell);energy,force=source_correction(source,m)
        actual=evaluate(source,(m,));corrections.append(dict(energy=energy,max_force=float(np.max(abs(force)))))
        corrected=np.maximum(corrected,[abs(actual.energy-t[1]-energy),np.max(abs(np.asarray(actual.forces)-a[:,7:10]-force))])
        current=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11])),np.max(abs(np.asarray(current.vectors)-cell.vectors))])
    small=type(m) is CosineShiftExpDihedrals and abs(m.coefficients[0][-1])<.001
    if max(corrected)>2e-11 or max(errors)>(2e-4 if small else 2e-10) or max(errors[:2])>(2e-6 if small else 2e-10):
        raise AssertionError((name,errors,corrected))
    (root/'source-corrections.json').write_text(json.dumps(corrections)+'\n')
    if steps:continuation(root/'restart.npz',frames)
    result=dict(case=name,small_shape_source_branch=small,frames=len(frames),exact_restart=bool(steps),
        max_same_state_corrected_energy=float(corrected[0]),max_same_state_corrected_force=float(corrected[1]),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def audit(args):
    base=models()[-1];m=replace(base,coefficients=((1,.4,-.3,.0005),));records=[];h=1e-5
    for shift in (-h,0.,h):
        name='source-small-shape-audit-'+str(shift);root=args.out/name;root.mkdir(parents=True,exist_ok=True)
        s=system(-.3+shift);data=root/'molecule.data';write_data(data,m,s)
        rows,atoms=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0005,0,
            data_file=data,pre_commands=('dihedral_style cosine/shift/exp',))
        force=atoms[0][3,7:10];phi=-.3+shift
        records.append(dict(case=name,frames=1,phi=phi,energy=float(rows[0,1]),
            endpoint_work=float(-force[1]*sin(phi)+force[2]*cos(phi))))
    derivative=-(records[2]['energy']-records[0]['energy'])/(2*h);torque=records[1]['endpoint_work']
    if abs(torque-.00005)>1e-14 or abs(derivative)>1e-10:raise AssertionError(('small-shape source audit',torque,derivative))
    return records,dict(source_equilibrium_torque=torque,negative_source_energy_derivative=derivative,expected_torque=.00005,spacing=h)


def independent():
    rows=[]
    for m,phi in product(models(),(-2.4,-.7,.4,1.2,2.6)):
        result=evaluate(system(phi),(m,));energy,derivative=reference_law(m,phi)
        work=-result.forces[3][1]*sin(phi)+result.forces[3][2]*cos(phi)
        error=max(abs(result.energy-energy),abs(work+derivative))
        if error>5e-15:raise AssertionError(('manual torsion energy/work',type(m).__name__,phi,error))
        rows.append(dict(model=type(m).__name__,phi=phi,energy=energy,energy_derivative=derivative,max_error=error))
    return rows


def native_runs(args):
    s=system();records=[];refinement=[]
    for m in models():
        name=type(m).__name__
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*4)),
                ('body',dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))):
            for bath,control in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),
                    ('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),
                    dt=.0005,steps=8,pressure=True,**geometry,**control))
                case=f'ensemble-{name}-{kind}-{bath}';continuation(args.out/(case+'.npz'),frames);records.append(dict(case=case,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(m,),dt=dt,steps=round(.08/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('proper torsion refinement',name,drifts,ratios))
        refinement.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for m in models():
        for bath in ('nve','nvt','npt'):rows.append(compare(args,m,bath=bath))
        for phi in (-2.3,-.6,.3,1.2,2.5):rows.append(compare(args,m,label='static-'+str(phi),phi=phi,steps=0))
    for shape in (-3.,-.0005,0.,.0005):
        m=replace(models()[-1],coefficients=((1,.4,-.3,shape),))
        for bath in ('nve','nvt','npt'):rows.append(compare(args,m,label='shape-'+str(shape),bath=bath))
    probes,source_audit=audit(args);rows.extend(probes);ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,small_shape_audit=source_audit,independent=independent(),native_ensembles=ensembles,
        refinement=refinement,exact_continuations=sum(v.get('exact_restart',False) for v in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

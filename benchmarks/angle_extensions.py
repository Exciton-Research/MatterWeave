"""Periodic/shifted/restricted bending, source limits and exact continuation."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import atan2,cos,exp,expm1,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import (CosinePeriodicAngles,CosineShiftExpAngles,NoseHoover,IsotropicNPT,Langevin,Cell,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.charge_dynamics import continuation
from tests.test_angle_extensions import system,models,SCHEMAS,write_data,reference_law


def source_correction(s,m):
    if type(m) is not CosineShiftExpAngles or abs(m.coefficients[0][-1])>=.001:return 0.,np.zeros((3,3))
    _,depth,target,shape=m.coefficients[0]
    first=np.asarray(s.displacement(0,1));last=np.asarray(s.displacement(2,1))
    ra,rb=float(np.linalg.norm(first)),float(np.linalg.norm(last));u,v=first/ra,last/rb
    c=float(u@v);sine=float(np.linalg.norm(np.cross(u,v)));theta=atan2(sine,c);delta=theta-target
    b=(1+cos(delta))/2
    exact=-depth*b if not shape else -depth*expm1(shape*b)/expm1(shape)
    derivative=.5*depth*sin(delta) if not shape else .5*depth*shape*exp(shape*b)/expm1(shape)*sin(delta)
    raw=-.125*depth*(1+cos(delta))*(4+shape*(cos(delta)-1))
    raw_derivative=.5*depth*sin(delta)*(1+.5*shape*cos(delta))
    ga=(c*u-v)/(ra*sine);gb=(c*v-u)/(rb*sine)
    return exact-raw,-(derivative-raw_derivative)*np.asarray((ga,-ga-gb,gb))


def compare(args,m,label='full',bath='nve',theta=1.1,steps=16):
    name=type(m).__name__+'-'+label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    s=system(theta);style,_=SCHEMAS[type(m)];data=root/'molecule.data';write_data(data,m,s)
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
        data_file=data,pre_commands=('angle_style '+style,),fixes=fixes,record_cells=True,independent_thermo=True)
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
    small=type(m) is CosineShiftExpAngles and abs(m.coefficients[0][-1])<.001
    if max(corrected)>3e-11 or max(errors)>(2e-8 if small else 3e-10):raise AssertionError((name,errors,corrected))
    (root/'source-corrections.json').write_text(json.dumps(corrections)+'\n')
    if steps:continuation(root/'restart.npz',frames)
    result=dict(case=name,small_shape_source_expansion=small,frames=len(frames),exact_restart=bool(steps),
        max_same_state_corrected_energy=float(corrected[0]),max_same_state_corrected_force=float(corrected[1]),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(result),flush=True);return result


def independent():
    rows=[]
    for m,theta in product(models(),(.2,.6,1.1,2.,2.8)):
        s=replace(system(theta),positions=((1.1,0.,0.),(0.,)*3,(1.2*cos(theta),1.2*sin(theta),0.)))
        actual=evaluate(s,(m,));energy,derivative=reference_law(m,theta)
        work=1.2*(-actual.forces[2][0]*sin(theta)+actual.forces[2][1]*cos(theta))
        error=max(abs(actual.energy-energy),abs(work+derivative))
        if error>2e-14:raise AssertionError(('independent bending work',type(m).__name__,theta,error))
        rows.append(dict(model=type(m).__name__,theta=theta,energy=energy,energy_derivative=derivative,max_error=error))
    return rows


def native_runs(args):
    s=system();records=[];refinement=[]
    for m in models():
        name=type(m).__name__
        for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,)*3)),
                ('body',dict(semiaxes=((.2,.3,.4),)*3,angular_momenta=((.01,.02,.03),)*3))):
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
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('bending energy refinement',name,drifts,ratios))
        refinement.append(dict(model=name,max_energy_drifts=drifts,refinement_ratios=ratios))
    return records,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',required=True,type=Path);args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for m in models():
        for bath in ('nve','nvt','npt'):rows.append(compare(args,m,bath=bath))
        for theta in (.2,.6,1.1,2.,2.8):rows.append(compare(args,m,label='static-'+str(theta),theta=theta,steps=0))
    for shape in (-3.,-.0005,0.,.0005):
        m=replace(models()[2],coefficients=((1,.4,.8,shape),))
        for bath in ('nve','nvt','npt'):rows.append(compare(args,m,label='shape-'+str(shape),bath=bath))
    for sign,n,theta in product((-1,1),range(1,7),(0.,.4,1.6,2.7,pi)):
        m=CosinePeriodicAngles(((0,1,2,1),),((1,.4,sign,n),))
        rows.append(compare(args,m,label=f'sign-{sign}-n-{n}-theta-{theta}',theta=theta,steps=0))
    ensembles,refinement=native_runs(args)
    result=dict(python=platform.python_version(),lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),native_ensembles=ensembles,refinement=refinement,
        exact_continuations=sum(v['exact_restart'] for v in rows)+len(ensembles))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

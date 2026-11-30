"""Source table/cut envelopes, generalized work and conservative table coupling."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_bend_weighted_dihedrals import model,write_data,write_table,oracle,envelope,independent_curves
from tests.test_spherical_dihedrals import angular_state


def profiles(n):
    p=model(resolution=n)
    return (('ordinary',p),('negative-scale',replace(p,envelopes=((1,-.7,.5,1.7),))),
        ('shifted-onset',replace(p,envelopes=((1,1.,1.2,pi),))))


def directions(phi,t1,t2):
    return ((0.,-1.2*sin(t2)*sin(phi),1.2*sin(t2)*cos(phi)),(-1.1*sin(t1),1.1*cos(t1),0.),
        (1.2*sin(t2),1.2*cos(t2)*cos(phi),1.2*cos(t2)*sin(phi)))


def work(forces,phi,t1,t2):
    return tuple(sum(x*y for x,y in zip(force,direction)) for force,direction in zip((forces[3],forces[0],forces[3]),directions(phi,t1,t2)))


def compare(args,label,p,bath='static',s=None):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=angular_state() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    data=root/'molecule.data';write_data(data,p,s);write_table(root/'torsion.table',p);options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,steps,data_file=data,
        pre_commands=('dihedral_style table/cut spline '+str(p.resolution),),fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options))
    errors=np.zeros(7)
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),np.max(abs(np.array(f.pressure_tensor)-t[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>5e-11:raise AssertionError((name,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    record=dict(case=name,frames=len(frames),exact_restart=bool(steps),max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent():
    records=[]
    for interpolation,supplied in product(('linear','spline'),(False,True)):
        p=model(interpolation,supplied)
        for phi,(t1,t2) in product((.2,.9,2.4),((.3,.4),(.9,.3),(.3,1.2),(.9,1.2),(1.7,.9),(2.3,.9),(2.3,2.4))):
            s=angular_state(phi,t1,t2);a=evaluate(s,(p,));energy,expected,raw=oracle(p,phi,t1,t2)
            actual=work(a.forces,phi,t1,t2);error=max(abs(a.energy-energy),max(abs(x-y) for x,y in zip(actual,expected)))
            if error>8e-15:raise AssertionError(('independent angular work',interpolation,supplied,phi,t1,t2,error))
            records.append(dict(interpolation=interpolation,supplied_force=supplied,phi=phi,theta1=t1,theta2=t2,max_error=error))
    return records


def coupling_audits(args):
    records=[];phi,t1,t2=.9,1.1,1.4;s=angular_state(phi,t1,t2)
    for interpolation,supplied in product(('linear','spline'),(False,True)):
        p=model(interpolation,supplied);root=args.out/('audit-coupling-'+interpolation+'-'+str(supplied));root.mkdir(parents=True,exist_ok=True)
        write_data(root/'molecule.data',p,s);write_table(root/'torsion.table',p)
        rows,atoms=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,0,data_file=root/'molecule.data',
            pre_commands=('dihedral_style table/cut '+interpolation+' 11',))
        integrated,torque,raw,mean=independent_curves(p)(phi);_,k,lo,hi=p.envelopes[0]
        g1,d1=envelope(t1,k,lo,hi);g2,d2=envelope(t2,k,lo,hi)
        expected_source=(g1*g2*(torque+mean),-d1*g2*raw,-g1*d2*raw)
        actual_source=work(atoms[0][:,7:10],phi,t1,t2);source_error=max(abs(x-y) for x,y in zip(actual_source,expected_source))
        a=evaluate(s,(p,));native_work=work(a.forces,phi,t1,t2);energy,expected_native,_=oracle(p,phi,t1,t2)
        native_error=max(abs(a.energy-energy),max(abs(x-y) for x,y in zip(native_work,expected_native)))
        if source_error>2e-14 or native_error>2e-15 or abs(rows[0,1]-g1*g2*raw)>2e-15:raise AssertionError('independent source/native coupling audit')
        records.append(dict(interpolation=interpolation,supplied_force=supplied,raw_source_energy=float(rows[0,1]),native_energy=a.energy,
            raw_source_work=actual_source,native_work=native_work,independent_source_work_error=source_error,independent_native_work_error=native_error,
            source_native_force_difference=float(np.max(abs(atoms[0][:,7:10]-a.forces)))))
    return records


def native_controls(args):
    rows=[];refinement=[];s=replace(angular_state(),cell=Cell(angular_state().cell.lengths))
    for interpolation,supplied in product(('linear','spline'),(False,True)):
        p=model(interpolation,supplied);label=interpolation+'-'+str(supplied)
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*5)),('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls))
                name='ensemble-'+label+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',label,drifts,ratios))
        refinement.append(dict(case=label,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for n in (5,11):
        for label,p in profiles(n):
            label+='-'+str(n)
            for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
            for index,(t1,t2) in enumerate(((.3,.4),(.9,.3),(.3,1.2),(.9,1.2),(1.7,.9),(2.3,.9),(2.3,2.4))):
                rows.append(compare(args,label+'-scan-'+str(index),p,s=angular_state(theta1=t1,theta2=t2)))
    for n in (5,11):
        p=model(resolution=n);rows.append(compare(args,'reversed-'+str(n),replace(p,dihedrals=((3,2,1,0,1),))))
        s=angular_state();positions=list(s.positions);positions[0]=(positions[0][0]+s.cell.lengths[0],*positions[0][1:])
        rows.append(compare(args,'wound-'+str(n),p,s=replace(s,positions=positions)))
    native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),coupling_audits=coupling_audits(args),native_ensembles=native,refinement=refinement,
        exact_continuations=sum(r['exact_restart'] for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

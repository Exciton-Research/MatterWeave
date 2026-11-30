"""Spherical torsion/bend expansions, generalized work and smooth-limit audits."""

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
from tests.test_spherical_dihedrals import models,angular_state,angular_oracle,write_data


def compare(args,label,p,bath='static',s=None):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=angular_state() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    data=root/'molecule.data';write_data(data,p,s);options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,steps,data_file=data,
        pre_commands=('dihedral_style spherical',),fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options))
    errors=np.zeros(7);corrections=[];raw_pressure_error=0.
    for f,t,a,cell in zip(frames,rows,atoms,cells):
        geometry=f.settings.cell or Cell(f.settings.box)
        source=replace(s,positions=a[:,1:4],cell=cell);first,second=p.dihedrals[0][:2]
        left=np.array(source.displacement(first,second));moment=2*np.outer(left,a[first,7:10])
        correction=np.array([moment[i,j] for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))])/cell.volume
        corrections.append(dict(source_missing_virial=moment.tolist(),pressure_correction=correction.tolist()))
        raw_pressure_error=max(raw_pressure_error,float(np.max(abs(np.array(f.pressure_tensor)-t[5:11]))))
        errors=np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-t[1]),abs(f.kinetic_energy-t[2]),np.max(abs(np.array(f.pressure_tensor)-(t[5:11]+correction))),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>5e-11:raise AssertionError((name,errors))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n')
    (root/'virial-corrections.json').write_text(json.dumps(corrections,indent=2)+'\n')
    record=dict(case=name,frames=len(frames),exact_restart=bool(steps),raw_source_pressure_error=raw_pressure_error,
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent():
    rows=[]
    for index,p in enumerate(models()):
        for phi,t1,t2 in product((.2,.9,2.3,5.1),(.4,1.1),(1.4,2.4)):
            s=angular_state(phi,t1,t2);a=evaluate(s,(p,));energy,slopes=angular_oracle(p,phi,t1,t2)
            directions=((0.,-1.2*sin(t2)*sin(phi),1.2*sin(t2)*cos(phi)),(-1.1*sin(t1),1.1*cos(t1),0.),
                (1.2*sin(t2),1.2*cos(t2)*cos(phi),1.2*cos(t2)*sin(phi)))
            errors=[abs(a.energy-energy)]
            errors.extend(abs(sum(x*y for x,y in zip(force,direction))+slope) for force,direction,slope in
                zip((a.forces[3],a.forces[0],a.forces[3]),directions,slopes))
            error=max(errors)
            if error>6e-15:raise AssertionError(('independent angular work',index,error))
            rows.append(dict(model=index,phi=phi,theta1=t1,theta2=t2,max_error=error))
    return rows


def collinear_audit(args):
    p=models()[1];native=[];source=[];h=1e-5
    for label,y in (('minus',-h),('center',0.),('plus',h)):
        root=args.out/'audit-smooth-collinear'/label;root.mkdir(parents=True,exist_ok=True)
        s=angular_state();s=replace(s,positions=((3.,2.+y,2.),(2.,2.,2.),(3.,2.,2.),(3.,3.,2.4),s.positions[4]))
        write_data(root/'molecule.data',p,s)
        rows,atoms=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,0,data_file=root/'molecule.data',pre_commands=('dihedral_style spherical',))
        a=evaluate(s,(p,));native.append(a.energy);source.append(float(rows[0,1]))
        if label=='center':nw=a.forces[0][1];sw=float(atoms[0][0,8])
    ng,sg=-(native[2]-native[0])/(2*h),-(source[2]-source[0])/(2*h)
    if abs(nw-ng)>2e-9 or abs(sw-sg)<.1:raise AssertionError(('smooth collinear audit',nw,ng,sw,sg))
    return dict(native_force=nw,native_negative_energy_derivative=ng,raw_source_force=sw,
        raw_source_negative_energy_derivative=sg,native_gradient_error=abs(nw-ng))


def native_controls(args):
    rows=[];refinement=[];s=replace(angular_state(),cell=Cell(angular_state().cell.lengths))
    for index,p in enumerate(models()):
        for geometry,params in (('point',{}),('sphere',dict(radii=(.2,)*5)),('body',dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5))):
            for bath,controls in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),('langevin',dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**params,**controls))
                name='ensemble-'+str(index)+'-'+geometry+'-'+bath;continuation(args.out/(name+'.npz'),frames);rows.append(dict(case=name,exact_restart=True))
        drifts=[]
        for dt in (.004,.002,.001):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=dt,steps=round(.04/dt)))
            energies=[f.potential_energy+f.kinetic_energy for f in frames];drifts.append(max(abs(e-energies[0]) for e in energies))
        ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.7<r<4.3 for r in ratios):raise AssertionError(('NVE refinement',index,drifts,ratios))
        refinement.append(dict(model=index,max_energy_drifts=drifts,ratios=ratios))
    return rows,refinement


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True);rows=[]
    for index,p in enumerate(models()):
        label='model-'+str(index)
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
        for i,phi in enumerate((.2,.9,2.3,5.1)):rows.append(compare(args,label+'-phi-'+str(i),p,s=angular_state(phi)))
        for i,(t1,t2) in enumerate(((.4,1.4),(1.1,2.4),(2.3,.7))):rows.append(compare(args,label+'-bend-'+str(i),p,s=angular_state(theta1=t1,theta2=t2)))
    for index,p in enumerate(models()[:2]):
        rows.append(compare(args,'reversed-'+str(index),replace(p,dihedrals=((3,2,1,0,1),))))
        s=angular_state();x=list(s.positions);x[0]=(x[0][0]+s.cell.lengths[0],*x[0][1:])
        rows.append(compare(args,'wound-'+str(index),p,s=replace(s,positions=x)))
    p=replace(models()[0],coefficients=((1,((.3,0.,0.,2.,1.,0.,1.,0.,0.,2.),)),));rows.append(compare(args,'pure-bend',p))
    p=replace(p,coefficients=((1,((.1,0.,0.,2.,0.,0.,3.,0.,0.,4.),)),));rows.append(compare(args,'constant',p))
    native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),collinear_audit=collinear_audit(args),native_ensembles=native,refinement=refinement,
        exact_continuations=sum(r['exact_restart'] for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

"""Periodic torsion tables, independent cyclic splines and conservative work."""

import argparse
from dataclasses import replace
from itertools import product
import json
from math import atan2,pi
from pathlib import Path
import platform

import numpy as np

from matterweave import Cell,evaluate,NoseHoover,IsotropicNPT,Langevin
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.particle_expressions import continuation
from tests.test_dihedral_tables import model,write_data,write_table,independent_curves,PERIOD
from tests.test_spherical_dihedrals import angular_state


def coordinate(s,p):
    i,j,k,l=p.dihedrals[0][:4];a,b,c=(np.array(v) for v in (s.displacement(i,j),s.displacement(k,j),s.displacement(l,k)))
    first,last=np.cross(b,a),np.cross(b,c)
    return atan2(np.linalg.norm(b)*float(first@c),float(first@last))%PERIOD


def compare(args,label,p,bath='static',s=None,degrees=True):
    name=label+'-'+bath;root=args.out/name;root.mkdir(parents=True,exist_ok=True);s=angular_state() if s is None else s
    if bath=='npt':s=replace(s,cell=Cell(s.cell.lengths))
    data=root/'molecule.data';write_data(data,p,s);write_table(root/'torsion.table',p,degrees=degrees);options,fixes={},[]
    if bath=='nvt':
        options['nvt']=NoseHoover(.1,.3,tchain=3);fixes=['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath=='npt':
        options['npt']=IsotropicNPT(.1,.001,.3,1.,mtk=False,tchain=3,pchain=3)
        fixes=['unfix integrate','fix bath all npt temp .1 .1 .3 iso .001 .001 1 mtk no tchain 3 pchain 3 fixedpoint 0 0 0',
            'fix_modify bath temp full press tensor']
    steps=0 if bath=='static' else 12
    rows,atoms,cells=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,steps,data_file=data,
        pre_commands=('dihedral_style table '+p.interpolation+' '+str(p.resolution),),fixes=fixes,record_cells=True,independent_thermo=True)
    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=steps,pressure=True,**options))
    errors=np.zeros(7);sample=independent_curves(p);raw_error=0.;corrections=[]
    for frame,t,a,cell in zip(frames,rows,atoms,cells):
        source=replace(s,positions=a[:,1:4],cell=cell);q=coordinate(source,p);energy,force,raw,mean=sample(q);offset=raw-energy
        raw_error=max(raw_error,abs(raw-t[1]));corrections.append(dict(phi=q,independent_raw_energy=raw,conservative_energy=energy,source_minus_native_energy=offset))
        geometry=frame.settings.cell or Cell(frame.settings.box)
        errors=np.maximum(errors,[np.max(abs(frame.positions-a[:,1:4])),np.max(abs(frame.velocities-a[:,4:7])),np.max(abs(frame.forces-a[:,7:10])),
            abs(frame.potential_energy-(t[1]-offset)),abs(frame.kinetic_energy-t[2]),np.max(abs(np.array(frame.pressure_tensor)-t[5:11])),np.max(abs(np.array(geometry.vectors)-cell.vectors))])
    if max(errors)>5e-11 or raw_error>2e-13:raise AssertionError((name,errors,raw_error))
    if steps:continuation(root/'restart.npz',frames)
    (root/'thermo.json').write_text(json.dumps(rows.tolist())+'\n');(root/'energy-corrections.json').write_text(json.dumps(corrections,indent=2)+'\n')
    record=dict(case=name,frames=len(frames),exact_restart=bool(steps),independent_raw_energy_error=raw_error,
        removed_roundoff_mean=p._terms[0].curve.mean_force,max_raw_energy_offset=max(abs(r['source_minus_native_energy']) for r in corrections),
        max_errors=dict(zip(('position','velocity','force','energy','kinetic','pressure','cell'),map(float,errors))))
    print(json.dumps(record),flush=True);return record


def independent():
    rows=[]
    for interpolation,supplied,n in product(('linear','spline'),(False,True),(5,11)):
        p=model(interpolation,supplied,n);oracle=independent_curves(p);curve=p._terms[0].curve
        for i in range(17):
            q=-.2+i*PERIOD/16;energy,force,raw,mean=oracle(q);actual=curve.sample(q)
            error=max(abs(actual[0]-energy),abs(actual[1]-force),abs(curve.source_energy(q)-raw))
            if error>3e-15:raise AssertionError(('independent periodic oracle',interpolation,supplied,n,q,error))
            rows.append(dict(interpolation=interpolation,supplied_force=supplied,resolution=n,phi=q,max_error=error))
    return rows


def work_audits(args):
    records=[];q=.9;h=1e-5
    for interpolation,supplied in product(('linear','spline'),(False,True)):
        p=model(interpolation,supplied,5);source=[];native=[]
        for label,phi in (('minus',q-h),('center',q),('plus',q+h)):
            name='audit-work-'+interpolation+'-'+str(supplied)+'-'+label;compare(args,name,p,s=angular_state(phi))
            source.append(json.loads((args.out/(name+'-static')/'thermo.json').read_text())[0][1]);native.append(p._terms[0].curve.sample(phi)[0])
        force=p._terms[0].curve.sample(q)[1];ng=-(native[2]-native[0])/(2*h);sg=-(source[2]-source[0])/(2*h)
        if abs(force-ng)>2e-10:raise AssertionError('conservative force integral')
        if (interpolation=='linear' or supplied) and abs(force-sg)<.01:raise AssertionError('independent source energy interpolation')
        records.append(dict(interpolation=interpolation,supplied_force=supplied,native_force=force,
            native_negative_energy_derivative=ng,raw_source_negative_energy_derivative=sg,native_gradient_error=abs(force-ng)))
    return records


def projection_audit(args):
    p=model('spline',True);label,x,e,f=p.coefficients[0];row=(label,x,(0.,)*len(x),(.2,)*len(x))
    try:replace(p,coefficients=(row,))
    except ValueError as error:message=str(error)
    else:raise AssertionError('nonzero cyclic work must require explicit projection')
    projected=replace(p,coefficients=(row,),project_mean=True);root=args.out/'audit-mean-projection';root.mkdir(parents=True,exist_ok=True)
    s=angular_state();write_data(root/'molecule.data',projected,s);write_table(root/'torsion.table',projected)
    rows,atoms=reference(root,args.lmp,s,{},['pair_style zero 3.5','pair_coeff * *'],.0001,0,data_file=root/'molecule.data',pre_commands=('dihedral_style table spline 11',))
    actual=evaluate(s,(projected,));maximum=float(np.max(abs(atoms[0][:,7:10])))
    if maximum<.1 or any(any(f) for f in actual.forces):raise AssertionError('explicit mean projection source audit')
    return dict(native_default_error=message,removed_mean_force=projected._terms[0].curve.mean_force,
        raw_source_cycle_work=.2*PERIOD,raw_source_max_force=maximum,native_energy=actual.energy,native_max_force=0.)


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
    for interpolation,supplied,n in product(('linear','spline'),(False,True),(5,11)):
        p=model(interpolation,supplied,n);label=interpolation+'-'+str(supplied)+'-'+str(n)
        for bath in ('nve','nvt','npt'):rows.append(compare(args,label,p,bath))
        for i,phi in enumerate((-.01,0.,.2,.9,3.,6.27)):rows.append(compare(args,label+'-phi-'+str(i),p,s=angular_state(phi)))
    for supplied in (False,True):
        p=model(supplied=supplied);label=str(supplied);rows.append(compare(args,'radians-'+label,p,degrees=False))
        rows.append(compare(args,'reversed-'+label,replace(p,dihedrals=((3,2,1,0,1),))))
        s=angular_state();positions=list(s.positions);positions[0]=(positions[0][0]+s.cell.lengths[0],*positions[0][1:])
        rows.append(compare(args,'wound-'+label,p,s=replace(s,positions=positions)))
    native,refinement=native_controls(args)
    result=dict(python=platform.python_version(),numpy=np.__version__,lammps_revision='06428256f980b63d014d81b9ad973a6141976a1b',
        source_controls=rows,independent=independent(),work_audits=work_audits(args),projection_audit=projection_audit(args),native_ensembles=native,refinement=refinement,
        exact_continuations=sum(r['exact_restart'] for r in rows)+len(native))
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(complete=True,source_controls=len(rows),source_frames=sum(r['frames'] for r in rows),exact_continuations=result['exact_continuations'])),flush=True)


if __name__=='__main__':main()

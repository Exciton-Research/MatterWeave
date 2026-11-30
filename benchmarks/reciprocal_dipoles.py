#!/usr/bin/env python3
"""Reciprocal multipoles: actual zero/coul source, independent forces and restart."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import product
import json
from math import cos,fsum,pi,sin,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import (ReciprocalDipoleEwald,ReciprocalDipolePPPM,DipoleEwald,DipolePPPM,
                         ReciprocalEwald,ReciprocalPPPM,State,Cell,NoseHoover,IsotropicNPT,AxisNPT,evaluate,pressure_tensor)
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from matterweave.rotation import multiply
from matterweave.cell_basis import canonical_cell,rotate,rotation_quaternion
from matterweave.protocol import run_protocol
from matterweave.runfile import read_run
from benchmarks.dipoles import write_data
from benchmarks.chunk_springs import run_source,dump_rows
from benchmarks.brownian import continuation
from tests.test_reciprocal_dipoles import real_terms,PI


def system(slab=False,charged=False,skew=False):
    return State((0,1),(1.,2.),((1.,1.8,.3),(2.2,1.1,1.5)),((.01,0.,0.),(0.,.01,0.)),Cell((8.,9.,3. if slab else 8.),(.3 if skew else 0.,0.,0.),(True,True,not slab)),types=(1,2),charges=(.3,-.2 if charged else -.3),semiaxes=((.4,.5,.6),(.5,.6,.7)),quaternions=((.9,.2,.3,.1),(.8,-.1,.2,.3)),angular_momenta=((.1,.2,.3),(-.1,.3,.1)))


def model_for(kind,slab=False,charged=False,include=True):
    options=dict(cutoff=2.5,dipoles=((1,.2,.3,.4),(2,.3,-.1,.2)),alpha=.6,dielectric=1.7,neutralizing_background=charged,include_charge_charge=include,slab_factor=3. if slab else None)
    return ReciprocalDipoleEwald(kmax=12,**options) if kind=='direct' else ReciprocalDipolePPPM(mesh=(32,)*3,order=7,differentiation=kind,**options)


def motion(state,models,steps=8,**options):return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=models,dt=.0001,steps=steps,pressure=True,**options))


def matched(args):
    records=[]
    for mode,dielectric,scale,geometry in product(('direct-pure','mesh-pure','mesh-neutral','mesh-charged'),(1.,1.7),(.5,1.5),(0,1)):
        tag='-'.join(map(str,(mode,dielectric,scale,geometry)));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);charged=mode=='mesh-charged';state=system(charged=charged);state=replace(state,cell=Cell(state.cell.lengths),charges=(0.,0.) if mode.endswith('pure') else state.charges,semiaxes=((.4,)*3,(.5,)*3),quaternions=((1.,0.,0.,0.),)*2 if not geometry else state.quaternions,velocities=((0.,)*3,)*2,angular_momenta=((0.,)*3,)*2);kind='direct' if mode.startswith('direct') else 'ik';model=model_for(kind,charged=charged);model=replace(model,dielectric=dielectric,dipoles=tuple((label,*(scale*v for v in values)) for label,*values in model.dipoles));write_data(root/'system.data',state,model);source_solver='ewald/dipole' if kind=='direct' else 'pppm/dipole';commands=['units lj','atom_style hybrid sphere dipole','boundary p p p','read_data system.data']+[f'set atom {i+1} mass {mass}' for i,mass in enumerate(state.masses)]+['pair_style zero/coul 2.5','pair_coeff * *','dielectric '+str(dielectric),'kspace_style '+source_solver+' 1e-13','kspace_modify gewald .6 '+('kmax/ewald 16 16 16' if kind=='direct' else 'mesh 32 32 32 order 7 diff ik'),'thermo 1','thermo_style custom step pe pxx pyy pzz pxy pxz pyz','thermo_modify norm no format float %.17g','dump owners all custom 1 owners.dump id fx fy fz tqx tqy tqz','dump_modify owners sort id format float %.17g','run 0'];thermo=run_source(args,root,commands,8);raw=dump_rows(root/'owners.dump',2)[0];result=evaluate(state,(model,),virial=True);background=-pi*fsum(state.charges)**2/(2*model.alpha**2*state.cell.volume*dielectric);correction=np.asarray((background,background,background,0.,0.,0.))/state.cell.volume;raw_pressure=float(np.max(abs(np.asarray(pressure_tensor(state,result))-thermo[0][2:])));errors=(abs(result.energy-thermo[0][1]),float(np.max(abs(np.asarray(result.forces)-raw[:,1:4]))),float(np.max(abs(np.asarray(result.torques)-raw[:,4:7]))),float(np.max(abs(np.asarray(pressure_tensor(state,result))-thermo[0][2:]-correction))))
        if not np.isfinite(errors).all() or max(errors)>(3e-12 if kind=='direct' else 3e-8):raise AssertionError(('source reciprocal dipoles',tag,errors))
        frames=motion(state,(model,));continuation(root/'phase.npz',frames,mid=3);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,charges=state.charges,box=state.cell.lengths,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=[potential_spec(model)],dt=.0001,steps=8),indent=2)+'\n');record=dict(case=tag,source_solver=source_solver,source_static_frames=1,native_continuation_frames=len(frames),raw_pressure=raw_pressure,**dict(zip(('energy_error','force_error','torque_error','corrected_pressure_error'),errors)),exact_checkpoint=True);print(json.dumps(record),flush=True);records.append(record)
    return records


def independent(args):
    records=[]
    for kind,slab,charged,include in product(('direct','analytic','ik'),(False,True),(False,True),(False,True)):
        state=system(slab,charged,True);model=model_for(kind,slab,charged,include);settings=potential_spec(model);settings.pop('style');full=evaluate(state,((DipoleEwald if kind=='direct' else DipolePPPM)(**settings),),virial=True);partial=evaluate(state,(model,),virial=True);energy,forces,torques,virial=real_terms(state,model);error=max(abs(full.energy-partial.energy-energy),float(np.max(abs(np.asarray(full.forces)-partial.forces-forces))),float(np.max(abs(np.asarray(full.torques)-partial.torques-torques))),float(np.max(abs(np.asarray((*full.virial,*full.virial_lower))-(*partial.virial,*partial.virial_lower)-virial))))
        if error>8e-15 or evaluate(state,(replace(model,cutoff=.1),),virial=True)!=partial:raise AssertionError(('independent screened pair decomposition',kind,slab,charged,include,error))
        if not include:
            charge=ReciprocalEwald(model.cutoff,model.alpha,model.kmax,model.dielectric,charged,slab_factor=model.slab_factor) if kind=='direct' else ReciprocalPPPM(cutoff=model.cutoff,alpha=model.alpha,mesh=model.mesh,order=model.order,dielectric=model.dielectric,neutralizing_background=charged,slab_factor=model.slab_factor,differentiation=kind);combined=evaluate(state,(model,charge),virial=True);whole=evaluate(state,(replace(model,include_charge_charge=True),),virial=True);recomposition=max(abs(combined.energy-whole.energy),float(np.max(abs(np.asarray(combined.forces)-whole.forces))),float(np.max(abs(np.asarray(combined.torques)-whole.torques))),float(np.max(abs(np.asarray((*combined.virial,*combined.virial_lower))-(*whole.virial,*whole.virial_lower)))))
            if recomposition>8e-15:raise AssertionError('complete mixed/charge reciprocal recomposition')
        else:recomposition=None
        records.append(dict(case='decomposition-'+str((kind,slab,charged,include)),max_energy_force_torque_nine_virial=error,mixed_recomposition_error=recomposition,cutoff_invariance_exact=True))
    for charged,include in product((False,True),repeat=2):
        q=.4 if charged else 0.;mu=(.2,.3,.4);state=State((0,),(1.,),((.7,1.2,2.3),),((0.,)*3,),Cell((8.,)*3),charges=(q,),semiaxes=((.5,)*3,));model=ReciprocalDipoleEwald(2.5,((1,*mu),),alpha=.6,kmax=1,dielectric=1.7,neutralizing_background=charged,include_charge_charge=include);actual=evaluate(state,(model,),virial=True)
        with localcontext() as context:
            context.prec=100;D=Decimal;p=D(PI);length=D(8);a=D(.6);d=D(1.7);mu2=sum(D(v)**2 for v in mu);lam=(2*p/length)**2/(4*a*a);shell=[(-lam*s).exp() for s in (1,2,3)];wanted=4*p*mu2/(3*length**3*d)*(3*shell[0]+6*shell[1]+4*shell[2])-2*a**3*mu2/(3*p.sqrt()*d)
            if include:wanted+=D(q)**2/(p*length*d)*(3*shell[0]+3*shell[1]+D(4)/3*shell[2])-a*D(q)**2/(p.sqrt()*d)-p*D(q)**2/(2*a*a*length**3*d)
            error=abs(actual.energy-float(wanted))
        if error>3e-15 or max(abs(v) for row in actual.forces+actual.torques for v in row)>3e-16:raise AssertionError('100-digit one-site reciprocal charge/dipole shells')
        records.append(dict(case='closed-single-site-'+str((charged,include)),energy=actual.energy,expected=float(wanted),energy_error=error))
    return records


def derivatives(args):
    records=[];h=1e-5
    for kind,slab,charged in product(('direct','analytic'),(False,True),(False,True)):
        state=system(slab,charged,True);model=model_for(kind,slab,charged);actual=evaluate(state,(model,),virial=True);maximum=np.zeros(3)
        for axis in range(3):
            energy=[];rotation=[]
            for sign in (-1,1):
                positions=np.asarray(state.positions).copy();positions[0,axis]+=sign*h;energy.append(evaluate(replace(state,positions=positions),(model,)).energy);q=[cos(h/2),0.,0.,0.];q[axis+1]=sign*sin(h/2);quaternions=list(state.quaternions);quaternions[0]=multiply(q,quaternions[0]);rotation.append(evaluate(replace(state,quaternions=quaternions),(model,)).energy)
            maximum[0]=max(maximum[0],abs(actual.forces[0][axis]+(energy[1]-energy[0])/(2*h)));maximum[1]=max(maximum[1],abs(actual.torques[0][axis]+(rotation[1]-rotation[0])/(2*h)))
        basis=np.asarray(state.cell.vectors);components=((0,0),(1,1),(2,2),(1,0)) if slab else tuple(product(range(3),repeat=2))
        for index,(i,j) in enumerate(components):
            values=[]
            for sign in (-1,1):
                transform=np.eye(3);transform[i,j]+=sign*h;vectors=basis@transform;cell,rotation=canonical_cell(vectors,state.cell.periodic);turn=rotation_quaternion(rotation);positions=tuple(rotate(rotation,row) for row in np.asarray(state.positions)@transform);quaternions=tuple(multiply(turn,q) for q in state.quaternions);values.append(evaluate(replace(state,positions=positions,quaternions=quaternions,cell=cell),(model,)).energy)
            component=actual.virial[((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)).index((i,j))] if i<=j else actual.virial_lower[((1,0),(2,0),(2,1)).index((i,j))];maximum[2]=max(maximum[2],abs(component+(values[1]-values[0])/(2*h)))
        if max(maximum)>3e-9:raise AssertionError(('multipole reciprocal derivatives',kind,slab,charged,maximum))
        records.append(dict(case='derivatives-'+str((kind,slab,charged)),max_force=float(maximum[0]),max_torque=float(maximum[1]),max_allowed_virial=float(maximum[2]),allowed_strain_components=len(components)))
    return records


def native_controls(args):
    records=[]
    for kind,slab,bath in product(('direct','analytic','ik'),(False,True),('nve','nvt','npt')):
        state=system(slab,True,bath!='npt');model=model_for(kind,slab,True);options={}
        if bath=='nvt':options=dict(nvt=NoseHoover(.01,.3))
        elif bath=='npt':options=dict(npt=AxisNPT(.01,.001,.3,1.,axes=('x','y'),couple='xy') if slab else IsotropicNPT(.01,.001,.3,1.))
        frames=motion(state,(model,),**options);tag='native-'+str((kind,slab,bath));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=3);records.append(dict(case=tag,frames=len(frames),exact_checkpoint=True))
    for kind in ('direct','analytic'):
        root=args.out/('protocol-'+kind);root.mkdir(parents=True,exist_ok=True);state=system();model=model_for(kind);payload=dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,charges=state.charges,box=state.cell.lengths,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=[potential_spec(model)],dt=.0001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.0002)]);path=root/'input.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);path.rename(root/'archived-input.json');frames=list(run_protocol(run,pressure=True))
        for mid in (2,3,4,6):continuation(root/('phase-'+str(mid)+'.npz'),frames,mid=mid,protocol=True)
        records.append(dict(case=root.name,frames=len(frames),deleted_original_input=True,exact_checkpoints=4))
    for kind in ('direct','analytic'):
        state=replace(system(),positions=((1.,2.,1.),)*2,charges=(.3,-.3),quaternions=((1.,0.,0.,0.),)*2,velocities=((0.,)*3,)*2,angular_momenta=((0.,)*3,)*2);model=replace(model_for(kind),dipoles=((1,.2,.3,.4),(2,-.2,-.3,-.4)));frames=motion(state,(model,),steps=2);expected=-4*.6**3*(.2**2+.3**2+.4**2)/(3*sqrt(pi)*1.7)-2*.6*.3**2/(sqrt(pi)*1.7)
        if abs(frames[-1].potential_energy-expected)>2e-16 or np.any(frames[-1].forces) or np.any(frames[-1].torques):raise AssertionError('coincident moments/charges retain finite self terms')
        continuation(args.out/('coincident-'+kind+'.npz'),frames,mid=0);records.append(dict(case='coincident-'+kind,frames=len(frames),exact_checkpoint=True,energy=frames[-1].potential_energy))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);analytic=independent(args);gradients=derivatives(args);native=native_controls(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=analytic,derivatives=gradients,native=native);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_static_controls=len(source),independent_controls=len(analytic),derivative_controls=len(gradients),native_controls=len(native),exact_checkpoints=len(source)+sum(row.get('exact_checkpoints',1) for row in native))),flush=True)


if __name__=='__main__':main()

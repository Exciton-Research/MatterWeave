#!/usr/bin/env python3
"""Reciprocal-only Ewald/PPPM: zero/coul source, cell work and exact continuation."""

import argparse
from dataclasses import replace
from decimal import Decimal,localcontext
import hashlib
from itertools import combinations,product
import json
from math import erfc,exp,fsum,pi,sqrt
from pathlib import Path
import platform

import numpy as np

from matterweave import ReciprocalEwald,ReciprocalPPPM,Ewald,PPPM,ZeroPair,ZeroBonds,SpecialBonds,State,Cell,NoseHoover,IsotropicNPT,AxisNPT,evaluate,pressure_tensor
from matterweave.array_md import periodic_md
from matterweave.native import potential_spec
from matterweave.protocol import run_protocol
from matterweave.runfile import read_run
from benchmarks.native_physics import reference
from benchmarks.brownian import continuation


BONDS=((0,1,1),(1,2,1),(2,3,1))
PI='3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679'


def system(slab=False,charged=False,skew=False):
    return State(range(4),(1.,2.,1.,1.5),((1.,1.8,.3),(1.1,1.,1.),(2.2,1.1,1.5),(2.4,1.9,2.7)),((.01,0.,0.),(0.,.01,0.),(0.,0.,.01),(-.01,0.,0.)),Cell((8.,7.,3. if slab else 8.),(.6 if skew else 0.,0.,0.),(True,True,not slab)),types=(1,2,1,3),charges=(1.,-1.,.5,.25 if charged else -.5))


def model_for(kind,slab=False,charged=False):
    settings=dict(cutoff=2.5,alpha=.7,dielectric=1.7 if charged else 1.,neutralizing_background=charged,slab_factor=3. if slab else None)
    return ReciprocalEwald(kmax=12,**settings) if kind=='direct' else ReciprocalPPPM(mesh=(32,)*3,order=7,differentiation=kind,**settings)


def motion(state,models,steps=4,**options):return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,potentials=models,dt=.0001,steps=steps,pressure=True,**options))


def omitted_source_cell_work(state,model):
    q=fsum(state.charges);volume=state.cell.volume*(model.slab_factor or 1.);background=-pi*q*q/(2*model.alpha**2*volume*model.dielectric);values=np.array((background,background,background,0.,0.,0.))
    if model.slab_factor is not None:
        z=[x[2]-state.cell.lengths[2]/2 for x in state.positions];moment=fsum(a*b for a,b in zip(state.charges,z));second=fsum(a*b*b for a,b in zip(state.charges,z));slab=2*pi/(volume*model.dielectric)*(moment*moment-q*second-q*q*(state.cell.lengths[2]*model.slab_factor)**2/12);values[:3]+=(slab,slab,-slab)
    return values


def matched(args):
    records=[]
    for kind,slab,charged,skew,excluded in product(('direct','analytic','ik'),(False,True),(False,True),(False,True),(False,True)):
        tag='-'.join(map(str,(kind,int(slab),int(charged),int(skew),int(excluded))));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);state=system(slab,charged,skew);model=model_for(kind,slab,charged);weights=(0.,0.,.5) if excluded else (1.,)*3;graph=SpecialBonds(tuple(row[:-1] for row in BONDS),lj=weights,coul=weights);terms=(ZeroBonds(BONDS,((1,),)),ZeroPair(2.5,special_bonds=graph),model);source_solver='ewald' if kind=='direct' or ((skew or slab) and kind=='analytic') else 'pppm';commands=['pair_style zero/coul 2.5','pair_coeff * *','bond_style zero','bond_coeff *','dielectric '+str(model.dielectric),'kspace_style '+source_solver+' 1e-13']
        options='kmax/ewald 16 16 16' if source_solver=='ewald' else 'mesh 32 32 32 order 7 diff '+('ad' if kind=='analytic' else 'ik');commands+=['kspace_modify gewald .7 '+options+(' slab 3.' if slab else '')];source,owners=reference(root,args.lmp,state,dict(bonds=BONDS),commands,.0001,4,special='special_bonds lj/coul '+' '.join(map(str,weights)));native=motion(state,terms);maximum=np.zeros(6);corrected=np.zeros(3)
        for frame,row,raw in zip(native,source,owners):
            maximum=np.maximum(maximum,(np.max(abs(frame.positions-raw[:,1:4])),np.max(abs(frame.velocities-raw[:,4:7])),np.max(abs(frame.forces-raw[:,7:10])),abs(frame.potential_energy-row[1]),abs(frame.kinetic_energy-row[2]),np.max(abs(np.asarray(frame.pressure_tensor)-row[5:]))));observed=replace(state,positions=raw[:,1:4],velocities=raw[:,4:7]);result=evaluate(observed,(model,),virial=True);work=omitted_source_cell_work(observed,model);corrected=np.maximum(corrected,(abs(result.energy-row[1]),np.max(abs(np.asarray(result.forces)-raw[:,7:10])),np.max(abs(np.asarray(pressure_tensor(observed,result))-row[5:]-work/state.cell.volume))))
        tolerance=3e-12 if kind=='direct' else 3e-7
        if not np.isfinite(maximum).all() or max(corrected)>tolerance or max(maximum[:2])>3e-8:raise AssertionError(('reciprocal-only source',tag,maximum,corrected))
        continuation(root/'phase.npz',native,mid=2);(root/'native-input.json').write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,charges=state.charges,box=state.cell.lengths,tilts=state.cell.tilts,periodic=state.cell.periodic,potentials=[potential_spec(p) for p in terms],dt=.0001,steps=4),indent=2)+'\n');record=dict(case=tag,frames=len(native),source_solver=source_solver,native_solver=kind,source_analytic_mesh_uses_direct_reference=(skew or slab) and kind=='analytic',**dict(zip(('raw_position','raw_velocity','raw_force','raw_potential','raw_kinetic','raw_pressure'),map(float,maximum))),corrected_energy=float(corrected[0]),corrected_force=float(corrected[1]),corrected_pressure=float(corrected[2]),exact_checkpoint=True);print(json.dumps(record),flush=True);records.append(record)
    return records


def real_terms(state,model):
    energy=0.;forces=np.zeros((len(state.ids),3));virial=np.zeros(6)
    for i,j in combinations(range(len(state.ids)),2):
        delta=np.asarray(state.displacement(i,j));radius=float(np.linalg.norm(delta))
        if radius>=model.cutoff:continue
        charge=state.charges[i]*state.charges[j]/model.dielectric;value=erfc(model.alpha*radius);energy+=charge*value/radius;force=charge*(value+2*model.alpha*radius/sqrt(pi)*exp(-(model.alpha*radius)**2))*delta/radius**3;forces[i]+=force;forces[j]-=force;virial+=[delta[a]*force[b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
    return energy,forces,virial


def decomposition(args):
    records=[]
    for kind,slab,charged,skew in product(('direct','analytic','ik'),(False,True),(False,True),(False,True)):
        state=system(slab,charged,skew);model=model_for(kind,slab,charged);partial=evaluate(state,(model,),virial=True);settings=potential_spec(model);settings.pop('style');full=evaluate(state,((Ewald if kind=='direct' else PPPM)(**settings),),virial=True);energy,forces,virial=real_terms(state,model);error=max(abs(full.energy-partial.energy-energy),float(np.max(abs(np.asarray(full.forces)-partial.forces-forces))),float(np.max(abs(np.asarray(full.virial)-partial.virial-virial))))
        if error>8e-15 or evaluate(state,(replace(model,cutoff=.1),),virial=True)!=partial:raise AssertionError('independent real-space decomposition/cutoff invariance')
        records.append(dict(case='decomposition-'+str((kind,slab,charged,skew)),max_energy_force_virial=error,cutoff_invariance_exact=True))
    for single in (False,True):
        state=State(range(1 if single else 2),(1.,) if single else (1.,1.),((0.,0.,0.),) if single else ((0.,0.,0.),(4.,0.,0.)),((0.,)*3,) if single else ((0.,)*3,)*2,Cell((8.,)*3),charges=(1.,) if single else (1.,-1.));model=ReciprocalEwald(alpha=.7,kmax=1,neutralizing_background=single);actual=evaluate(state,(model,),virial=True)
        with localcontext() as context:
            context.prec=100;D=Decimal;p=D(PI);alpha=D(.7);length=D(8);lam=(2*p/length)**2/(4*alpha*alpha);shell=[(-lam*s).exp()/s for s in (1,2,3)]
            if single:wanted=(3*shell[0]+6*shell[1]+4*shell[2])/(p*length)-alpha/p.sqrt()-p/(2*alpha*alpha*length**3)
            else:wanted=4*(shell[0]+4*shell[1]+4*shell[2])/(p*length)-2*alpha/p.sqrt()
            error=abs(actual.energy-float(wanted))
        if error>3e-15 or max(abs(v) for row in actual.forces for v in row)>3e-16:raise AssertionError('100-digit closed reciprocal shells/self/background')
        records.append(dict(case='closed-single-charge' if single else 'closed-opposite-half-cell',energy=actual.energy,expected=float(wanted),energy_error=error))
    return records


def derivatives(args):
    records=[];step=1e-5
    for kind,slab,charged in product(('direct','analytic'),(False,True),(False,True)):
        state=system(slab,charged,True);model=model_for(kind,slab,charged);actual=evaluate(state,(model,),virial=True);maximum=np.zeros(2)
        for i,k in ((0,0),(1,1),(3,2)):
            values=[]
            for sign in (-1,1):
                positions=np.asarray(state.positions).copy();positions[i,k]+=sign*step;values.append(evaluate(replace(state,positions=positions),(model,)).energy)
            maximum[0]=max(maximum[0],abs(actual.forces[i][k]+(values[1]-values[0])/(2*step)))
        components=((0,0),(1,1),(2,2),(0,1)) if slab else ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2));basis=np.asarray(state.cell.vectors)
        for index,(i,j) in enumerate(components):
            values=[]
            for sign in (-1,1):
                transform=np.eye(3);transform[j,i]+=sign*step;vectors=basis@transform;cell=Cell(vectors.diagonal(),(vectors[1,0],vectors[2,0],vectors[2,1]),state.cell.periodic);values.append(evaluate(replace(state,positions=np.asarray(state.positions)@transform,cell=cell),(model,)).energy)
            maximum[1]=max(maximum[1],abs(actual.virial[index]+(values[1]-values[0])/(2*step)))
        if max(maximum)>3e-9:raise AssertionError(('reciprocal force/cell derivatives',kind,slab,charged,maximum))
        records.append(dict(case='derivatives-'+str((kind,slab,charged)),force_error=float(maximum[0]),virial_error=float(maximum[1]),allowed_strain_components=len(components)))
    return records


def native_controls(args):
    records=[]
    for kind,slab,bath in product(('direct','analytic','ik'),(False,True),('nve','nvt','npt')):
        state=system(slab,True,bath!='npt');model=model_for(kind,slab,True);options={}
        if bath=='nvt':options=dict(nvt=NoseHoover(.01,.3))
        elif bath=='npt':options=dict(npt=AxisNPT(.01,.001,.3,1.,axes=('x','y'),couple='xy') if slab else IsotropicNPT(.01,.001,.3,1.))
        frames=motion(state,(model,),steps=8,**options);tag='native-'+str((kind,slab,bath));root=args.out/tag;root.mkdir(parents=True,exist_ok=True);continuation(root/'phase.npz',frames,mid=3);records.append(dict(case=tag,frames=len(frames),exact_checkpoint=True))
    for kind in ('direct','analytic'):
        state=system();model=model_for(kind);tag='protocol-'+kind;root=args.out/tag;root.mkdir(parents=True,exist_ok=True);payload=dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,charges=state.charges,box=state.cell.lengths,potentials=[potential_spec(model)],dt=.0001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.0002)]);path=root/'input.json';path.write_text(json.dumps(payload,indent=2)+'\n');run=read_run(path);path.rename(root/'archived-input.json');frames=list(run_protocol(run,pressure=True))
        for mid in (2,3,4,6):continuation(root/('phase-'+str(mid)+'.npz'),frames,mid=mid,protocol=True)
        records.append(dict(case=tag,frames=len(frames),deleted_original_input=True,exact_checkpoints=4))
    for kind in ('direct','analytic'):
        state=State((0,1),(1.,1.),((1.,2.,3.),)*2,((0.,)*3,)*2,Cell((8.,)*3),charges=(1.,-1.));model=model_for(kind);frames=motion(state,(model,),steps=2)
        if abs(frames[-1].potential_energy+1.4/sqrt(pi))>2e-16 or np.any(frames[-1].forces) or np.any(frames[-1].velocities):raise AssertionError('coincident opposite charges are finite reciprocal-only self terms')
        continuation(args.out/('coincident-'+kind+'.npz'),frames,mid=0);records.append(dict(case='coincident-'+kind,frames=len(frames),exact_checkpoint=True,energy=frames[-1].potential_energy))
    return records


def source_ad_slab_audits(args):
    records=[]
    for charged in (False,True):
        state=replace(system(True,charged),velocities=((0.,)*3,)*4);model=model_for('analytic',True,charged);root=args.out/('source-ad-slab-'+str(charged));root.mkdir(parents=True,exist_ok=True);commands=['pair_style zero/coul 2.5','pair_coeff * *','dielectric '+str(model.dielectric),'kspace_style pppm 1e-13','kspace_modify gewald .7 mesh 32 32 32 order 7 diff ad slab 3.'];observations=[]
        for tag,offset in (('base',0.),('minus',-1e-5),('plus',1e-5)):
            target=root/tag;target.mkdir(parents=True,exist_ok=True);positions=np.asarray(state.positions).copy();positions[0,2]+=offset;view=replace(state,positions=positions);thermo,owners=reference(target,args.lmp,view,{},commands,.0001,0);observations.append((thermo[0,1],owners[0][:,7:10]))
        energy,force=observations[0];gradient=-(observations[2][0]-observations[1][0])/(2e-5);native=evaluate(state,(model,),virial=True);native_force=np.asarray(native.forces);volume=state.cell.volume*3.;q=fsum(state.charges);moment=fsum(a*x[2] for a,x in zip(state.charges,state.positions));slab_force=np.asarray([-4*pi/(volume*model.dielectric)*a*(moment-q*x[2]) for a,x in zip(state.charges,state.positions)]);rescaled=force.copy();rescaled[:,2]=(force[:,2]-slab_force)/3.+slab_force;corrected=float(np.max(abs(native_force-rescaled)));native_gradient=abs(native_force[0,2]-gradient);source_gradient=abs(force[0,2]-gradient)
        if corrected>2e-7 or native_gradient>2e-7 or source_gradient<1e-3 or abs(energy-native.energy)>3e-12:raise AssertionError(('actual source analytic slab force/energy audit',charged,corrected,native_gradient,source_gradient))
        row=dict(case=root.name,charged=charged,source_force_z=float(force[0,2]),source_energy_negative_gradient=gradient,native_force_z=float(native_force[0,2]),native_source_gradient_error=native_gradient,source_force_gradient_error=source_gradient,rescaled_padded_height_max_force_error=corrected,reason='Source fieldforce_ad multiplies the mesh z derivative by nz_pppm/physical_z, while charge assignment and Green functions use the slab-padded height; native uses the reciprocal padded cell.');print(json.dumps(row),flush=True);records.append(row)
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--lmp',required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();args.lmp=str(Path(args.lmp).resolve());args.out.mkdir(parents=True,exist_ok=True);source=matched(args);independent=decomposition(args);gradients=derivatives(args);native=native_controls(args);audits=source_ad_slab_audits(args);result=dict(python=platform.python_version(),numpy=np.__version__,source_revision='06428256f980b63d014d81b9ad973a6141976a1b',executable_sha256=hashlib.sha256(Path(args.lmp).read_bytes()).hexdigest(),source=source,independent=independent,derivatives=gradients,native=native,source_audits=audits);(args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(complete=True,source_controls=len(source),source_frames=sum(row['frames'] for row in source),independent_controls=len(independent),derivative_controls=len(gradients),native_controls=len(native),source_audits=len(audits),exact_checkpoints=len(source)+sum(row.get('exact_checkpoints',1) for row in native))),flush=True)


if __name__=='__main__':main()

"""Reactive source energies plus independent dense mutual-polarization minima."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
from itertools import product
import json
from math import pi,sin,cos,sqrt
import os
from pathlib import Path
import platform
import shutil

import numpy as np

from matterweave import (COMB,ReaxFF,Cell,State,ReactivePolarization,InducedDipoles,DipoleCut,
    NoseHoover,IsotropicNPT,evaluate)
from matterweave.array_md import periodic_md
from benchmarks.native_physics import reference
from benchmarks.comb import cases,table_difference,continuation


def polar_energy(state,p):
    """Independent Cartesian dense point functional, solved by NumPy."""
    count=len(state.ids);kernel=p.electrostatics
    # Benchmark polarizabilities are isotropic four-column normalized rows.
    alpha={row[0]:row[1] for row in p.polarizabilities}
    matrix=np.diag(np.repeat([1/alpha[t] for t in state.types],3))
    electric=np.tile(p.field,(count,1));coupling=1/kernel.dielectric
    for i in range(count):
        for j in range(i):
            delta=np.asarray(state.displacement(i,j));r=float(np.linalg.norm(delta))
            if r>=kernel.cutoff:continue
            normal=delta/r
            interaction=coupling*(np.eye(3)-3*np.outer(normal,normal))/r**3
            matrix[3*i:3*i+3,3*j:3*j+3]=interaction
            matrix[3*j:3*j+3,3*i:3*i+3]=interaction
            electric[i]+=coupling*state.charges[j]*delta/r**3
            electric[j]-=coupling*state.charges[i]*delta/r**3
    moments=np.linalg.solve(matrix,electric.ravel())
    field=-sum(q*float(np.dot(p.field,x)) for q,x in zip(state.charges,state.positions))
    return float(-.5*np.dot(electric.ravel(),moments)+field),moments.reshape(count,3)


def source_energy(args,state,p,directory):
    directory.mkdir(parents=True,exist_ok=True);base=p.reactive
    filename='ffield.comb' if type(base) is COMB else 'ffield.reax.cho'
    path=os.path.relpath(args.out/filename,directory)
    if type(base) is COMB:
        commands=['pair_style comb','pair_coeff * * '+path+' '+' '.join(e for _,e in base.type_elements)]
        units='metal';correction=table_difference(state,base)
    else:
        commands=['pair_style reaxff NULL checkqeq no tabulate 0',
            'pair_coeff * * '+path+' '+' '.join(e for _,e in base.type_elements)]
        units='real';correction=0.
    rows,atoms=reference(directory,args.lmp,state,{},commands,.00001,0,units=units,charges=True)
    polar,moments=polar_energy(state,p.polarization)
    return float(rows[0,1])-correction+polar,float(rows[0,1]),correction,atoms[0][:,7:10]


def compare(args,name,state,p):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    result=evaluate(state,[p],virial=True);snapshot=replace(state,charges=result.charges)
    energy,raw,correction,source_force=source_energy(args,snapshot,p,root/'baseline')
    reactive=p.reactive.evaluate_equilibrated(snapshot)
    raw_force=float(np.max(abs(np.asarray(reactive.forces)-source_force)))
    independent_polar,independent_moments=polar_energy(snapshot,p.polarization)
    moment_error=float(np.max(abs(np.asarray(p.induced_dipoles(state))-independent_moments)))
    error=abs(result.energy-energy)
    if error>2e-8 or moment_error>2e-12:raise AssertionError(('joint reactive source energy',name,error,moment_error))
    # Each system is a symmetric side-center-side trimer. Charges are
    # q, Q-2q, q. Source energies and the independent dense polarization
    # supply the entire one-dimensional reference minimization.
    samples=[]
    def objective(q):
        stateq=replace(state,charges=(q,p.total_charge-2*q,q))
        e=source_energy(args,stateq,p,root/'minimum'/str(len(samples)))[0]
        samples.append(dict(side_charge=q,energy=e));return e
    ratio=(sqrt(5)-1)/2;left,right=-2.,1.
    a=right-ratio*(right-left);b=left+ratio*(right-left);ea,eb=objective(a),objective(b)
    for _ in range(64):
        if ea<eb:right,b,eb=b,a,ea;a=right-ratio*(right-left);ea=objective(a)
        else:left,a,ea=a,b,eb;b=left+ratio*(right-left);eb=objective(b)
    q=.5*(left+right);minimum=objective(q)
    charge_error=max(abs(x-y) for x,y in zip(result.charges,(q,p.total_charge-2*q,q)))
    if charge_error>3e-6 or abs(result.energy-minimum)>2e-8:
        raise AssertionError(('joint independent source minimum',name,charge_error,result.energy-minimum))
    (root/'charge-samples.json').write_text(json.dumps(samples,indent=2)+'\n')
    h=5e-6;jobs=[]
    for i,axis in product(range(3),range(3)):
        for sign in (-2,-1,1,2):
            x=[list(row) for row in snapshot.positions];x[i][axis]+=sign*h
            jobs.append((('force',i,axis,sign),replace(snapshot,positions=x)))
    for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
        for sign in (-2,-1,1,2):
            x=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in snapshot.positions]
            jobs.append((('work',index,0,sign),replace(snapshot,positions=x)))
    def probe(job):
        key,s=job
        return key,source_energy(args,s,p,root/'probes'/('-'.join(map(str,key))))[0]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:values=dict(pool.map(probe,jobs))
    force_error=work_error=0.
    for i,axis in product(range(3),range(3)):
        e=[values['force',i,axis,k] for k in (-2,-1,1,2)]
        force=-(e[0]-8*e[1]+8*e[2]-e[3])/(12*h)
        force_error=max(force_error,abs(result.forces[i][axis]-force))
    for index in range(6):
        e=[values['work',index,0,k] for k in (-2,-1,1,2)]
        work=-(e[0]-8*e[1]+8*e[2]-e[3])/(12*h)
        work_error=max(work_error,abs(result.virial[index]-work))
    if force_error>2e-6 or work_error>2e-6:
        raise AssertionError(('joint source energy derivatives',name,force_error,work_error))
    (root/'energy-probes.json').write_text(json.dumps([
        dict(kind=k[0],index=k[1],axis=k[2],offset=k[3],energy=v) for k,v in values.items()],indent=2)+'\n')
    row=dict(case=name,source_energy_difference=error,source_raw_reactive_energy=raw,
        raw_reactive_energy_difference=abs(reactive.energy-raw),raw_reactive_force_difference=raw_force,
        source_table_correction=correction,independent_polar_energy=independent_polar,
        native_charges=result.charges,independent_side_charge=q,max_charge_difference=charge_error,
        minimum_energy_difference=abs(result.energy-minimum),charge_samples=len(samples),source_energy_probes=len(jobs),
        max_moment_difference=moment_error,max_force_derivative_difference=force_error,
        max_work_derivative_difference=work_error,charge_residual=p.solve(state).residual)
    print(json.dumps(row),flush=True);return row


def dynamics(args,name,state,p):
    state=replace(state,masses=(1.,2.,1.),velocities=((.01,.02,-.01),(-.01,.02,-.01),(.01,-.02,-.01)))
    drifts=[]
    for dt in (.0004,.0002,.0001):
        frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
            potentials=[p],dt=dt,steps=round(.008/dt),pressure=True))
        energy=lambda f:f.potential_energy+f.kinetic_energy
        drifts.append(max(abs(energy(f)-energy(frames[0])) for f in frames))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.3<r<4.7 for r in ratios):raise AssertionError(('joint reactive refinement',name,drifts,ratios))
    for bath,options in (('nve',{}),('nvt',dict(nvt=NoseHoover(.02,.3))),
            ('npt',dict(npt=IsotropicNPT(.02,.00001,.3,.7)))):
        frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
            potentials=[p],dt=.0001,steps=8,pressure=True,**options))
        continuation(args.out/(name+'-'+bath+'.npz'),frames)
    row=dict(case=name,dt=[.0004,.0002,.0001],duration=.008,max_energy_drifts=drifts,
        refinement_ratios=ratios,exact_continuations=3)
    print(json.dumps(row),flush=True);return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    for filename in ('ffield.comb','ffield.reax.cho'):shutil.copyfile(args.potentials/filename,args.out/filename)
    definitions=[]
    from matterweave.comb_parameters import read_records
    for name,s,mapping in cases(read_records(args.potentials/'ffield.comb')):
        if not name.endswith('-oxide') or len(s.ids)!=3:continue
        base=COMB.from_file(args.potentials/'ffield.comb',type_elements=mapping)
        definitions.append(('comb-'+name,s,base,.0005,14.399645))
    for name,r,angle,side,center in (('water',.97,104.5,'H','O'),('bent-carbon-dioxide',1.17,170.,'O','C')):
        base=ReaxFF.from_file(args.potentials/'ffield.reax.cho')
        active=tuple(e for e in base.elements if e in (side,center));mapping=tuple(enumerate(active,1))
        base=replace(base,type_elements=mapping)
        x,y=r*sin(angle*pi/360),r*cos(angle*pi/360)
        positions=tuple(tuple(v+6 for v in row) for row in ((-x,y,0.),(0.,0.,0.),(x,y,0.)))
        s=State((0,1,2),(1.,2.,1.),positions,((0.,)*3,)*3,Cell((26.,)*3),
            types=(active.index(side)+1,active.index(center)+1,active.index(side)+1))
        definitions.append(('reaxff-'+name,s,base,.0002,332.06371))
    rows=[];refinements=[]
    for name,s,base,alpha,coupling in definitions:
        polar=InducedDipoles(tuple((t,alpha) for t,_ in base.type_elements),
            DipoleCut(6.,tuple((t,0.,0.,0.) for t,_ in base.type_elements),dielectric=1/coupling,include_charge_charge=False))
        for total in (0.,.2):
            p=ReactivePolarization(base,polar,total_charge=total,tolerance=1e-10)
            tag=name+('-charged' if total else '-neutral')
            rows.append(compare(args,tag,s,p))
            # COMB's explicitly consistent point-force shift is used for dynamics.
            if type(base) is COMB:p=replace(p,reactive=replace(base,coulomb_mode='force_shift'))
            refinements.append(dynamics(args,tag,s,p))
    result=dict(python=platform.python_version(),numpy=np.__version__,comparisons=rows,energy_refinement=refinements,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial MANYBODY/REAXFF',
        potential_sha256={f:hashlib.sha256((args.out/f).read_bytes()).hexdigest() for f in ('ffield.comb','ffield.reax.cho')},
        conventions='This is an explicit mathematical sum of reactive energy and mutual polarization, not a '
        'claim that published COMB/ReaxFF fits were fitted with these added polarizabilities. Unchanged '
        'source supplies reactive energies at supplied charges; independent NumPy Cartesian dipole matrices '
        'supply the complete minimized polarization energy. Source COMB lookup differences are accounted '
        'by the independent table-energy correction retained in the COMB benchmark. Golden source-energy '
        'searches independently minimize symmetric trimers. Source finite differences plus that independent '
        'polarization verify relaxed forces and work. Native joint minimization checks the eliminated '
        'charge Hessian and dipole Hessian. Charge-charge electrostatics remains solely in the reactive '
        'model; extra dipolar kernels have include_charge_charge=false. All native continuations embed '
        'both complete functionals and all equilibrium charges.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

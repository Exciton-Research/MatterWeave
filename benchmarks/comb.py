"""COMB published energies, independent source derivatives and charge minima."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
from itertools import product
import json
from math import cos,erfc,fsum,pi,sin,sqrt
import os
from pathlib import Path
import platform
import shutil

import numpy as np

from matterweave import COMB,Cell,IsotropicNPT,NoseHoover,State,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from matterweave.streitz import slater_integral
from benchmarks.native_physics import reference


def cases(records):
    pure=tuple(row[0] for row in records if row[0]==row[1]==row[2])
    def make(name,symbols,positions,charges):
        active=tuple(e for e in pure if e in set(symbols))
        labels={e:i+1 for i,e in enumerate(active)}
        types=tuple(labels[e] for e in symbols)
        s=State(tuple(range(len(symbols))),tuple(float(t) for t in types),
            tuple(tuple(x+20. for x in row) for row in positions),((0.,)*3,)*len(symbols),
            Cell((40.,)*3),types=types,charges=charges)
        return name,s,tuple(enumerate(active,1))
    result=[]
    for element,r in (('Si',2.4),('Cu',2.5),('Ti',2.8),('Hf',3.2),('O',1.5),('Zr',3.1),('U',3.2)):
        result.append(make(element+'-dimer',(element,element),((0.,)*3,(r,0.,0.)),(.2,-.2)))
    result.append(make('Si-tetrahedron',('Si',)*4,((0.,)*3,(2.35,0.,0.),(-.8,2.2,0.),(-.7,-1.,2.)),(.15,-.05,-.05,-.05)))
    for element,r in (('Si',1.65),('Cu',1.95),('Ti',1.75),('Hf',2.2)):
        x,y=r*sin(55*pi/180),r*cos(55*pi/180)
        result.append(make(element+'-oxide',('O',element,'O'),((-x,y,0.),(0.,)*3,(x,y,0.)),(-.5,1.,-.5)))
    # Keep O-O edges away from the piecewise cutoff's inner endpoint at 2.6.
    cube=((0.,)*3,)+tuple(tuple(1.31*s for s in signs) for signs in product((-1,1),repeat=3))
    result.append(make('Hf-overcoordination',('Hf',)+('O',)*8,cube,(1.6,)+(-.2,)*8))
    for metal in ('Cu','Hf'):
        result.append(make('Si-'+metal+'-oxide',('Si',metal,'O','O'),
            ((0.,)*3,(2.8,0.,0.),(1.4,1.9,0.),(1.2,-1.7,.2)),(.8,.4,-.6,-.6)))
    return result


def table_difference(state,p):
    """Source tabulated charge energy minus analytic native charge energy.

    This independently evaluates only the known kernel/shift convention;
    source still supplies every short-range and atomic energy term.
    """
    rc=p._coulomb_cutoff;rs=p._overlap_cutoff
    point=erfc(.2*rc)/rc
    force=(point/rc+.4/sqrt(pi)*np.exp(-(.2*rc)**2)/rc)/rc
    energy=0.
    for i in range(len(state.ids)):
        for j in range(i):
            a,b=p._labels[state.types[i]],p._labels[state.types[j]]
            if a is None or b is None:continue
            first,second=p._params[a,b,b],p._params[b,a,a]
            delta=state.displacement(i,j);r=sqrt(sum(x*x for x in delta))
            if r>first.coulcut:continue
            za,zb=first.esm1,second.esm1
            edge,dedge=slater_integral(za,zb,rs);edge-=1/rs;dedge+=1/rs**2
            def overlap(x):return slater_integral(za,zb,x)[0]-1/x-edge-(x-rs)*dedge
            lookup=min(rs-.002,max(.102,r));index=int((lookup-.1)/.001)-1
            if (lookup-.1)/.001-index>.5:index+=1
            t=(lookup-.1-index*.001)/.001
            weights=((t*t-t)/2,1-t*t,(t*t+t)/2)
            grid=[.1+(index+k)*.001 for k in range(3)]
            approximate=fsum(w*erfc(.2*x) for w,x in zip(weights,grid))/r-point+fsum(w*overlap(x) for w,x in zip(weights,grid))
            exact=erfc(.2*r)/r-point+overlap(r)
            if p.coulomb_mode=='force_shift':exact+=.5*force*(r*r-rc*rc)
            energy+=p.coupling*state.charges[i]*state.charges[j]*(approximate-exact)
    return float(energy)


def source(args,state,p,directory,*,charge_fix=False,steps=0):
    directory.mkdir(parents=True,exist_ok=True)
    parameter_path=os.path.relpath(args.out/'ffield.comb',directory)
    commands=['pair_style comb','pair_coeff * * '+parameter_path+' '+' '.join(e for _,e in p.type_elements)]
    fixes=()
    if charge_fix:
        commands.append('run 0')
        fixes=('fix charges all qeq/comb 1 1e-10',)
    return reference(directory,args.lmp,state,{},commands,.00001,steps,units='metal',fixes=fixes,charges=True)


def corrected_energy(args,state,p,directory):
    rows,_=source(args,state,p,directory)
    return float(rows[0,1])-table_difference(state,p)


def compare(args,name,state,p,*,gradients=True):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    rows,atoms=source(args,state,p,root/'baseline')
    native=evaluate(state,[p],virial=True)
    raw_energy=abs(native.energy-rows[0,1]);correction=table_difference(state,p)
    corrected=abs(native.energy-rows[0,1]+correction)
    raw_force=float(np.max(abs(np.asarray(native.forces)-atoms[0][:,7:10])))
    raw_work=float(np.max(abs(np.asarray(native.virial)-
        (rows[0,5:11]*state.cell.volume/1.6021765e6))))
    if corrected>2e-9:raise AssertionError(('COMB source energy',name,native.energy,rows[0,1],correction,corrected))
    h=5e-6;jobs=[]
    if gradients:
        for i,axis in product(range(len(state.ids)),range(3)):
            for sign in (-2,-1,1,2):
                x=[list(row) for row in state.positions];x[i][axis]+=sign*h
                jobs.append((('force',i,axis,sign),replace(state,positions=x)))
        for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            for sign in (-2,-1,1,2):
                x=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in state.positions]
                jobs.append((('work',index,0,sign),replace(state,positions=x)))
    def run(job):
        key,snapshot=job
        path=root/'probes'/('-'.join(map(str,key)))
        return key,corrected_energy(args,snapshot,p,path)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:values=dict(pool.map(run,jobs))
    (root/'energy-probes.json').write_text(json.dumps([
        dict(kind=key[0],index=key[1],axis=key[2],offset=key[3],energy=energy)
        for key,energy in values.items()],indent=2)+'\n')
    maximum_force=maximum_work=0.
    for i,axis in product(range(len(state.ids)),range(3)) if gradients else ():
        energies=[values['force',i,axis,k] for k in (-2,-1,1,2)]
        force=-(energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
        maximum_force=max(maximum_force,abs(native.forces[i][axis]-force))
    for index in range(6) if gradients else ():
        energies=[values['work',index,0,k] for k in (-2,-1,1,2)]
        work=-(energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
        maximum_work=max(maximum_work,abs(native.virial[index]-work))
    if maximum_force>2e-7 or maximum_work>2e-7:
        raise AssertionError(('COMB independent source energy derivatives',name,maximum_force,maximum_work))
    row=dict(case=name,atoms=len(state.ids),raw_energy_difference=float(raw_energy),
        source_kernel_energy_difference=correction,corrected_energy_difference=float(corrected),
        raw_source_force_difference=raw_force,raw_source_work_difference=raw_work,
        independent_force_difference=maximum_force,independent_work_difference=maximum_work,
        source_energy_probes=len(jobs))
    print(json.dumps(row),flush=True);return row


def golden(args,name,state,p):
    # Mirror-symmetric O-M-O keeps the two oxygen charges equal. A source
    # energy-only golden search is independent of the analytic charge solver.
    root=args.out/(name+'-minimum');root.mkdir(parents=True,exist_ok=True)
    count=0;samples=[]
    def objective(q):
        nonlocal count
        charges=(q,-2*q,q)
        directory=root/('sample-'+str(count));count+=1
        energy=corrected_energy(args,replace(state,charges=charges),p,directory)
        samples.append(dict(oxygen_charge=q,energy=energy))
        return energy
    ratio=(sqrt(5)-1)/2;left,right=-2.,1.
    a=right-ratio*(right-left);b=left+ratio*(right-left);ea,eb=objective(a),objective(b)
    for _ in range(64):
        if ea<eb:
            right,b,eb=b,a,ea;a=right-ratio*(right-left);ea=objective(a)
        else:
            left,a,ea=a,b,eb;b=left+ratio*(right-left);eb=objective(b)
    reference_q=.5*(left+right);reference_energy=objective(reference_q)
    relaxed=replace(p,equilibrate_charges=True)
    solution=relaxed.solve(state);native=evaluate(state,[relaxed],virial=True)
    error=max(abs(a-b) for a,b in zip(solution.charges,(reference_q,-2*reference_q,reference_q)))
    if error>3e-6 or abs(native.energy-reference_energy)>2e-9:
        raise AssertionError(('COMB source energy minimum',name,solution,reference_q,error,native.energy,reference_energy))
    qfix=None
    try:
        rows,atoms=source(args,replace(state,charges=(0.,)*3),p,root/'source-qeq',charge_fix=True)
        charges=tuple(atoms[0][:,-1]);gradient=relaxed.charge_gradient(state,charges)
        qfix=dict(charges=charges,native_charge_difference=max(abs(a-b) for a,b in zip(charges,solution.charges)),
            native_gradient_residual=max(abs(x-fsum(gradient)/3) for x in gradient))
    except RuntimeError as exc:
        qfix=dict(error=str(exc))
    row=dict(case=name,source_energy_samples=count,source_energy_minimum_charge=reference_q,
        native_charges=solution.charges,max_charge_difference=error,
        energy_difference=abs(native.energy-reference_energy),native_residual=solution.residual,
        native_iterations=solution.iterations,source_qeq=qfix)
    (root/'samples.json').write_text(json.dumps(samples,indent=2)+'\n')
    print(json.dumps(row),flush=True);return row


def continuation(path,frames):
    middle=(len(frames)-1)//2;save_checkpoint(path,frames[middle])
    actual=list(restart(path,steps=len(frames)-1-middle,pressure=True))
    if len(actual)!=len(frames)-middle:raise AssertionError('COMB continuation count')
    for a,b in zip(actual,frames[middle:]):
        for field in ('positions','velocities','forces','charges'):
            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
        if a.pressure_tensor!=b.pressure_tensor or a.extended_energy!=b.extended_energy or a.settings.cell!=b.settings.cell:
            raise AssertionError('COMB continuation thermodynamics')


def dynamics(args,name,state,p):
    speed=.1 if name=='Hf-overcoordination' else .01
    state=replace(state,velocities=tuple((speed*(-1)**i,2*speed*(-1)**(i//2),-speed) for i in range(len(state.ids))))
    drifts=[]
    for dt in (.0004,.0002,.0001):
        frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
            charges=state.charges,potentials=[p],dt=dt,steps=round(.008/dt),pressure=True))
        energy=lambda f:f.potential_energy+f.kinetic_energy
        drifts.append(max(abs(energy(f)-energy(frames[0])) for f in frames))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.3<r<4.7 for r in ratios):raise AssertionError(('COMB energy refinement',name,drifts,ratios))
    for bath,extra in (('nve',{}),('nvt',dict(nvt=NoseHoover(.02,.3))),
        ('npt',dict(npt=IsotropicNPT(temperature=.02,pressure=.00001,tdamp=.3,pdamp=.7)))):
        frames=list(periodic_md(state.positions,state.velocities,Cell(state.cell.lengths),masses=state.masses,
            types=state.types,charges=state.charges,potentials=[p],dt=.0001,steps=8,pressure=True,**extra))
        continuation(args.out/(name+'-'+bath+'.npz'),frames)
    row=dict(case=name,dt=[.0004,.0002,.0001],duration=.008,max_energy_drifts=drifts,
        refinement_ratios=ratios,nve_exact_restart=True,nvt_exact_restart=True,npt_exact_restart=True)
    print(json.dumps(row),flush=True);return row


def source_dynamics(args,name,state,p):
    state=replace(state,charges=(0.,)*len(state.ids),velocities=tuple((.01*(-1)**i,.02*(-1)**(i//2),-.01) for i in range(len(state.ids))))
    # Source metal masses use Da; native inertial masses use eV*ps^2/A^2.
    source_state=replace(state,masses=tuple(m/1.0364269e-4 for m in state.masses))
    rows,atoms=source(args,source_state,p,args.out/(name+'-source-dynamics'),steps=10)
    frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
        charges=state.charges,potentials=[p],dt=.00001,steps=10,pressure=True))
    maximum=np.zeros(5)
    for f,t,a in zip(frames,rows,atoms):
        maximum=np.maximum(maximum,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.velocities-a[:,4:7])),
            np.max(abs(f.forces-a[:,7:10])),abs(f.potential_energy-t[1]),
            np.max(abs(np.asarray(f.pressure_tensor)-t[5:11]/1.6021765e6))])
    if max(maximum)>2e-9:raise AssertionError(('COMB matched neutral source dynamics',name,maximum))
    continuation(args.out/(name+'-source-dynamics.npz'),frames)
    row=dict(case=name,frames=len(frames),source_mass_conversion=1/1.0364269e-4,exact_restart=True,
        **dict(zip(('max_position','max_velocity','max_force','max_energy','max_pressure'),map(float,maximum))))
    print(json.dumps(row),flush=True);return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--potential',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--case',action='append',default=[])
    args=parser.parse_args();args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(args.potential,args.out/'ffield.comb')
    from matterweave.comb_parameters import read_records
    definitions=cases(read_records(args.potential));comparisons=[];minima=[];refinements=[];trajectories=[]
    for name,s,mapping in definitions:
        if args.case and name not in args.case:continue
        p=COMB.from_file(args.potential,type_elements=mapping,equilibrate_charges=False)
        for charged in (False,True):
            state=s if charged else replace(s,charges=(0.,)*len(s.ids))
            comparisons.append(compare(args,name+('-charged' if charged else '-neutral'),state,p,
                gradients=charged or name in ('Ti-oxide','Hf-overcoordination')))
        if name.endswith('-oxide') and len(s.ids)==3:
            minima.append(golden(args,name,s,p))
            refinements.append(dynamics(args,name,s,replace(p,equilibrate_charges=True,coulomb_mode='force_shift')))
        if name in ('Si-dimer','Si-tetrahedron','Hf-dimer'):
            trajectories.append(source_dynamics(args,name,s,p))
        if name=='Hf-overcoordination':refinements.append(dynamics(args,name,s,p))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial MANYBODY',
        potential_sha256=hashlib.sha256(args.potential.read_bytes()).hexdigest(),comparisons=comparisons,
        charge_minima=minima,energy_refinement=refinements,source_dynamics=trajectories,
        conventions='Published COMB triplets are unchanged. Native differentiates the complete energy with '
        'analytic Slater kernels; source tabulation and point-force-shift inconsistencies remain in raw '
        'force/work comparisons. An independent table-energy difference relates source and native energies. '
        'Four-point numerical derivatives of unchanged source energies after that known kernel adjustment '
        'test all Cartesian forces and affine work components. Symmetric oxide charge minima use source '
        'energy-only golden searches; source qeq/comb values are reported separately. Type mappings follow '
        'the source file self-record order to avoid its implicit Slater table order assumption. Source '
        'metal pressure is divided by 1.6021765e6 to give eV/A^3, and neutral trajectories convert metal '
        'inertial masses explicitly. Native NVE/NVT/NPT continuations '
        'embed all triplets and charge choices. The source Cu/O one-time adaptive cutoff is not invoked '
        'by the published parameter set; native reduced_elements selects an explicit fixed variant.'),indent=2)+'\n')


if __name__=='__main__':
    main()

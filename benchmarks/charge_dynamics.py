"""Charge Hamiltonians: source oscillators, fixed-phase energies and restart."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import product
import hashlib
import json
from math import cos,sin,sqrt,fsum,pi
import os
from pathlib import Path
import platform
import shutil

import numpy as np

from matterweave import (ChargeDynamics,ChargeEquilibration,COMB,ReaxFF,ReactivePolarization,InducedDipoles,DipoleCut,
    State,Cell,NoseHoover,IsotropicNPT,AnisotropicNPT,TriclinicNPT,AxisNPT,Langevin,evaluate)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint,restart
from benchmarks.native_physics import reference
from benchmarks.charge_equilibration import model as qeq,lammps_commands,self_energy
from benchmarks.comb import cases,table_difference
from benchmarks.reactive_polarization import polar_energy


def continuation(path,frames):
    mid=(len(frames)-1)//2;save_checkpoint(path,frames[mid])
    actual=list(restart(path,steps=len(frames)-1-mid,pressure=True))
    if len(actual)!=len(frames)-mid:raise AssertionError('charge phase continuation count')
    for a,b in zip(actual,frames[mid:]):
        for name in ('positions','velocities','forces','charges','charge_velocities','quaternions','angular_momenta','angular_velocities','torques'):
            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        if (a.potential_energy!=b.potential_energy or a.extended_energy!=b.extended_energy or a.charge_kinetic_energy!=b.charge_kinetic_energy or
                a.pressure_tensor!=b.pressure_tensor or a.settings.cell!=b.settings.cell):
            raise AssertionError('charge phase continuation energy or cell')


def oscillators(args):
    records=[]
    for masses,total in product(((.3,.7),(.02,.03)),(0.,.2)):
        name='oscillator-'+str(masses[0])+'-'+str(total);root=args.out/name;root.mkdir(parents=True,exist_ok=True)
        parent=ChargeEquilibration(((1,-.4,3.),(2,.2,4.)),cutoff=3.,total_charge=total,tolerance=1e-13)
        p=ChargeDynamics(parent,mass_by_type=((1,masses[0]),(2,masses[1])))
        # An independent source pair separation R=3+q has reduced mass
        # M1+M2 and exactly the constrained atomic-charge potential.
        initial_q=(4.15-1.)-3.;velocity=.02;mass=sum(masses)
        curvature=6.;linear=-.6-3.5*total;constant=.2*total+2*total*total
        center=-linear/curvature;frequency=sqrt(curvature/mass)
        s=State((0,1),(1e30,1e30),((2.,2.,2.),(4.,2.,2.)),((0.,)*3,)*2,Cell((20.,)*3),
            types=(1,2),charges=(initial_q,total-initial_q),charge_velocities=(velocity,-velocity))
        errors=[];drifts=[];frames=None
        for dt in (.002,.001,.0005):
            frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                charge_velocities=s.charge_velocities,potentials=[p],dt=dt,steps=round(.2/dt),pressure=True))
            error=max(abs(f.charges[0]-(center+(initial_q-center)*cos(frequency*f.step*dt)+
                velocity/frequency*sin(frequency*f.step*dt))) for f in frames)
            errors.append(float(error));drifts.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
        ratios=[a/b for a,b in zip(errors,errors[1:])]
        energy_ratios=[a/b for a,b in zip(drifts,drifts[1:])]
        if not all(3.8<r<4.2 for r in ratios+energy_ratios):raise AssertionError(('charge oscillator refinement',name,errors,drifts))
        source=State((0,1),(2*mass,)*2,((1.,2.,2.),(4.15,2.,2.)),((-.01,0.,0.),(.01,0.,0.)),Cell((20.,)*3))
        expression='3*(r-3)^2'+format(linear,'+.17g')+'*(r-3)'+format(constant,'+.17g')
        rows,atoms=reference(root,args.lmp,source,{},['pair_style lepton 5','pair_coeff * * "'+expression+'"'],.0005,400)
        maximum=np.zeros(4)
        for f,t,a in zip(frames,rows,atoms):
            charge=a[1,1]-a[0,1]-3.;rate=a[1,4]-a[0,4]
            maximum=np.maximum(maximum,[abs(f.charges[0]-charge),abs(f.charge_velocities[0]-rate),
                abs(f.potential_energy-t[1]),abs(f.charge_kinetic_energy-t[2])])
        if max(maximum)>2e-11:raise AssertionError(('source charge oscillator',name,maximum))
        continuation(args.out/(name+'.npz'),frames)
        # Source damped qeq/dynamic iterates to a minimum inside one MD
        # force call; it is not the physical finite-mass trajectory above.
        ground=root/'source-qeq-dynamic';ground.mkdir(exist_ok=True)
        (ground/'charge.params').write_text('1 -.4 3 1 1 0\n2 .2 4 1 1 0\n')
        ground_commands=['pair_style zero 3','pair_coeff * *',
            'fix response all qeq/dynamic 1 3 1e-11 20000 charge.params qdamp .1 qstep .02']
        _,ground_atoms=reference(ground,args.lmp,s,{},ground_commands,.0001,0,charges=True)
        ground_charge=float(ground_atoms[0][0,-1])
        if abs(ground_charge-center)>3e-11:raise AssertionError('source damped charge minimum')
        row=dict(case=name,frames=len(frames),charge_masses=masses,total_charge=total,frequency=frequency,
            equilibrium_charge=center,source_damped_minimum=ground_charge,analytic_charge_errors=errors,
            extended_energy_drifts=drifts,charge_refinement_ratios=ratios,energy_refinement_ratios=energy_ratios,
            exact_restart=True,**dict(zip(('max_source_charge','max_source_charge_velocity','max_source_energy','max_source_charge_kinetic'),map(float,maximum))))
        print(json.dumps(row),flush=True);records.append(row)
    return records


def source_energy(args,state,model,root):
    root.mkdir(parents=True,exist_ok=True)
    parent=model.model;polar=None
    if type(parent) is ReactivePolarization:polar=parent.polarization;parent=parent.reactive
    correction=atomic=0.;units='lj'
    if type(parent) is ChargeEquilibration:
        commands=[line for line in lammps_commands(root,state,parent) if not line.startswith('fix charges ')]
        atomic=self_energy(state.types,state.charges)
    elif type(parent) is COMB:
        path=os.path.relpath(args.out/'ffield.comb',root)
        commands=['pair_style comb','pair_coeff * * '+path+' '+' '.join(e for _,e in parent.type_elements)]
        correction=table_difference(state,parent);units='metal'
    else:
        path=os.path.relpath(args.out/'ffield.reax.cho',root)
        commands=['pair_style reaxff NULL checkqeq no tabulate 0','pair_coeff * * '+path+' '+' '.join(e for _,e in parent.type_elements)]
        units='real'
    rows,atoms=reference(root,args.lmp,state,{},commands,.0001,0,charges=True,units=units)
    induction=polar_energy(state,polar)[0] if polar is not None else 0.
    return float(rows[0,1])+atomic-correction+induction,correction


def material_controls(args,name,state,p):
    root=args.out/name;root.mkdir(parents=True,exist_ok=True)
    charges=p.model.equilibrate(state);charges=list(charges);charges[0]+=.02;charges[-1]-=.02
    velocity=[.01]*len(charges);velocity[-1]=-sum(velocity[:-1])
    frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=(1.,)*len(charges),types=state.types,
        charges=charges,charge_velocities=velocity,potentials=[p],dt=.0001,steps=8,pressure=True))
    energy_error=gradient_error=0.;probes=[];h=5e-6
    for index in (0,4,8):
        f=frames[index]
        s=replace(state,positions=f.positions,velocities=f.velocities,charges=f.charges,charge_velocities=f.charge_velocities)
        reference_energy,correction=source_energy(args,s,p,root/('frame-'+str(index)))
        energy_error=max(energy_error,abs(f.potential_energy-reference_energy))
        jobs=[]
        for i in range(len(charges)):
            for sign in (-2,-1,1,2):
                q=list(s.charges);q[i]+=sign*h;jobs.append(((i,sign),replace(s,charges=q)))
        def probe(job):
            key,snapshot=job
            return key,source_energy(args,snapshot,p,root/'probes'/(str(index)+'-'+str(key[0])+'-'+str(key[1])))[0]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:values=dict(pool.map(probe,jobs))
        gradient=p.model.charge_gradient(s)
        for i in range(len(charges)):
            e=[values[i,k] for k in (-2,-1,1,2)]
            actual=(e[0]-8*e[1]+8*e[2]-e[3])/(12*h)
            gradient_error=max(gradient_error,abs(gradient[i]-actual))
        probes.append(dict(frame=index,source_energy=reference_energy,source_table_correction=correction,
            charges=s.charges,source_energy_probes=[dict(site=k[0],offset=k[1],energy=v) for k,v in values.items()]))
    if energy_error>2e-8 or gradient_error>2e-6:raise AssertionError(('dynamic-charge source energy',name,energy_error,gradient_error))
    (root/'charge-probes.json').write_text(json.dumps(probes,indent=2)+'\n')
    drifts=[]
    for dt in (.0004,.0002,.0001):
        series=list(periodic_md(state.positions,state.velocities,state.cell,masses=(1.,)*len(charges),types=state.types,
            charges=charges,charge_velocities=velocity,potentials=[p],dt=dt,steps=round(.008/dt),pressure=True))
        drifts.append(max(abs(f.extended_energy-series[0].extended_energy) for f in series))
    ratios=[a/b for a,b in zip(drifts,drifts[1:])]
    if not all(3.3<r<4.7 for r in ratios):raise AssertionError(('dynamic-charge material energy refinement',name,drifts,ratios))
    continuation(args.out/(name+'.npz'),frames)
    row=dict(case=name,frames=len(frames),source_phase_frames=3,source_charge_energy_difference=energy_error,
        source_charge_gradient_difference=gradient_error,dt=[.0004,.0002,.0001],duration=.008,
        extended_energy_drifts=drifts,refinement_ratios=ratios,exact_restart=True)
    print(json.dumps(row),flush=True);return row


def ensembles(args,definitions):
    records=[]
    for name,s,p in definitions:
        charges=p.model.equilibrate(s);charges=list(charges);charges[0]+=.01;charges[-1]-=.01
        rates=[.01]*len(charges);rates[-1]=-sum(rates[:-1])
        for kind in ('point','sphere','body'):
            geometry=(dict(radii=(.3,)*len(charges),angular_velocities=((.1,.2,.3),)*len(charges)) if kind=='sphere' else
                dict(semiaxes=((.3,.4,.5),)*len(charges),angular_momenta=((.01,.02,.03),)*len(charges)) if kind=='body' else {})
            baths=(('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=IsotropicNPT(.1,.001,.3,1.))),
                ('aniso',dict(npt=AnisotropicNPT(.1,.001,.3,1.))),('tri',dict(npt=TriclinicNPT(.1,.001,.3,1.))),
                ('axes',dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy'))),
                ('langevin',dict(thermostat=Langevin(.1,.3,83,**(dict(omega=True) if kind=='sphere' else dict(angmom=3.3) if kind=='body' else {})))))
            for bath,options in baths:
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=(1.,)*len(charges),types=s.types,
                    charges=charges,charge_velocities=rates,potentials=[p],dt=.0001,steps=8,pressure=True,**geometry,**options))
                continuation(args.out/(name+'-'+kind+'-'+bath+'.npz'),frames)
                records.append(dict(model=name,kind=kind,bath=bath,frames=len(frames),exact_restart=True))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True);parser.add_argument('--potentials',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=True)
    for name in ('ffield.comb','ffield.reax.cho'):shutil.copyfile(args.potentials/name,args.out/name)
    definitions=[]
    s=State((0,1,2),(1.,)*3,((2.,2.,2.),(3.5,2.2,2.1),(4.3,3.3,2.2)),((.01,-.02,.03),)*3,
        Cell((12.,13.,14.)),types=(1,2,1))
    for method in ('point','shielded'):definitions.append(('qeq-'+method,s,ChargeDynamics(qeq(method),mass=.05)))
    from matterweave.comb_parameters import read_records
    for name,s,mapping in cases(read_records(args.potentials/'ffield.comb')):
        if name not in ('Si-oxide','Ti-oxide'):continue
        base=COMB.from_file(args.potentials/'ffield.comb',type_elements=mapping,coulomb_mode='force_shift')
        definitions.append(('comb-'+name,s,ChargeDynamics(base,mass=.05)))
    x,y=.97*sin(104.5*pi/360),.97*cos(104.5*pi/360)
    positions=tuple(tuple(v+6 for v in row) for row in ((-x,y,0.),(0.,0.,0.),(x,y,0.)))
    s=State((0,1,2),(1.,)*3,positions,((.01,-.02,.03),)*3,Cell((26.,)*3),types=(1,2,1))
    base=ReaxFF.from_file(args.potentials/'ffield.reax.cho',type_elements=((1,'H'),(2,'O')))
    definitions.append(('reaxff-water',s,ChargeDynamics(base,mass=.05)))
    polar=InducedDipoles(((1,.0002),(2,.0002)),DipoleCut(6.,((1,0.,0.,0.),(2,0.,0.,0.)),
        dielectric=1/332.06371,include_charge_charge=False))
    definitions.append(('reactive-polar-water',s,ChargeDynamics(ReactivePolarization(base,polar),mass=.05)))
    result=dict(python=platform.python_version(),numpy=np.__version__,oscillators=oscillators(args),
        materials=[material_controls(args,*row) for row in definitions],ensemble_continuations=ensembles(args,definitions),
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial QEQ/LEPTON/MANYBODY/REAXFF/INTERLAYER',
        potential_sha256={name:hashlib.sha256((args.out/name).read_bytes()).hexdigest() for name in ('ffield.comb','ffield.reax.cho')},
        conventions='Physical finite-mass charge Hamiltonian with mass-weighted total-charge and charge-rate '
        'constraints. Source Lepton NVE encodes the same independent one-coordinate charge oscillator '
        'with an equivalent reduced mass. Native nuclei are held by large inertia in that control. '
        'Source qeq/dynamic instead damps an inner iteration to its minimum and is compared only at '
        'convergence, not as the same trajectory. Material source comparisons use instantaneous supplied '
        'charges, complete atomic self energies and independently accounted COMB lookup/shift conventions. '
        'Reactive polarization adds an independent dense Cartesian dipole energy. Nuclear temperatures '
        'and pressure exclude fictitious charge kinetic energy; complete NVE/ensemble energy includes '
        'it. Version 26 checkpoints retain all charge velocities and the underlying particle/ensemble '
        'format for exact phase continuation.')
    (args.out/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

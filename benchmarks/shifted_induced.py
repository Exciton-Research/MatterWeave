"""Smooth source polarization quadratics and relaxed cutoff crossings."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (AxisNPT,Cell,DipoleShiftedForce,InducedDipoles,NoseHoover,
    PeriodicImages,PolarizableQEq,SpecialBonds,State,TriclinicNPT)
from matterweave.array_md import periodic_md
from benchmarks.induced_dipoles import source_minimum
from benchmarks.native_physics import reference
from benchmarks.neural_network import continuation
from tests.test_shifted_induced import kernel,model,system


def dynamics(args,joint,r,bath,crossing=False):
    alpha,q,chi,eta,rc = .1,.3,.3,2.,3.
    base = DipoleShiftedForce(rc,((1,0.,0.,0.),(2,0.,0.,0.)))
    polar = InducedDipoles(((1,alpha),(2,alpha)),base)
    p = PolarizableQEq(((1,-chi,eta),(2,chi,eta)),polar) if joint else polar
    velocities = ((-.3,0.,0.),(.3,0.,0.)) if crossing else ((.01,.02,.03),(-.02,.01,.01))
    s = State((0,1),(1.,1.),((3.,3.,3.),(3.+r,3.,3.)),velocities,Cell((10.,)*3),types=(1,2),
        charges=(0.,0.) if joint else (q,-q))
    definitions = 'c=(1-r/3)^2/r;m=(1-r/3)^2*(1+2*r/3)/r^2;d=2*(1-r/3)^2*(1+2*r/3+3*(r/3)^2)/r^3'
    expression = ('-0.09/(2-c-0.1*m^2/(1-0.1*d))+0.045' if joint else '-0.09*(c+0.1*m^2/(1-0.1*d))')
    expression += ';'+definitions
    offset = -chi*chi/eta if joint else 0.
    commands = ['pair_style lepton 3.',f'pair_coeff * * "{expression}"']
    kwargs,fixes = {},[]
    if bath == 'nvt':
        kwargs['nvt'] = NoseHoover(.1,.3,tchain=3)
        fixes = ['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath == 'npt':
        kwargs['npt'] = AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy',mtk=False,tchain=3,pchain=3)
        fixes = ['unfix integrate','fix bath all npt temp .1 .1 .3 x .001 .001 1 y .001 .001 1 '
                 'couple xy mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    dt,steps = (.001,40) if crossing else (.0001,10)
    with TemporaryDirectory() as tmp:
        rows,atoms,cells = reference(Path(tmp),args.lmp,s,{},commands,dt,steps,fixes=fixes,record_cells=True,independent_thermo=True)
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
        potentials=[p],dt=dt,steps=steps,pressure=True,**kwargs))
    errors = np.zeros(7)
    for f,row,a in zip(frames,rows,atoms):
        vector = a[1,1:4]-a[0,1:4]
        distance = np.linalg.norm(vector)
        t = distance/rc
        g = (1-t)**2 if distance < rc else 0.
        c,m,d = g/distance,g*(1+2*t)/distance**2,2*g*(1+2*t+3*t*t)/distance**3
        charge = chi/(eta-c-alpha*m*m/(1-alpha*d)) if joint else q
        moment = alpha*charge*m/(1-alpha*d)*vector/distance
        moments = p.space_dipoles(f) if joint else polar.space_dipoles(f)
        errors = np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-offset-row[1]),abs(f.kinetic_energy-row[2]),
            np.max(abs(np.asarray(f.pressure_tensor)-row[5:11])),
            np.max(abs(f.charges-(charge,-charge))),np.max(abs(np.asarray(moments)-moment))])
    if max(errors) > 3e-12:
        raise AssertionError(('smooth relaxed dynamics',joint,r,bath,crossing,errors))
    if crossing and np.linalg.norm(frames[-1].positions[1]-frames[-1].positions[0]) <= rc:
        raise AssertionError('cutoff crossing did not occur')
    name = ('joint' if joint else 'fixed')+'-r'+str(r)+'-'+bath+('-crossing' if crossing else '')
    continuation(args.out/(name+'.npz'),frames)
    record = dict(case=name,frames=len(frames),native_atomic_energy_offset=offset,exact_restart=True,cutoff_crossing=crossing,
        **dict(zip(('max_position','max_force','max_energy','max_kinetic','max_pressure','max_charge_formula','max_dipole_formula'),map(float,errors))))
    print(json.dumps(record),flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    special = SpecialBonds(((0,1),(1,2)),lj=(1.,)*3,coul=(.2,.4,.6))
    statics = []
    for weighted in (False,True):
        for joint in (False,True):
            p = model(joint)
            polar = p.polarization if joint else p
            if weighted:
                polar = replace(polar,electrostatics=replace(kernel(),special_bonds=special))
                p = replace(p,polarization=polar) if joint else polar
            statics.append(source_minimum(args,('weighted' if weighted else 'typed')+('-joint' if joint else '-fixed'),
                system(),polar,charge_model=p if joint else None))
    s = State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.8,2.,2.2)),
        types=(2,),charges=(.1,),semiaxes=((.5,)*3,))
    polar = InducedDipoles(((2,.03,.04,.05),),PeriodicImages(kernel()),field=(.03,-.02,.01))
    for joint in (False,True):
        p = PolarizableQEq(((2,.3,4.),),polar,total_charge=.1) if joint else None
        statics.append(source_minimum(args,'single-type-primitive'+('-joint' if joint else '-fixed'),s,polar,charge_model=p))
    dynamic = [dynamics(args,joint,r,bath) for joint in (False,True) for r in (.8,1.6,2.9) for bath in ('nve','nvt','npt')]
    dynamic += [dynamics(args,joint,2.99,'nve',crossing=True) for joint in (False,True)]
    refinements = []
    s = system()
    for joint in (False,True):
        p = model(joint)
        for mode,extra in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=TriclinicNPT(.1,.001,.3,1.)))):
            drift = []
            for dt in (.004,.002,.001):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[p],dt=dt,steps=round(.08/dt),pressure=True,**extra))
                energies = [f.extended_energy if extra else f.potential_energy+f.kinetic_energy for f in frames]
                drift.append(max(abs(e-energies[0]) for e in energies))
            if min(drift[i]/drift[i+1] for i in range(2)) < 3.7:
                raise AssertionError(('smooth relaxed energy refinement',joint,mode,drift))
            name = ('joint-' if joint else 'fixed-')+mode
            continuation(args.out/('manybody-'+name+'.npz'),frames)
            refinements.append(dict(case=name,timesteps=[.004,.002,.001],duration=.08,energy_drift=drift,exact_restart=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        source_minima=statics,source_relaxed_dimers=dynamic,energy_refinement=refinements,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, DIPOLE, LEPTON, serial',
        conventions='Independent complete source shifted-force dipole quadratics with explicit self energies; '
          'typed cutoffs/scales, molecular weights and single-original-type primitive images are present. '
          'Source Lepton dynamics use the exact relaxed isotropic dimer function. The joint atomic '
          'asymptotic constant -chi^2/eta is recorded and removed only for the source pair-energy comparison. '
          'Both fixed and joint dipoles cross the cutoff continuously in dedicated NVE controls. '
          'Raw field-pressure transpose differences follow the common induction reference conventions.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

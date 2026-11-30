"""Independent source joint quadratics and analytically eliminated dynamics."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import (AxisNPT,Cell,DipoleCut,InducedDipoles,NoseHoover,PeriodicImages,
    PolarizableQEq,SpecialBonds,State,TriclinicNPT)
from matterweave.array_md import periodic_md
from benchmarks.induced_dipoles import source_minimum
from benchmarks.native_physics import reference
from benchmarks.neural_network import continuation
from tests.test_polarizable_qeq import dimer,model,system


def dynamics(args,alpha,eta,r,bath):
    chi = .3
    p = dimer(alpha,eta,chi)
    s = State((0,1),(1.,1.),((3.,3.,3.),(3.+r,3.,3.)),((.01,.02,.03),(-.02,.01,.01)),
        Cell((10.,)*3),types=(1,2))
    expression = f'-{chi*chi:.17g}/({eta:.17g}-1/r-{alpha:.17g}/(r^4-{2*alpha:.17g}*r))'
    commands = ['pair_style lepton 3.',f'pair_coeff * * "{expression}"']
    kwargs,fixes = {},[]
    if bath == 'nvt':
        kwargs['nvt'] = NoseHoover(.1,.3,tchain=3)
        fixes = ['unfix integrate','fix bath all nvt temp .1 .1 .3 tchain 3','fix_modify bath temp full']
    elif bath == 'npt':
        kwargs['npt'] = AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy',mtk=False,tchain=3,pchain=3)
        fixes = ['unfix integrate','fix bath all npt temp .1 .1 .3 x .001 .001 1 y .001 .001 1 '
                 'couple xy mtk no tchain 3 pchain 3 fixedpoint 0 0 0','fix_modify bath temp full press tensor']
    with TemporaryDirectory() as tmp:
        rows,atoms,cells = reference(Path(tmp),args.lmp,s,{},commands,.0001,10,fixes=fixes,record_cells=True,independent_thermo=True)
    frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
        potentials=[p],dt=.0001,steps=10,pressure=True,**kwargs))
    errors = np.zeros(7)
    for f,row,a in zip(frames,rows,atoms):
        vector = a[1,1:4]-a[0,1:4]
        distance = np.linalg.norm(vector)
        coefficient = eta-1/distance-alpha/(distance**4-2*alpha*distance)
        charge = chi/coefficient
        moment = alpha*charge/(distance*distance)/(1-2*alpha/distance**3)*vector/distance
        errors = np.maximum(errors,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.forces-a[:,7:10])),
            abs(f.potential_energy-row[1]),abs(f.kinetic_energy-row[2]),np.max(abs(np.asarray(f.pressure_tensor)-row[5:11])),
            np.max(abs(f.charges-(charge,-charge))),np.max(abs(np.asarray(p.space_dipoles(f))-moment))])
    if max(errors) > 3e-12:
        raise AssertionError(('joint relaxed dimer',alpha,eta,r,bath,errors))
    name = f'dimer-a{alpha}-eta{eta}-r{r}-{bath}'
    continuation(args.out/(name+'.npz'),frames)
    record = dict(case=name,frames=len(frames),exact_restart=True,alpha=alpha,eta=eta,separation=r,
        **dict(zip(('max_position','max_force','max_energy','max_kinetic','max_pressure','max_charge_formula','max_dipole_formula'),map(float,errors))))
    print(json.dumps(record),flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    statics = []
    special = SpecialBonds(((0,1),(1,2)),lj=(1.,1.,1.),coul=(.2,.4,.6))
    weighted = replace(model(),polarization=replace(model().polarization,
        electrostatics=replace(model().polarization.electrostatics,special_bonds=special)))
    for name,p in (('all-anisotropic',model()),('selected-charged-group',model(particles=(0,2),total_charge=.12)),
                  ('weighted-environments',weighted),
                  ('no-bare-qq',replace(model(),polarization=replace(model().polarization,
                    electrostatics=replace(model().polarization.electrostatics,include_charge_charge=False))))):
        statics.append(source_minimum(args,name,system(),p.polarization,charge_model=p))
    primitive = State((0,1),(1.,1.),((.2,.3,.4),(1.1,.9,.7)),((0.,)*3,)*2,
        Cell((2.4,2.6,2.8)),types=(1,2),semiaxes=((.5,)*3,)*2)
    polar = InducedDipoles(((1,.005),(2,.004)),PeriodicImages(DipoleCut(3.,((1,0.,0.,0.),(2,0.,0.,0.)))))
    p = PolarizableQEq(((1,-.2,10.),(2,.2,10.)),polar)
    statics.append(source_minimum(args,'primitive-images',primitive,polar,charge_model=p))
    dynamic = [dynamics(args,a,eta,r,bath) for a,eta in ((.05,2.),(.2,2.),(.2,3.))
               for r in (1.,1.6,2.5) for bath in ('nve','nvt','npt')]
    s,p = system(),model()
    refinements = []
    for mode,extra in (('nve',{}),('nvt',dict(nvt=NoseHoover(.1,.3))),('npt',dict(npt=TriclinicNPT(.1,.001,.3,1.)))):
        drift = []
        for dt in (.004,.002,.001):
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                potentials=[p],dt=dt,steps=round(.08/dt),pressure=True,**extra))
            energies = [f.extended_energy if extra else f.potential_energy+f.kinetic_energy for f in frames]
            drift.append(max(abs(e-energies[0]) for e in energies))
        if min(drift[i]/drift[i+1] for i in range(2)) < 3.7:
            raise AssertionError(('joint relaxed energy refinement',mode,drift))
        continuation(args.out/('manybody-'+mode+'.npz'),frames)
        refinements.append(dict(mode=mode,timesteps=[.004,.002,.001],duration=.08,energy_drift=drift,exact_restart=True))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        source_joint_minima=statics,source_relaxed_dimers=dynamic,manybody_refinement=refinements,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, DIPOLE, LEPTON, serial',
        conventions='Independent full constrained charge-plus-induced-dipole quadratics reconstructed '
          'from unchanged source dipole energies plus explicit atomic charge and polarization self energies. '
          'Selected charge totals are preserved in every basis probe. Native code instead eliminates the '
          'dipole response and solves its exact constrained charge Hessian. Source Lepton dimer dynamics '
          'use the exact jointly eliminated energy; charge and moment formulas are checked separately. '
          'These are functional controls, not AMOEBA or reactive force-field parameter comparisons. '
          'External-field pressure transpose corrections and raw differences follow the induction runner.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

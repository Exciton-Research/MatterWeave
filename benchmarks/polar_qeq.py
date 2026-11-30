"""Variational charge/dipole response against source neutral-energy parabolas."""

import argparse
from dataclasses import replace
import json
from math import fsum
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import DipolePPPM,LongRangeQEq,SpecialBonds,evaluate,pressure_tensor
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.dipoles import reference
from benchmarks.longrange_images import correction
from tests.test_polar_qeq import system,direct


def source(args,state,kernel):
    with TemporaryDirectory() as tmp:
        rows,atoms,_ = reference(Path(tmp),args.lmp,state,kernel,.0001,0,ewald=True)
    return rows[0],atoms[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for slab in (False,True):
        for molecular in (False,True):
            s = system(slab)
            kernel = replace(direct(slab),alpha=.6,kmax=16)
            if molecular:
                kernel = replace(kernel,special_bonds=SpecialBonds(((0,1),),(1.,)*3,(.3,1.,1.)))
            energies = [source(args,replace(s,charges=(q,-q)),kernel)[0][1] for q in (0.,1.,-1.)]
            corrected = [e+correction(replace(s,charges=(q,-q)),kernel)[0] for q,e in zip((0.,1.,-1.),energies)]
            slope = (energies[1]-energies[2])/2
            curvature = energies[1]+energies[2]-2*energies[0]
            # Exact minimum in the neutral reaction coordinate, with chi1=-1,
            # chi2=1, eta1=10, eta2=12. No source charge fix is substituted.
            expected = -(slope-2)/(curvature+22.)
            expected_corrected = -((corrected[1]-corrected[2])/2-2)/(corrected[1]+corrected[2]-2*corrected[0]+22.)
            for mesh in (False,True):
                electrostatics = (DipolePPPM(kernel.cutoff,kernel.dipoles,alpha=kernel.alpha,mesh=(32,32,64),order=8,
                    special_bonds=kernel.special_bonds,neutralizing_background=True,slab_factor=kernel.slab_factor)
                    if mesh else kernel)
                p = LongRangeQEq(((1,-1.,10.),(2,1.,12.)),electrostatics,tolerance=1e-12)
                actual = evaluate(s,[p],virial=True)
                charged = replace(s,charges=actual.charges)
                row,a = source(args,charged,kernel)
                atomic = fsum(chi*q+.5*eta*q*q for chi,eta,q in zip((-1.,1.),(10.,12.),actual.charges))
                errors = [abs(actual.charges[0]-expected),abs(actual.energy-atomic-row[1]),
                    np.max(abs(np.array(actual.forces)-a[:,7:10])),np.max(abs(np.array(actual.torques)-a[:,16:19])),
                    np.max(abs(np.array(pressure_tensor(charged,actual))-row[5:11]))]
                if errors[0] > 3e-9 or max(errors[1:4]) > 3e-7:
                    raise AssertionError((slab,molecular,mesh,errors))
                corrected_charge_error = abs(actual.charges[0]-expected_corrected)
                de,df,dt,_ = correction(charged,kernel)
                corrected_errors = [abs(actual.energy-atomic-row[1]-de),
                    np.max(abs(np.array(actual.forces)-a[:,7:10]-df)),
                    np.max(abs(np.array(actual.torques)-a[:,16:19]-dt))]
                if corrected_charge_error > 1e-10 or max(corrected_errors) > 2e-9:
                    raise AssertionError(('analytic source kernel correction',slab,molecular,mesh,corrected_charge_error,corrected_errors))
                name = f'{"mesh" if mesh else "direct"}-slab-{slab}-molecular-{molecular}'
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[p],dt=.0001,steps=6,pressure=True))
                path = args.out/(name+'.npz')
                save_checkpoint(path,frames[2])
                continued = list(restart(path,steps=4,pressure=True))
                if len(continued) != 5:
                    raise AssertionError('continuation count')
                for a,b in zip(continued,frames[2:]):
                    for key in ('positions','velocities','forces','quaternions','angular_momenta','torques','charges'):
                        np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    if a.pressure_tensor != b.pressure_tensor:
                        raise AssertionError('restart pressure')
                record = dict(case=name,exact_restart=True,native_charges=actual.charges,source_minimum_charge=expected,
                    source_erfc_corrected_charge=expected_corrected,corrected_charge_error=corrected_charge_error,
                    corrected_energy_force_torque=corrected_errors,
                    **dict(zip(('max_charge','raw_energy','raw_force','raw_torque','raw_pressure'),map(float,errors))))
                results.append(record)
                print(json.dumps(record),flush=True)
    # Independent bare-mixed exclusion shift, with eta1+eta2=22.
    s = system()
    kernel = replace(direct(),include_charge_charge=False)
    p = LongRangeQEq(((1,0.,10.),(2,0.,12.)),kernel,tolerance=1e-12)
    q0 = p.solve(s).charges[0]
    special = SpecialBonds(((0,1),),(1.,)*3,(.3,1.,1.))
    q1 = replace(p,electrostatics=replace(kernel,special_bonds=special)).solve(s).charges[0]
    r = s.displacement(0,1)
    mu = kernel.space_dipoles(s)
    expected = -.7*-sum((a+b)*d for a,b,d in zip(*mu,r))/sum(d*d for d in r)**1.5/22.
    analytic_error = abs(q1-q0-expected)
    if analytic_error > 1e-16:
        raise AssertionError(('analytic charge shift',analytic_error))
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=results,analytic_exclusion_charge_shift_error=analytic_error,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026',
        conventions='Source fixed-charge dipolar Ewald energy is sampled along the neutral dimer charge '
          'coordinate; its exact quadratic minimum includes the same atomic chi/eta energy. '
          'This independently reconstructs the variational solution and does not substitute a short-range '
          'source QEq fix. Source erfc approximation and slab cell-work differences remain in raw fields. '
          'Native derivatives, slab response, FFT convergence and rotating NVE/NVT/NPT persistence have separate tests.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

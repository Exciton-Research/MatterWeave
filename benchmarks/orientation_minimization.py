"""Quaternion relaxation against analytic dipole minima and source fields."""

import argparse
from dataclasses import replace
import json
from math import hypot
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,DipoleCut,DipoleField,MinimizationSettings,State,minimize
from benchmarks.dipoles import reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    initial = State((0,),(1.,),((1.,2.,3.),),((.1,.2,.3),),Cell((8.,)*3),
        semiaxes=((.4,.6,.8),),quaternions=((.9,.2,.3,.1),),angular_momenta=((.1,.2,.3),))
    moments = ((1,.2,.3,.4),)
    pair = DipoleCut(3.5,moments)
    records = []
    for scale in (.3,1.,2.):
        for field in ((0.,0.,1.),(.2,-.3,.5),(-.3,.5,.2)):
            external = DipoleField(field,moments)
            result = minimize(initial,[external],MinimizationSettings(ftol=1e-8,rotation_scale=scale))
            expected = -hypot(*moments[0][1:])*hypot(*field)
            if not result.converged or abs(result.evaluation.energy-expected) > 3e-14:
                raise AssertionError('analytic orientation minimum')
            if replace(result.state,quaternions=initial.quaternions) != initial:
                raise AssertionError('minimization changed a preserved state field')
            with TemporaryDirectory() as tmp:
                thermo,atoms,cells = reference(Path(tmp),args.lmp,result.state,pair,.001,0,field=external)
            errors = [abs(result.evaluation.energy-thermo[0,1]),
                np.max(abs(np.asarray(result.evaluation.forces)-atoms[0][:,7:10])),
                np.max(abs(np.asarray(result.evaluation.torques)-atoms[0][:,16:19]))]
            if max(errors) > 3e-14:
                raise AssertionError(('source field at relaxed state',errors))
            row = dict(rotation_scale=scale,field=field,iterations=result.iterations,evaluations=result.evaluations,
                generalized_force_norm=result.force_norm,energy=result.evaluation.energy,analytic_energy=expected,
                analytic_energy_error=abs(result.evaluation.energy-expected),
                source_energy_error=float(errors[0]),source_force_error=float(errors[1]),source_torque_error=float(errors[2]))
            print(json.dumps(row),flush=True)
            records.append(row)
    results = dict(python=platform.python_version(),numpy=np.__version__,comparisons=records,
        reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026, serial DIPOLE',
        conventions='Native minimization changes coordinates and unit-quaternion orientations with analytic '
            'forces and torques. The analytic uniform-field dipole minimum is the primary reference. '
            'Unchanged LAMMPS field energy/force/torque is checked at each relaxed state; no claim '
            'that ordinary source Cartesian minimization rotates ellipsoid quaternions is made. '
            'Linear velocities, angular momenta, cell, particle identity and MD step are preserved.')
    (args.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__ == '__main__':
    main()

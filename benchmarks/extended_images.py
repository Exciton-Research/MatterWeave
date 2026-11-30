"""Small-cell Gay-Berne and CHARMM LJ against source image sums."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import Cell,PeriodicImages,evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart,save_checkpoint
from benchmarks.ellipsoids import reference as ellipsoid_reference
from benchmarks.native_physics import reference as point_reference
from tests.test_extended_images import system,models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lmp',required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    results = []
    for single in (False,True):
        for tilted in (False,True):
            for index,term in enumerate(models()):
                s = system(single)
                if not tilted:
                    s = replace(s,cell=Cell(s.cell.lengths))
                if single and index == 0:
                    term = replace(term,coefficients=(term.coefficients[0],),well_depths=(term.well_depths[0],))
                with TemporaryDirectory() as tmp:
                    if index == 0:
                        rows,atoms = ellipsoid_reference(Path(tmp),args.lmp,s,term,.0001,6)
                    else:
                        commands = ['pair_style lj/charmm/coul/charmm .9 2.1']+[
                            f'pair_coeff {a} {b} {e} {sigma} {e14} {s14}' for a,b,e,sigma,e14,s14 in term.coefficients
                            if a in s.types and b in s.types]+['pair_modify mix arithmetic']
                        rows,atoms = point_reference(Path(tmp),args.lmp,s,{},commands,.0001,6)
                wrapped = PeriodicImages(term)
                kwargs = (dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta)
                          if index == 0 else {})
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    potentials=[wrapped],dt=.0001,steps=6,pressure=True,**kwargs))
                maximum = np.zeros(5)
                same = np.zeros(3)
                for f,row,a in zip(frames,rows,atoms):
                    maximum = np.maximum(maximum,[np.max(abs(f.positions-a[:,1:4])),np.max(abs(f.forces-a[:,7:10])),
                        abs(f.potential_energy-row[1]),np.max(abs(np.asarray(f.pressure_tensor)-row[5:11])),
                        np.max(abs(f.torques-a[:,17:20])) if index == 0 else 0.])
                    state = replace(s,positions=a[:,1:4],quaternions=a[:,10:14] if index == 0 else s.quaternions)
                    native = evaluate(state,[wrapped],virial=True)
                    same = np.maximum(same,[abs(native.energy-row[1]),np.max(abs(np.array(native.forces)-a[:,7:10])),
                        np.max(abs(np.array(native.torques)-a[:,17:20])) if index == 0 else 0.])
                if max(maximum) > 2e-8 or max(same) > 3e-13:
                    raise AssertionError((single,tilted,type(term).__name__,maximum,same))
                name = f'{type(term).__name__}-single-{single}-tilted-{tilted}'
                path = args.out/(name+'.npz')
                save_checkpoint(path,frames[3])
                actual = list(restart(path,steps=3,pressure=True))
                if len(actual) != 4:
                    raise AssertionError('continuation count')
                for a,b in zip(actual,frames[3:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    if a.pressure_tensor != b.pressure_tensor:
                        raise AssertionError('restart pressure')
                row = dict(case=name,frames=7,exact_restart=True,
                    **dict(zip(('max_position','max_force','max_energy','max_pressure','max_torque'),map(float,maximum))),
                    same_state_energy_force_torque=same.tolist())
                results.append(row)
                print(json.dumps(row),flush=True)
    (args.out/'results.json').write_text(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
        comparisons=results,reference_revision='06428256f980b63d014d81b9ad973a6141976a1b, 13 Nov 2026',
        conventions='Source gayberne and lj/charmm/coul/charmm, no charges. One/two-site cells with '
        'multiple images, zero/finite tilt. Gay-Berne raw trajectories retain the source/native '
        'rotor integration difference; same-state energy, force and torque are checked separately. '
        'Independent native tests check spherical LJ reduction and all center/orientation/cell derivatives.'),indent=2)+'\n')


if __name__ == '__main__':
    main()

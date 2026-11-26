"""Conservative force and extended-energy checks with reproducible inputs."""

import argparse
import csv
import json
from math import cos, sqrt
from pathlib import Path
import platform
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from matterweave import IsotropicNPT, LennardJones, LennardJonesMixture, NoseHoover, TabulatedPair
from matterweave.array_md import periodic_md
from .lammps_compare import compare_frames, lammps_run, write_data


def conservative(out, lmp):
    with (out/'conservative.csv').open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['case', 'frames', 'max_position', 'max_velocity', 'max_force',
                         'max_potential_per_particle', 'max_kinetic_per_particle', 'max_total_per_particle'])
        table = TabulatedPair([.8, 1.4, 2.], [1.44, .36, 0.], [2.4, 1.2, 0.], interpolation='hermite')
        maximum = 0.
        # U=(2-r)^2 gives r(t)=2-.7*cos(sqrt(3)*t) for masses 1 and 2.
        for frame in periodic_md([[0., 0., 0.], [1.3, 0., 0.]], np.zeros((2, 3)), (8.,)*3,
                                 masses=[1., 2.], model=table, dt=.001, steps=500):
            expected = 2-.7*cos(sqrt(3)*frame.step*.001)
            maximum = max(maximum, abs(frame.positions[1, 0]-frame.positions[0, 0]-expected))
        if maximum > 1e-7:
            raise AssertionError(f'hermite harmonic oracle error {maximum}')
        writer.writerow(['hermite_analytic_separation', 501, maximum, '', '', '', '', ''])
        if lmp is None:
            return
        x = np.indices((6,)*3).reshape(3, -1).T*1.3
        rng = np.random.default_rng(42)
        x += rng.uniform(-.02, .02, x.shape)
        v = rng.normal(0, .4, x.shape)
        box = (7.8,)*3
        for mixture in (False, True):
            labels = np.arange(len(x)) % 2 + 1 if mixture else np.ones(len(x), dtype=int)
            masses = labels.astype(float)
            model = (LennardJonesMixture([(1, 1, 1., 1., 2.5), (2, 2, .7, .9, 2.4)],
                     skin=.3, cutoff_mode='force_shift') if mixture else
                     LennardJones(skin=.3, cutoff_mode='force_shift'))
            commands = ['pair_style lj/smooth/linear 2.5', 'pair_coeff 1 1 1 1 2.5']
            if mixture:
                commands += ['pair_coeff 2 2 .7 .9 2.4', 'pair_modify mix geometric']
            with TemporaryDirectory() as tmp:
                directory = Path(tmp)
                write_data(directory/'system.data', x, v, box, None, types=labels,
                           type_masses=(1., 2.) if mixture else (1.,))
                _, thermo = lammps_run(directory, lmp, None, 100, 10, 0, pair_commands=commands)
                for workers in (1, 2):
                    frames = periodic_md(x, v, box, masses=masses, types=labels, model=model,
                                         steps=100, dt=.002, workers=workers)
                    count, errors = compare_frames(directory, frames, thermo, len(x), 100, 10)
                    writer.writerow([f'force_shift_{"mixture" if mixture else "lj"}_{workers}_workers', count, *errors])


def diagnostics(out, lmp):
    rng = np.random.default_rng(42)
    x, v = rng.random((8, 3)), rng.normal(size=(8, 3))
    cases = [('nvt', dict(nvt=NoseHoover(1., .2))),
             ('npt_single', dict(npt=IsotropicNPT(1., .1, .2, 1.))),
             ('npt_chain', dict(npt=IsotropicNPT(1., .1, .2, 1., tchain=3, pchain=3)))]
    with (out/'extended-energy.csv').open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['case', 'dt', 'steps', 'initial_extended_energy', 'max_absolute_change'])
        for name, options in cases:
            previous = None
            for dt in (.004, .002, .001):
                values = [f.extended_energy for f in periodic_md(x, v, (4.,)*3, dt=dt,
                          steps=round(1/dt), **options)]
                error = max(abs(e-values[0]) for e in values)
                if previous is not None and not 3.9 < previous/error < 4.1:
                    raise AssertionError('extended energy did not converge at second order')
                writer.writerow([name, dt, len(values)-1, values[0], error])
                previous = error
    if lmp is not None:
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_data(directory/'system.data', x, v, (4.,)*3, None)
            commands = ['units lj', 'atom_style atomic', 'read_data system.data',
                        'pair_style zero 1.', 'pair_coeff * *',
                        'compute full all temp', 'compute_modify full extra/dof 0',
                        'fix bath all nvt temp 1 1 .2 tchain 3', 'fix_modify bath temp full',
                        'timestep .002', 'thermo_style custom step pe ke f_bath',
                        'thermo_modify temp full norm no format float %.17g', 'thermo 1', 'run 100']
            (directory/'in.extended').write_text('\n'.join(commands)+'\n')
            result = subprocess.run([lmp, '-in', 'in.extended', '-log', 'none'], cwd=directory,
                                    capture_output=True, text=True, check=True)
            rows = np.array([list(map(float, line.split())) for line in result.stdout.splitlines()
                             if len(line.split()) == 4 and line.split()[0].isdigit()])
            np.testing.assert_array_equal(rows[:, 0], np.arange(101))
            values = [f.extended_energy for f in periodic_md(x, v, (4.,)*3, steps=100, nvt=NoseHoover(1., .2))]
            error = float(np.max(abs(np.array(values)-rows[:, 1:].sum(axis=1))))
            if error > 1e-10:
                raise AssertionError(f'LAMMPS extended NVT energy error {error}')
            (out/'extended-lammps.json').write_text(json.dumps(dict(frames=101, max_absolute_error=error), indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lmp', help='optional LAMMPS executable with EXTRA-PAIR')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    conservative(args.out, args.lmp)
    diagnostics(args.out, args.lmp)
    (args.out/'environment.json').write_text(json.dumps(dict(python=platform.python_version(),
        numpy=np.__version__, platform=platform.platform(), lammps=args.lmp,
        seed=42, notes='Reduced units; analytic assertions and matched LAMMPS inputs.'), indent=2)+'\n')
    print(f'Validated conservative forces and extended dynamics: {args.out}')


if __name__ == '__main__':
    main()

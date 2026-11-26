"""Measure a constrained run and save completed frames for exact comparison.

Run this script by absolute path with PYTHONPATH selecting an installed
baseline or the current source tree. The same self-contained JSON input is
used for both implementations. Initial force/setup time is reported apart
from completed-step timing; every frame includes pressure and constraint forces.
"""

import argparse
from contextlib import closing,nullcontext
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

import matterweave
from matterweave.array_md import periodic_md
from matterweave.native import split_potentials
from matterweave.runfile import read_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--steps',type=int,default=10)
    parser.add_argument('--repeats',type=int,default=3)
    parser.add_argument('--compare',type=Path)
    parser.add_argument('--scalar-reference',action='store_true',help='use the retained scalar constraint solver')
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1:
        parser.error('steps and repeats must be positive')
    args.out.mkdir(parents=True,exist_ok=True)
    package = Path(matterweave.__file__).resolve().parent
    code_hashes = {name:hashlib.sha256((package/name).read_bytes()).hexdigest()
                  for name in ('array_md.py','array_constraints.py','constraints.py','mesh.py') if (package/name).exists()}
    reference_patch = nullcontext()
    if args.scalar_reference:
        from matterweave.array_constraints import _ArrayRattle
        def scalar(*values):
            solver = _ArrayRattle(*values)
            solver.fast = False
            return solver
        reference_patch = patch('matterweave.array_constraints._ArrayRattle',side_effect=scalar)
    trials,setup = [],[]
    arrays = {name:[] for name in ('positions','velocities','forces','constraint_forces','pressure','energy')}
    for repeat in range(args.repeats):
        run = read_run(args.input)
        if run.constraints is None or run.protocol is not None:
            raise ValueError('this benchmark requires a single-stage constrained run')
        iterator = periodic_md(run.state.positions,run.state.velocities,run.state.cell,
            masses=run.state.masses,types=run.state.types,charges=run.state.charges,
            dt=run.dt,steps=args.steps,nvt=run.nvt,constraints=run.constraints,
            pressure=True,**split_potentials(run.potentials))
        with reference_patch, closing(iterator):
            start = perf_counter()
            initial = next(iterator)
            setup.append(perf_counter()-start)
            start = perf_counter()
            count = 0
            for frame in iterator:
                count += 1
                if repeat == 0:
                    for name in ('positions','velocities','forces','constraint_forces'):
                        arrays[name].append(getattr(frame,name))
                    arrays['pressure'].append(frame.pressure_tensor)
                    energies = (frame.potential_energy,frame.kinetic_energy)
                    if frame.extended_energy is not None:
                        energies += (frame.extended_energy,)
                    arrays['energy'].append(energies)
            trials.append(perf_counter()-start)
        if count != args.steps:
            raise AssertionError('incomplete benchmark trajectory')
        print(f'trial {repeat+1}: {trials[-1]:.6f} s for {count} steps',flush=True)
    np.savez(args.out/'frames.npz',**{name:np.asarray(values) for name,values in arrays.items()})
    exact = None
    errors = {}
    if args.compare:
        with np.load(args.compare,allow_pickle=False) as reference:
            exact = True
            for name,values in arrays.items():
                values = np.asarray(values)
                if values.shape != reference[name].shape:
                    raise AssertionError(f'{name} frame shape changed')
                errors[name] = float(np.max(abs(values-reference[name])))
                exact &= np.array_equal(values,reference[name])
        if not exact:
            raise AssertionError(f'completed frames changed: {errors}')
    result = dict(particles=len(run.state.ids),constraints=len(run.constraints.bonds),steps=args.steps,
        setup_seconds=setup,samples_seconds=trials,median_seconds=median(trials),
        median_steps_per_second=args.steps/median(trials),matches_baseline_exactly=exact,max_difference=errors,
        package=str(Path(matterweave.__file__).resolve()),python=platform.python_version(),
        code_sha256=code_hashes,input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        constraint_solver='scalar' if args.scalar_reference else 'automatic',
        numpy=np.__version__,platform=platform.platform(),
        notes='One worker, one FFT/BLAS thread. Pressure and all completed-step diagnostics enabled.')
    (args.out/'timing.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()

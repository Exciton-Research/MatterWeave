#!/usr/bin/env python3
"""Matched deterministic copper controls with zero initial center momentum."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from benchmarks.angular_metals import AMU_TO_EV_PS2_PER_A2
from benchmarks.copper_elasticity import state_for, LAMMPS_PRESSURE
from benchmarks.native_physics import reference
from benchmarks.reference_throughput import provenance
from benchmarks.research_followup import digest, write_json
from matterweave import EAM, IsotropicNPT, NoseHoover
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
KB = 8.617343e-5
FIELDS = ('positions_A', 'velocities_A_per_ps', 'forces_eV_per_A', 'box_A',
          'potential_eV', 'kinetic_eV', 'pressure_eV_per_A3')


def zero_momentum_state(side, temperature, seed, *, mode='base', amount=0., lattice=3.615):
    state = state_for(side, lattice, mode, amount, jitter=True)
    mass = 63.55*AMU_TO_EV_PS2_PER_A2
    velocities = np.random.default_rng(seed).normal(0., np.sqrt(KB*temperature/mass), (len(state.ids), 3))
    velocities -= velocities.mean(axis=0)
    return replace(state, masses=(mass,)*len(state.ids), velocities=velocities)


def control(out, lmp, potential, side, temperature, ensemble):
    folder = Path(out)/f'N{4*side**3}-T{temperature}-{ensemble}'
    folder.mkdir(parents=True, exist_ok=False)
    state = zero_momentum_state(side, temperature, 294701+1000*side+temperature,
                                mode='simple_xy_shear' if ensemble == 'NVT' else 'base',
                                amount=.005 if ensemble == 'NVT' else 0.)
    model = replace(EAM.from_funcfl(potential, element='Cu'), array_backend='numpy')
    bath = (IsotropicNPT(temperature*KB, 0., .1, 1., tchain=3, pchain=3, extra_dof=3)
            if ensemble == 'NPT' else NoseHoover(temperature*KB, .1, tchain=3, extra_dof=3))
    options = {ensemble.lower(): bath}
    steps, dt = 80, .002
    extra = ' iso 0 0 1 pchain 3 mtk yes fixedpoint 0 0 0' if ensemble == 'NPT' else ''
    fixes = ['unfix integrate', f'fix bath all {ensemble.lower()} temp {temperature} {temperature} .1 tchain 3'+extra,
             'fix_modify bath temp full'+(' press tensor' if ensemble == 'NPT' else '')]
    source = folder/'lammps'; source.mkdir()
    thermo, coordinates, boxes = reference(source, str(lmp), replace(state, masses=(63.55,)*len(state.ids)), {},
        ['pair_style eam', f'pair_coeff * * "{potential}"'], dt, steps, fixes=fixes,
        units='metal', independent_thermo=True, record_boxes=True, extra_dof=3)
    start = time.perf_counter()
    frames = list(periodic_md(state.positions, state.velocities, state.cell, masses=state.masses,
                             types=state.types, potentials=(model,), dt=dt, steps=steps, pressure=True, **options))
    elapsed = time.perf_counter()-start
    errors = np.zeros(len(FIELDS))
    momentum = source_momentum = 0.
    for frame, row, atoms, box in zip(frames, thermo, coordinates, boxes, strict=True):
        errors = np.maximum(errors, (np.max(abs(frame.positions-atoms[:, 1:4])),
            np.max(abs(frame.velocities-atoms[:, 4:7])), np.max(abs(frame.forces-atoms[:, 7:10])),
            np.max(abs(frame.settings.box-box)), abs(frame.potential_energy-row[1]), abs(frame.kinetic_energy-row[2]),
            np.max(abs(np.asarray(frame.pressure_tensor)-row[5:11]/LAMMPS_PRESSURE))))
        momentum = max(momentum, float(np.max(abs(np.sum(frame.velocities*np.asarray(state.masses)[:, None], axis=0)))))
        source_momentum = max(source_momentum, float(np.max(abs(np.sum(atoms[:, 4:7]*np.asarray(state.masses)[:, None], axis=0)))))
        if frame.removed_dof != 3:
            raise ValueError('thermal exclusions were not reported')
    save_checkpoint(folder/'checkpoint.npz', frames[37])
    repeated = restart(folder/'checkpoint.npz', steps=steps-37, pressure=True)
    try:
        for actual, expected in zip(repeated, frames[37:], strict=True):
            for field in ('positions', 'velocities', 'forces'):
                if not np.array_equal(getattr(actual, field), getattr(expected, field)):
                    raise ValueError('checkpoint changed '+field)
            if actual.chain_state != expected.chain_state or actual.potential_energy != expected.potential_energy:
                raise ValueError('checkpoint changed thermostat phase or energy')
    finally:
        repeated.close()
    result = dict(particles=len(state.ids), target_K=temperature, ensemble=ensemble, steps=steps, dt_ps=dt,
                  thermal_dof=3*len(state.ids)-3, extra_dof=3, maximum_absolute_error=1e-8,
                  errors=dict(zip(FIELDS, errors.tolist())), passed=bool(np.max(errors) <= 1e-8 and max(momentum, source_momentum) <= 1e-10),
                  maximum_absolute_total_momentum=momentum, maximum_source_momentum=source_momentum,
                  momentum_tolerance_eV_ps_per_A=1e-10, exact_checkpoint=True, native_seconds=elapsed,
                  source_sha256={str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob('*')) if p.is_file()})
    write_json(folder/'comparison.json', result)
    print(json.dumps(dict(case=folder.name, passed=result['passed'], maximum_error=float(max(errors)))), flush=True)
    return result


def collect(out, lmp, potential, workers):
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/'environment.json', dict(environment=provenance(), program_sha256=digest(__file__),
        potential_sha256=digest(potential), lammps_sha256=digest(lmp),
        lammps_version=subprocess.check_output([str(lmp), '-h'], text=True).splitlines()[1],
        runtime_sha256={str(p.relative_to(ROOT)): digest(p) for p in sorted((ROOT/'matterweave').glob('*.py'))},
        scope='Deterministic implementation and checkpoint controls; not production ensemble convergence.'))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(control, str(out), str(lmp), str(potential), side, temperature, ensemble)
                   for side in (3, 4, 6) for temperature in (300, 600) for ensemble in ('NPT', 'NVT')]
        results = [future.result() for future in as_completed(futures)]
    write_json(out/'results.json', dict(cases=results, planned=12, failed=sum(not row['passed'] for row in results)))
    if any(not row['passed'] for row in results):
        raise ValueError('matched momentum controls failed; retain and inspect every case')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--lmp', required=True, type=Path)
    parser.add_argument('--potential', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    collect(args.out.resolve(), args.lmp.resolve(), args.potential.resolve(), args.workers)

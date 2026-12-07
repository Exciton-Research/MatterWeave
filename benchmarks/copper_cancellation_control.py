#!/usr/bin/env python3
"""Separate tiny-increment cancellation on the four earlier selected states."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from benchmarks.reference_paths import lammps_potentials
from benchmarks import copper_response as earlier
from benchmarks.copper_ensemble_curvature import FrozenShear
from benchmarks.research_followup import digest, write_json
from matterweave import Cell


def run(out):
    root = earlier.ROOT; previous = root/'benchmarks/results/copper-curvature-diagnostic/results.json'
    old = json.loads(previous.read_text()); p = json.loads(earlier.PROTOCOL.read_text()); rows = []; inputs = {}
    evidence = json.loads((root/'benchmarks/results/copper-response/evidence.json').read_text())
    for row in old['results']:
        relative = 'raw/'+row['case']+'/curvature-configurations.npz'
        path = root/'benchmarks/results/copper-response'/relative
        if digest(path) != evidence['artifacts'][relative]:
            raise ValueError('Earlier selected configuration changed')
        inputs[relative] = digest(path)
        with np.load(path) as arrays:
            index = arrays['steps'].tolist().index(row['step']); cell = Cell(tuple(arrays['lengths']))
            spec = p['models'][row['model']]; potential = lammps_potentials()/spec['file']
            if digest(potential) != spec['sha256']:
                raise ValueError('Potential changed')
            model = earlier.prior.load_model(potential, spec)
            frozen = FrozenShear(model, arrays['positions'][index], cell)
        increments = list(map(float, row['increments']))
        sweep = frozen.sweep(increments, [.0003, .001, .003, .01, .03])
        conversion = p['settings']['units']['GPa_per_eV_per_A3']/cell.volume
        estimates = {}
        for h in map(str, increments):
            estimates[h] = dict(energy_termwise_GPa=sweep['energy_curvature_eV'][h]*conversion,
                energy_bulk_GPa=sweep['bulk_energy_curvature_eV'][h]*conversion,
                virial_GPa=sweep['virial_curvature_eV'][h]*conversion,
                crossing_pairs=sweep['cutoff_crossing_pairs'][h],
                earlier_native_bulk_GPa=row['increments'][h]['native_GPa'],
                earlier_source_bulk_GPa=row['increments'][h]['source_GPa'])
        rows.append(dict(label=row['label'], case=row['case'], step=row['step'], model=row['model'],
            volume_A3=cell.volume, regular_GPa=sweep['regular_eV']*conversion, increments=estimates))
    report = dict(configurations=4, results=rows, original_configurations_sha256=inputs,
        earlier_diagnostic_sha256=digest(previous), derivative_helper_sha256=digest(root/'benchmarks/copper_ensemble_curvature.py'),
        program_sha256=digest(__file__), environment=dict(python=sys.version, numpy=np.__version__,
            extended_sum_mantissa_bits=np.finfo(np.longdouble).nmant),
        scope='All four earlier post hoc selected configurations, all seven earlier increments. '
        'No new MD, source energies, fresh-parent observation or extension of the fresh registered increment set. '
        'A virial/regular comparison without cutoff crossings distinguishes cancellation from a cutoff contribution; '
        'termwise energy accumulation reduces but does not eliminate finite-precision error.')
    out.mkdir(parents=True, exist_ok=False); write_json(out/'results.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); result = run(args.out.resolve())
    print('Retained all', result['configurations'], 'earlier selected states and all seven increments.')

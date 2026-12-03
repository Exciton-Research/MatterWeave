#!/usr/bin/env python3
"""Additional production-gate and terminal-checkpoint checks for diagnostics.

This receipt lives outside the immutable observation archive. The separate
publisher already reanalyzes every primary estimator from retained data.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks import copper_sampling as study
from benchmarks.copper_sampling_analysis import read_rows, verify_registration
from benchmarks.research_followup import digest, write_json
from matterweave.checkpoint import restart


def verify_gates(gate_path, environment, p):
    """Match retained controls to the actual precollection provenance."""
    gates = json.loads(gate_path.read_text())
    if (digest(gate_path) != environment['gates_sha256'] or not gates['passed']
            or gates['protocol_sha256'] != digest(study.PROTOCOL)
            or gates['program_sha256'] != environment['helpers_sha256']['benchmarks/copper_sampling.py']
            or gates['lammps_sha256'] != environment['lammps_sha256']
            or [r['case'] for r in gates['cases']] != study.gate_cases(p)):
        raise ValueError('implementation gates must match the precollection environment')
    errors = [r['initial_error'] for r in gates['cases']]
    traces = [r['deterministic_NH_error'] for r in gates['cases'] if r['case']['sampler'] == 'nose_hoover']
    if (len(errors) != 13 or len(traces) != 8 or any(not r['passed'] for r in gates['cases'])
            or not np.isfinite(errors+traces).all() or max(errors+traces) > p['gates']['field_tolerance']):
        raise ValueError('every registered implementation gate must pass')
    return dict(gate_cases=13, deterministic_NH_traces=8,
        maximum_initial_gate_error=max(errors), maximum_NH_trace_error=max(traces))


def verify(data):
    environment, p = verify_registration(data)
    gate_path = data/'implementation-gates/results.json'
    gate_summary = verify_gates(gate_path, environment, p)
    checkpoints = []
    for case in study.cases(p):
        if case['engine'] != 'native':
            continue
        folder = data/'native'/case['name']; path = folder/'checkpoint.npz'; before = digest(path)
        frame = next(iter(restart(path, steps=0, pressure=True)))
        with np.load(folder/'configurations.npz') as arrays:
            if (not np.array_equal(frame.positions, arrays['positions'][-1])
                    or not np.array_equal(frame.types, arrays['types'])
                    or int(arrays['steps'][-1]) != frame.step or arrays['elapsed_ps'][-1] != 800.):
                raise ValueError('terminal native checkpoint and retained configuration differ')
        if frame.step != 480000 or frame.settings.dt != .002:
            raise ValueError('exact continuation terminal step differs')
        rows = read_rows(folder/'energies.csv.gz')
        expected = np.array([rows[key][-1] for key in study.FIELDS])
        actual = np.array(study.native_values(frame, 800., p))
        error = float(np.max(abs(actual-expected)))
        if not np.isfinite(actual).all() or error > 1e-7 or digest(path) != before:
            raise ValueError('terminal checkpoint fields differ or checkpoint was changed')
        checkpoints.append(dict(case=case['name'], checkpoint_sha256=before,
            step=frame.step, positions_exact=True, maximum_field_error=error, input_unchanged=True))
    if len(checkpoints) != 16:
        raise ValueError('all native terminal checkpoints required')
    published = json.loads((data/'verification.json').read_text())
    if not published['passed'] or not published['complete_reanalysis']:
        raise ValueError('complete archive reanalysis required first')
    return dict(passed=True, verifier_sha256=digest(__file__), archive_verification_sha256=digest(data/'verification.json'),
        environment_sha256=digest(data/'environment.json'), gates_sha256=digest(gate_path),
        **gate_summary,
        native_terminal_checkpoints=checkpoints,
        scope='Precollection gate provenance and all 16 native terminal physical checkpoints. '
            'The separately recorded complete archive reanalysis verifies every estimator; these checks add no independent parents.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True); parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); result = verify(args.data.resolve()); write_json(args.out, result)
    print('Verified 13 registered gates and all 16 native terminal checkpoints.')

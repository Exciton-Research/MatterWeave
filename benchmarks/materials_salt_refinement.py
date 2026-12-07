#!/usr/bin/env python3
"""Bounded doubled-mesh salt controls; preserve the original force failures."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from matterweave import PPPM
from benchmarks.materials_campaign import PROTOCOL, name_of
from benchmarks.materials_controls import compare, final_arguments, gradient_error, nve, point
from benchmarks.system_studies import ROOT, digest, write_json

REFINEMENT = ROOT/'benchmarks/materials-salt-refinement-protocol.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--original-controls', type=Path, required=True)
    parser.add_argument('--si-potential', type=Path, required=True)
    parser.add_argument('--lmp', type=Path, required=True)
    args = parser.parse_args()
    p = json.loads(PROTOCOL.read_text()); refinement = json.loads(REFINEMENT.read_text())
    original = json.loads(args.original_controls.read_text())
    if original['passed']:
        raise ValueError('This registered follow-up addresses retained original salt failures')
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'protocol.json').write_bytes(REFINEMENT.read_bytes())
    result = dict(collection_protocol_sha256=digest(PROTOCOL), refinement_protocol_sha256=digest(REFINEMENT),
        program_sha256=digest(__file__), controls_program_sha256=digest(ROOT/'benchmarks/materials_controls.py'),
        original_controls_sha256=digest(args.original_controls), lammps_sha256=digest(args.lmp),
        original_controls_passed=original['passed'], matched=[], numerical=[])
    for side in p['salt']['sides']:
        source = args.production/name_of('salt', side, p['salt']['temperatures'][0], p['seeds'][0])/'final-checkpoint.npz'
        f, options = final_arguments(source)
        terms = tuple(replace(t, mesh=tuple(refinement['mesh_factor']*n for n in t.mesh))
                      if isinstance(t, PPPM) else t for t in options['potentials'])
        fine = dict(options, potentials=terms)
        first, second = point(options), point(fine)
        static = dict(energy_change_per_ion=(second.potential_energy-first.potential_energy)/len(f.positions),
            max_force_change=float(np.max(abs(second.forces-first.forces))),
            max_pressure_tensor_change=float(np.max(abs(np.array(second.pressure_tensor)-np.array(first.pressure_tensor)))))
        for ensemble in ('nve', 'npt'):
            result['matched'].append(compare('salt', side, fine, args.lmp.resolve(), args.si_potential.resolve(),
                args.out/f'salt-s{side}-{ensemble}', npt=ensemble == 'npt'))
        result['numerical'].append(dict(side=side, source_sha256=digest(source),
            mesh=list(next(t.mesh for t in terms if isinstance(t, PPPM))), coarse_to_fine=static,
            gradient_error=gradient_error(fine), nve=nve(fine, f, 'salt', side, args.out)))
        print('Completed refined salt size', side, flush=True)
    checks = [r['passed'] for r in result['matched']]
    checks += [r['gradient_error'] < p['checks']['gradient_error'] for r in result['numerical']]
    checks += [b['passed'] for r in result['numerical'] for b in r['nve']]
    result.update(passed=bool(all(checks)), new_independent_parents=0,
        scope=refinement['interpretation'], artifacts={str(f.relative_to(args.out)):digest(f)
            for f in sorted(args.out.rglob('*')) if f.is_file() and f.name != 'dump'})
    write_json(args.out/'results.json', result)
    print('Refined salt numerical checks:', result['passed'], flush=True)


if __name__ == '__main__':
    main()

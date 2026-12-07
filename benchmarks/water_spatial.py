#!/usr/bin/env python3
"""Separate timestep, mesh and real-space electrostatic errors in rigid water."""

import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path

import numpy as np

from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart
from benchmarks.system_studies import ROOT, case_name, digest, write_json

PROTOCOL = ROOT/'benchmarks/water-spatial-protocol.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    p = json.loads(PROTOCOL.read_text())
    registration = dict(protocol_sha256=digest(PROTOCOL), program_sha256=digest(__file__), sources={})
    for side in p['sides']:
        path = args.production/case_name('water', side, p['target'], p['seed'])/'final-checkpoint.npz'
        registration['sources'][str(side)] = digest(path)
    write_json(args.out/'registration.json', registration)
    results = []
    for side in p['sides']:
        path = args.production/case_name('water', side, p['target'], p['seed'])/'final-checkpoint.npz'
        f = next(restart(path, steps=0, pressure=True)); s = f.settings
        base = dict(positions=f.positions, velocities=f.velocities, box=s.box, masses=s.masses,
            types=f.types, charges=f.charges, model=s.model, constraints=s.constraints)
        original_force = None; original_energy = None
        for treatment, dt in product(p['treatments'], p['timesteps_ps']):
            electro = replace(s.potentials[0], alpha=treatment['alpha'],
                mesh=(side*treatment['mesh_per_side'],)*3, order=treatment['order'])
            rows = []
            for frame in periodic_md(**base, potentials=(electro,), dt=dt, steps=round(p['duration_ps']/dt)):
                if frame.step == 0:
                    if original_force is None:
                        original_force = frame.forces.copy(); original_energy = frame.potential_energy
                    static_force = float(np.max(abs(frame.forces-original_force)))
                    static_energy = float((frame.potential_energy-original_energy)/(len(frame.positions)//3))
                rows.append((frame.step*dt, frame.potential_energy+frame.kinetic_energy))
            energy = np.array(rows)[:, 1]
            name = f'water-s{side}-{treatment["name"]}-dt{dt:g}.csv'
            np.savetxt(args.out/name, rows, delimiter=',', header='time_ps,total_energy_eV', comments='')
            result = dict(side=side, treatment=treatment['name'], dt_ps=dt,
                alpha=treatment['alpha'], mesh=list(electro.mesh), order=electro.order,
                static_energy_change_eV_per_molecule=static_energy,
                static_max_force_change_eV_per_A=static_force,
                max_energy_excursion_over_initial_kinetic=float(np.max(abs(energy-energy[0]))/f.kinetic_energy),
                final_energy_change_over_initial_kinetic=float((energy[-1]-energy[0])/f.kinetic_energy),
                trace=name, trace_sha256=digest(args.out/name))
            results.append(result); print(json.dumps(result), flush=True)
    (args.out/'protocol.json').write_bytes(PROTOCOL.read_bytes())
    write_json(args.out/'results.json', dict(**registration, runs=results,
        scope='Two existing parents and twelve diagnostic branches; no new thermal sampling or independent replica count. Original study is unchanged.'))


if __name__ == '__main__':
    main()

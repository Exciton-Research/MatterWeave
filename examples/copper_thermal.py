#!/usr/bin/env python3
"""Run a short, zero-momentum Cu_u3.eam NPT example and save GUI-ready results."""
import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from matterweave import EAM, IsotropicNPT
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint
from matterweave.trajectory import write_dump_frame

KB = 8.617343e-5
MASS = 63.55*0.00010364269
GPA = 160.2176634
CU_U3_SHA256 = '3436c491a4c75ea8b7141adbc6ee382a118f5fdb47f609c2a660fc1eb772599f'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('potential', type=Path, help='local Cu_u3.eam file; checksum is verified')
    parser.add_argument('--out', type=Path, required=True, help='new output directory')
    parser.add_argument('--steps', type=int, default=1000, help='integration steps at 2 fs per step (default: 1000)')
    parser.add_argument('--temperature', type=float, default=300., help='target temperature in kelvin (default: 300)')
    parser.add_argument('--seed', type=int, default=20261201)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    potential_hash = hashlib.sha256(args.potential.read_bytes()).hexdigest()
    if potential_hash != CU_U3_SHA256:
        parser.error('this example requires the recorded Cu_u3.eam tabulation; the supplied bytes differ')
    model = replace(EAM.from_funcfl(args.potential, element='Cu'), array_backend='numpy', skin=.3)
    side, lattice, dt = 3, 3.615, .002
    basis = ((0., 0., 0.), (.5, .5, 0.), (.5, 0., .5), (0., .5, .5))
    x = lattice*np.array([(i+a, j+b, k+c) for i in range(side) for j in range(side) for k in range(side) for a, b, c in basis])
    rng = np.random.default_rng(args.seed)
    x += rng.uniform(-.015, .015, x.shape)
    v = rng.normal(0., np.sqrt(KB*args.temperature/MASS), x.shape)
    v -= v.mean(axis=0)  # equal masses: project center velocity once, without rescaling
    count = len(x); degrees = 3*count-3
    bath = IsotropicNPT(args.temperature*KB, 0., .1, 1., tchain=3, pchain=3, mtk=True, extra_dof=3)
    args.out.mkdir(parents=True, exist_ok=False)
    record = dict(status='running', dt=dt, time_unit='ps', ensemble='NPT', model='Cu_u3.eam',
        particles=count, thermal_dof=degrees, target_temperature=args.temperature, potential_sha256=potential_hash,
        seed=args.seed, initial_lattice_A=lattice, program_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sampling=dict(thermal_dof=degrees, temperature_kind='3N-3 velocity degrees of freedom', momentum='initial equal-mass center-velocity projection', independent_root=f'tutorial-{args.seed}'),
        units=dict(potential='eV', kinetic='eV', total='eV', temperature='K', internal_temperature='K', full_temperature='K',
                   pressure='GPa', volume='angstrom^3', lattice='angstrom', com_kinetic_fraction='fraction',
                   com_px='eV ps/angstrom', com_py='eV ps/angstrom', com_pz='eV ps/angstrom'),
        note='Short usage demonstration. No discarded equilibration interval or converged material estimate is implied.')
    metadata = args.out/'run.json'
    metadata.write_text(json.dumps(record, indent=2)+'\n', encoding='ascii')
    fields = ('step', 'potential', 'kinetic', 'total', 'temperature', 'internal_temperature', 'full_temperature',
              'pressure', 'volume', 'lattice', 'com_kinetic_fraction', 'com_px', 'com_py', 'com_pz')
    try:
        with (args.out/'energies.csv').open('x', newline='', encoding='ascii') as stream, (args.out/'trajectory.dump').open('x', encoding='ascii') as dump:
            writer = csv.writer(stream, lineterminator='\n'); writer.writerow(fields)
            for frame in periodic_md(x, v, (side*lattice,)*3, masses=MASS, potentials=(model,), dt=dt,
                                     steps=args.steps, pressure=True, npt=bath):
                if frame.step % 10 == 0 or frame.step == args.steps:
                    kinetic = frame.kinetic_energy
                    momentum = MASS*frame.velocities.sum(axis=0)
                    center_energy = float(momentum@momentum)/(2*count*MASS)
                    volume = float(np.prod(frame.settings.box))
                    writer.writerow((frame.step, frame.potential_energy, kinetic, frame.potential_energy+kinetic,
                        2*kinetic/(degrees*KB), 2*(kinetic-center_energy)/(degrees*KB), 2*kinetic/(3*count*KB),
                        frame.pressure_tensor.scalar*GPA, volume, volume**(1/3)/side,
                        center_energy/kinetic if kinetic else 0., *momentum))
                    write_dump_frame(dump, frame, frame.forces, frame.settings.box)
        save_checkpoint(args.out/'checkpoint.npz', frame)
    except Exception as exc:
        record.update(status='failed', error=str(exc))
        metadata.write_text(json.dumps(record, indent=2)+'\n', encoding='ascii')
        raise
    record.update(status='completed', steps=args.steps)
    metadata.write_text(json.dumps(record, indent=2)+'\n', encoding='ascii')
    print(f'Saved {args.steps*dt:g} ps of recorded dynamics to {args.out}')


if __name__ == '__main__':
    main()

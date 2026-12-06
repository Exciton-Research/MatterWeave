#!/usr/bin/env python3
"""Collect reproducible aluminium, short-chain polymer and rigid water studies.

Run from the engine checkout. The fixed protocol is an input, never rewritten
by this collector. Per-case raw output and complete final checkpoints stay in
the requested output directory. See docs/system-expansion.md for conventions.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import hashlib
from itertools import product
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

from matterweave import (Cell, EAM, FENEBonds, LennardJones,
    LennardJonesMixture, NoseHoover, PPPM, Rattle, SpecialBonds)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT/'benchmarks/system-expansion-protocol.json'
KB = 8.617343e-5
AMU = 1.0364269e-4
COULOMB = 14.3996454784255
T95 = 3.182446305284263


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def chain_coordinates(x, lengths, chain_length=8):
    """Unwrap each connected chain, independently of its periodic image."""
    x = np.asarray(x).reshape(-1, chain_length, 3)
    bonds = np.diff(x, axis=1)
    bonds -= lengths*np.rint(bonds/lengths)
    return np.concatenate((np.zeros_like(x[:, :1]), np.cumsum(bonds, axis=1)), axis=1)


def polymer_observations(x, lengths):
    chain = chain_coordinates(x, lengths)
    centered = chain-chain.mean(axis=1, keepdims=True)
    return dict(rg2=float(np.mean(np.sum(centered**2, axis=2))),
                end_to_end2=float(np.mean(np.sum(chain[:, -1]**2, axis=1))),
                bond_length=float(np.linalg.norm(np.diff(chain, axis=1), axis=2).mean()))


def water_observations(x, lengths):
    """Geometric directed hydrogen bonds and errors in all rigid distances."""
    molecules = x.reshape(-1, 3, 3)
    oo = molecules[None, :, 0]-molecules[:, None, 0]
    oo -= lengths*np.rint(oo/lengths)
    distances = np.linalg.norm(oo, axis=2)
    near = (distances > 0) & (distances < 3.5)
    hbond = 0
    for h in (1, 2):
        oh = molecules[:, h]-molecules[:, 0]
        oh -= lengths*np.rint(oh/lengths)
        cosine = np.einsum('ik,ijk->ij', oh, oo)/np.maximum(distances, 1e-30)
        cosine /= np.linalg.norm(oh, axis=1)[:, None]
        hbond += np.count_nonzero(near & (cosine > np.cos(np.pi/6)))
    errors = []
    for a, b, length in ((0, 1, 1.), (0, 2, 1.), (1, 2, np.sqrt(8/3))):
        delta = molecules[:, a]-molecules[:, b]
        delta -= lengths*np.rint(delta/lengths)
        errors.append(np.max(abs(np.linalg.norm(delta, axis=1)-length)))
    return dict(coordination=float(near.sum()/len(molecules)),
                hbonds=float(hbond/len(molecules)), rigid_error=float(max(errors)))


def pair_histogram(x, lengths, edges):
    delta = x[:, None]-x[None, :]
    delta -= lengths*np.rint(delta/lengths)
    distances = np.linalg.norm(delta, axis=2)[np.triu_indices(len(x), 1)]
    return np.histogram(distances, bins=edges)[0]


def rdf_normalization(count, volume, edges):
    # Finite N ideal gas, unordered pairs. Distances must be below L_min/2.
    shells = 4*np.pi/3*np.diff(np.asarray(edges)**3)
    return count*(count-1)/(2*volume)*shells


def build_system(family, side, temperature, seed, al_potential=None):
    protocol = json.loads(PROTOCOL.read_text())
    p = protocol[family]
    rng = np.random.default_rng(seed)
    if family == 'aluminium':
        if al_potential is None or digest(al_potential) != p['potential_sha256']:
            raise ValueError('Supply the recorded Al_mm.eam.fs bytes with --al-potential')
        a = p['lattice_A']
        basis = ((0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5))
        x = a*np.array([(i+u, j+v, k+w) for i, j, k in product(range(side), repeat=3)
                       for u, v, w in basis])
        mass = np.full(len(x), 26.98154*AMU)
        term = replace(EAM.from_fs(al_potential), array_backend='numpy', skin=.3)
        args = dict(potentials=(term,))
    elif family == 'polymer':
        a = p['density']**(-1/3)
        plane = [(i, j) for j in range(side)
                 for i in (range(side) if j % 2 == 0 else reversed(range(side)))]
        # A Hamiltonian path through the cubic lattice, cut into eight-bead chains.
        x = a*np.array([(i, j, k) for k in range(side)
                       for i, j in (plane if k % 2 == 0 else reversed(plane))], float)
        bonds = tuple((i, i+1) for i in range(len(x)) if i % 8 != 7)
        special = SpecialBonds(bonds, lj=(0., 1., 1.))
        mass = np.ones(len(x))
        args = dict(model=LennardJones(1., 1., 2**(1/6), special_bonds=special, skin=.3),
                    potentials=(FENEBonds(bonds),))
    elif family == 'water':
        a = (18.0154/.602214076/p['density_g_cm3'])**(1/3)
        shape = np.array([[0, 0, 0], [1, 0, 0], [-1/3, np.sqrt(8)/3, 0.]])
        coordinates = []
        for point in product(range(side), repeat=3):
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            coordinates.extend(shape@q+np.array(point)*a+a/2)
        x = np.array(coordinates)
        mass = np.tile([15.9994, 1.008, 1.008], len(x)//3)*AMU
        bonds = tuple((i, i+j) for i in range(0, len(x), 3) for j in (1, 2))
        special = SpecialBonds(bonds, lj=(0.,)*3, coul=(0.,)*3)
        cutoff = p['cutoff_A']
        lj = LennardJonesMixture(((1, 1, .1553*.0433641153, 3.166, cutoff),
            (1, 2, 0., 1., cutoff), (2, 2, 0., 1., cutoff)), special_bonds=special, skin=.3)
        mesh = (side*p['mesh_per_side'],)*3
        electro = PPPM(cutoff=cutoff, alpha=p['alpha_per_A'], mesh=mesh,
            order=p['order'], dielectric=1/COULOMB, special_bonds=special)
        rigid = Rattle(tuple((i, i+j, 1.) for i in range(0, len(x), 3) for j in (1, 2))+
            tuple((i+1, i+2, np.sqrt(8/3)) for i in range(0, len(x), 3)), tolerance=1e-10)
        args = dict(model=lj, potentials=(electro,), constraints=rigid,
                    types=np.tile([1, 2, 2], len(x)//3),
                    charges=np.tile([-.8476, .4238, .4238], len(x)//3))
    else:
        raise ValueError('Unknown system')
    lengths = np.full(3, side*a)
    thermal = temperature*(1. if family == 'polymer' else KB)
    v = rng.normal(size=x.shape)*np.sqrt(thermal/mass[:, None])
    v -= np.average(v, axis=0, weights=mass)
    removed = len(args['constraints'].bonds) if 'constraints' in args else 0
    if removed:
        v = np.array(args['constraints'].velocities(x, v, mass, Cell(lengths), p['dt'], range(len(x))))
    # Exact initial kinetic temperature after mass-weighted and rigid projection.
    v *= np.sqrt((3*len(x)-removed-3)*thermal/np.sum(mass[:, None]*v*v))
    args.update(positions=x, velocities=v, masses=mass, box=lengths, pressure=True,
                nvt=NoseHoover(thermal, p['tdamp'], extra_dof=3), dt=p['dt'])
    return args


def case_name(family, side, temperature, seed, half=False):
    return f'{family}-s{side}-T{temperature:g}-r{seed}'+('-halfdt' if half else '')


def collect(job):
    family, side, temperature, seed, half, out, al_potential = job
    protocol = json.loads(PROTOCOL.read_text())
    p = protocol[family]
    name = case_name(family, side, temperature, seed, half)
    folder = Path(out)/name
    if (folder/'summary.json').exists():
        note = json.loads((folder/'summary.json').read_text())
        if note['protocol_sha256'] != digest(PROTOCOL):
            raise ValueError('Existing run used a different protocol')
        for filename, sha in note['artifacts'].items():
            if digest(folder/filename) != sha:
                raise ValueError('Existing raw run changed: '+str(folder/filename))
        return dict(case=name, reused=True)
    folder.mkdir(parents=True, exist_ok=False)
    args = build_system(family, side, temperature, seed, al_potential)
    if half:
        args['dt'] /= 2
    dt = args['dt']
    count = len(args['positions'])
    steps = round(p['end']/dt)
    scalar_stride = protocol['sampling']['scalar_stride_steps']*(2 if half else 1)
    movie_stride = steps//(protocol['sampling']['configuration_frames']-1)
    warm_step = round(p['warm']/dt)
    midpoint = (warm_step+steps)//2
    lengths = np.asarray(args['box'])
    # RDF radii share the same grid across each family's two cell sizes.
    small = build_system(family, p['sides'][0], temperature, seed, al_potential)
    radius = min(protocol['sampling']['rdf_max_A_or_sigma'], .49*min(small['box']))
    edges = np.linspace(0, radius, protocol['sampling']['rdf_bins']+1)
    rdf_sum = np.zeros(len(edges)-1)
    rdf_frames = 0
    arrays, frame_steps, rows = [], [], []
    initial_msd = None
    start = perf_counter()
    write_json(folder/'started.json', dict(case=name, protocol_sha256=digest(PROTOCOL),
        collector_sha256=digest(__file__), python=platform.python_version(), numpy=np.__version__))
    with (folder/'scalars.csv').open('w') as stream:
        writer = None
        for frame in periodic_md(**args, steps=steps):
            if frame.step % movie_stride == 0:
                arrays.append(frame.positions.copy()); frame_steps.append(frame.step)
            if frame.step % scalar_stride:
                continue
            x = frame.positions
            # Frame.removed_dof already includes the thermostat's three COM modes.
            removed = frame.removed_dof
            scale = 1. if family == 'polymer' else KB
            sample = dict(step=frame.step, time=frame.step*dt,
                temperature=2*frame.kinetic_energy/(3*count-removed)/scale,
                potential_per_particle=frame.potential_energy/count,
                total_per_particle=(frame.potential_energy+frame.kinetic_energy)/count,
                pressure=frame.pressure_tensor.scalar)
            if family == 'polymer':
                sample.update(polymer_observations(x, lengths))
            elif family == 'water':
                sample.update(water_observations(x, lengths))
            centers = x[::3] if family == 'water' else x
            if frame.step == warm_step:
                initial_msd = centers.copy()
            sample['msd'] = 0. if initial_msd is None else float(np.mean(np.sum((centers-initial_msd)**2, axis=1)))
            if warm_step <= frame.step < steps:
                selected = centers
                rdf_sum += pair_histogram(selected, lengths, edges)
                rdf_frames += 1
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(sample)); writer.writeheader()
            writer.writerow(sample)
            rows.append(sample)
        stream.flush()
    final = frame
    save_checkpoint(folder/'final-checkpoint.npz', final)
    np.savez_compressed(folder/'configurations.npz', positions=np.array(arrays),
        steps=np.array(frame_steps), lengths=lengths,
        types=args.get('types', np.ones(count, dtype=int)),
        elapsed_ps=np.array(frame_steps)*dt)
    primary = [r for r in rows if warm_step <= r['step'] < steps]
    keys = [k for k in rows[0] if k not in ('step', 'time')]
    means = {k:float(np.mean([r[k] for r in primary])) for k in keys}
    shifts = {k:float(np.mean([r[k] for r in primary if r['step'] >= midpoint])-
                          np.mean([r[k] for r in primary if r['step'] < midpoint])) for k in keys}
    rdf_count = count//3 if family == 'water' else count
    rdf = rdf_sum/(rdf_frames*rdf_normalization(rdf_count, np.prod(lengths), edges))
    np.savetxt(folder/'rdf.csv', np.column_stack(((edges[:-1]+edges[1:])/2, rdf)),
               delimiter=',', header='r,g', comments='')
    files = ('scalars.csv', 'configurations.npz', 'rdf.csv', 'final-checkpoint.npz')
    note = dict(case=name, family=family, side=side, target=temperature, seed=seed,
        half_dt=half, particles=count, dt=dt, time_unit=p['time_unit'], steps=steps,
        sample_rows=len(primary), lengths=lengths.tolist(), means=means,
        late_minus_early=shifts, end_msd=rows[-1]['msd'],
        max_rigid_error=max((r.get('rigid_error', 0.) for r in rows)),
        elapsed_seconds=perf_counter()-start, protocol_sha256=digest(PROTOCOL),
        collector_sha256=digest(__file__),
        artifacts={name:digest(folder/name) for name in files})
    write_json(folder/'summary.json', note)
    return dict(case=name, seconds=note['elapsed_seconds'], temperature=means['temperature'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--al-potential', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--family', choices=('all', 'aluminium', 'polymer', 'water'), default='all')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text())
    receipt = args.out/'protocol.json'
    if receipt.exists() and digest(receipt) != digest(PROTOCOL):
        raise ValueError('Protocol changed after registration')
    if not receipt.exists():
        receipt.write_bytes(PROTOCOL.read_bytes())
    jobs = []
    for family in ('aluminium', 'polymer', 'water'):
        if args.family not in ('all', family):
            continue
        p = protocol[family]
        for side, temperature, seed in product(p['sides'], p['temperatures'], protocol['seeds']):
            job = (family, side, temperature, seed, False, str(args.out.resolve()),
                   str(args.al_potential.resolve()) if args.al_potential else None)
            jobs.append(job)
            if side == p['sides'][-1] and seed == protocol['seeds'][0]:
                jobs.append((*job[:4], True, *job[5:]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(collect, job):job[:5] for job in jobs}
        for future in as_completed(futures):
            try:
                print(json.dumps(future.result()), flush=True)
            except Exception as error:
                write_json(args.out/(case_name(*futures[future])+'.failed.json'),
                           dict(case=futures[future], error=repr(error)))
                raise


if __name__ == '__main__':
    main()

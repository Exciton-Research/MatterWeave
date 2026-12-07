#!/usr/bin/env python3
"""Fresh argon, silicon, NaCl, refined water and relaxed short-chain studies."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import replace
import gzip
from itertools import combinations, product
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from matterweave import (BornMayerHuggins, Cell, FENEBonds, IsotropicNPT,
    LennardJones, LennardJonesMixture, NoseHoover, PPPM, RadialMixture,
    Rattle, SpecialBonds, StillingerWeber)
from matterweave.array_md import periodic_md
from matterweave.checkpoint import save_checkpoint
from matterweave.trajectory import write_dump_frame
from benchmarks.system_studies import (AMU, COULOMB, KB, ROOT, digest,
    pair_histogram, polymer_observations, rdf_normalization, water_observations, write_json)

PROTOCOL = ROOT/'benchmarks/materials-campaign-protocol.json'
FAMILIES = ('argon', 'silicon', 'salt', 'water', 'polymer')
FCC = ((0., 0., 0.), (.5, .5, 0.), (.5, 0., .5), (0., .5, .5))
DIAMOND = FCC+tuple(tuple(v+.25 for v in b) for b in FCC)


def lattice(side, spacing, basis):
    return spacing*np.array([(i+u, j+v, k+w) for i, j, k in product(range(side), repeat=3)
                             for u, v, w in basis])


def shuffled_chains(side, rng, attempts_per_chain):
    """Lattice tail exchanges preserve chain length, occupancy and bond length."""
    plane = [(i, j) for j in range(side)
             for i in (range(side) if j % 2 == 0 else reversed(range(side)))]
    points = np.array([(i, j, k) for k in range(side)
                      for i, j in (plane if k % 2 == 0 else reversed(plane))], float)
    chains = points.reshape(-1, 8, 3).copy(); accepted = 0
    for _ in range(len(chains)*attempts_per_chain):
        first, second = rng.choice(len(chains), 2, replace=False)
        cut = int(rng.integers(1, 8))
        for a, b in ((chains[first, cut-1], chains[second, cut]),
                     (chains[second, cut-1], chains[first, cut])):
            d = a-b; d -= side*np.rint(d/side)
            if not np.isclose(d@d, 1., atol=1e-12):
                break
        else:
            saved = chains[first, cut:].copy()
            chains[first, cut:] = chains[second, cut:]
            chains[second, cut:] = saved
            accepted += 1
    return chains.reshape(-1, 3), accepted


def scale_velocities(x, mass, thermal, rng, constraints=None, box=None, dt=.001):
    v = rng.normal(size=x.shape)*np.sqrt(thermal/mass[:, None])
    v -= np.average(v, axis=0, weights=mass)
    removed = 0
    if constraints is not None:
        v = np.array(constraints.velocities(x, v, mass, Cell(box), dt, range(len(x))))
        removed = len(constraints.bonds)
    v *= np.sqrt((3*len(x)-removed-3)*thermal/np.sum(mass[:, None]*v*v))
    return v


def build_system(family, side, target, seed, variant='base', si_potential=None):
    p = json.loads(PROTOCOL.read_text())[family]
    rng = np.random.default_rng(seed)
    extra = {}
    if family == 'argon':
        spacing = p['sigma_A']*(4/p['density_reduced'])**(1/3)
        x = lattice(side, spacing, FCC)
        mass = np.full(len(x), p['mass_amu']*AMU)
        eps, sigma = p['epsilon_over_kB_K']*KB, p['sigma_A']
        args = dict(model=LennardJones(eps, sigma, p['cutoff_sigma']*sigma,
                    skin=.3, cutoff_mode=p['cutoff_mode']))
    elif family == 'silicon':
        if si_potential is None or digest(si_potential) != p['potential_sha256']:
            raise ValueError('Supply the pinned Si.sw file with --si-potential')
        spacing = p['lattice_A']; x = lattice(side, spacing, DIAMOND)
        mass = np.full(len(x), p['mass_amu']*AMU)
        args = dict(potentials=(StillingerWeber.from_file(si_potential, element='Si'),))
    elif family == 'salt':
        spacing = (4*sum(p['mass_amu'])/(.602214076*p['initial_density_g_cm3']))**(1/3)
        basis = FCC+tuple(((u+.5) % 1, v, w) for u, v, w in FCC)
        x = lattice(side, spacing, basis)
        types = np.array([1 if i % 8 < 4 else 2 for i in range(len(x))])
        mass = np.where(types == 1, p['mass_amu'][0], p['mass_amu'][1])*AMU
        born = RadialMixture(tuple((i, j, BornMayerHuggins(A, p['rho_A'], sigma, C, D,
            p['cutoff_A'], cutoff_mode=p['born_shift'])) for i, j, A, sigma, C, D in p['born_pairs']))
        electro = PPPM(cutoff=p['cutoff_A'], alpha=p['alpha_per_A'],
            mesh=(side*p['mesh_per_side'],)*3, order=p['order'], dielectric=1/COULOMB)
        args = dict(types=types, charges=np.where(types == 1, 1., -1.), potentials=(born, electro))
    elif family == 'polymer':
        spacing = p['density']**(-1/3)
        x, accepted = shuffled_chains(side, rng, p['tail_swap_attempts_per_chain'])
        x *= spacing
        x += rng.uniform(-p['initial_jitter_sigma'], p['initial_jitter_sigma'], x.shape)
        bonds = tuple((i, i+1) for i in range(len(x)) if i % 8 != 7)
        special = SpecialBonds(bonds, lj=(0., 1., 1.))
        mass = np.ones(len(x)); extra['accepted_tail_swaps'] = accepted
        args = dict(model=LennardJones(1., 1., 2**(1/6), skin=.3, special_bonds=special),
                    potentials=(FENEBonds(bonds),))
    elif family == 'water':
        spacing = (18.0154/(.602214076*p['density_g_cm3']))**(1/3)
        shape = np.array([[0., 0., 0.], [1., 0., 0.], [-1/3, np.sqrt(8)/3, 0.]])
        rows = []
        for center in product(range(side), repeat=3):
            q, r = np.linalg.qr(rng.normal(size=(3, 3)))
            q *= np.sign(np.diag(r))[None, :]  # Haar orthogonal orientation.
            rows.extend(shape@q+(np.array(center)+.5)*spacing)
        x = np.array(rows); mass = np.tile([15.9994, 1.008, 1.008], len(x)//3)*AMU
        bonds = tuple((i, i+j) for i in range(0, len(x), 3) for j in (1, 2))
        special = SpecialBonds(bonds, lj=(0.,)*3, coul=(0.,)*3)
        cutoff = p['cutoff_A'] if variant == 'base' else p['cutoff_controls']['cutoff_A']
        lj = LennardJonesMixture(((1, 1, .1553*.0433641153, 3.166, cutoff),
            (1, 2, 0., 1., cutoff), (2, 2, 0., 1., cutoff)), skin=.3, special_bonds=special)
        electro = PPPM(cutoff=cutoff, alpha=p['alpha_per_A'], mesh=(side*p['mesh_per_side'],)*3,
            order=p['order'], dielectric=1/COULOMB, special_bonds=special)
        rigid = Rattle(tuple((i, i+j, 1.) for i in range(0, len(x), 3) for j in (1, 2))+
            tuple((i+1, i+2, np.sqrt(8/3)) for i in range(0, len(x), 3)), tolerance=1e-10)
        args = dict(model=lj, potentials=(electro,), constraints=rigid,
            types=np.tile([1, 2, 2], len(x)//3), charges=np.tile([-.8476, .4238, .4238], len(x)//3))
    else:
        raise ValueError('Unknown material family')
    box = np.full(3, spacing*side)
    thermal = target*(1. if family == 'polymer' else KB)
    v = scale_velocities(x, mass, thermal, rng, args.get('constraints'), box, p['dt'])
    args.update(positions=x, velocities=v, box=box, masses=mass, dt=p['dt'], pressure=True)
    if p['ensemble'] == 'NPT':
        args['npt'] = IsotropicNPT(thermal, p['pressure_bar']/1.6021765e6,
            p['tdamp'], p['pdamp'], tchain=3, pchain=3, extra_dof=3)
    else:
        args['nvt'] = NoseHoover(thermal, p['tdamp'], extra_dof=3)
    extra.update(spacing=spacing, variant=variant)
    return args, extra


def tetrahedral_order(x, box):
    delta = x[None, :]-x[:, None]
    delta -= box*np.rint(delta/box)
    distance2 = np.sum(delta*delta, axis=2)
    np.fill_diagonal(distance2, np.inf)
    order = np.argsort(distance2, axis=1)[:, :4]
    vectors = np.take_along_axis(delta, order[:, :, None], axis=1)
    directions = vectors/np.linalg.norm(vectors, axis=2)[:, :, None]
    total = sum((np.sum(directions[:, i]*directions[:, j], axis=1)+1/3)**2
                for i, j in combinations(range(4), 2))
    return float(np.mean(1-3/8*total)), float(np.mean(np.sum(distance2 < 9., axis=1)))


def salt_observations(x, box, types, side):
    delta = x[types == 1, None]-x[None, types == 2]
    delta -= box*np.rint(delta/box)
    coordination = float(np.mean(np.sum(np.sum(delta*delta, axis=2) < 3.8**2, axis=1)))
    order = float(np.mean(abs(np.exp(4j*np.pi*side*x/box).mean(axis=0))**2))
    return dict(unlike_coordination=coordination, crystal_order=order)


def observations(frame, family, side):
    box = np.asarray(frame.settings.box); mass = frame.settings.masses
    count = len(frame.positions); volume = float(np.prod(box))
    scale = 1. if family == 'polymer' else KB
    values = dict(temperature=2*frame.kinetic_energy/(3*count-frame.removed_dof)/scale,
        potential_per_particle=frame.potential_energy/count, pressure=frame.pressure_tensor.scalar,
        volume=volume)
    if family == 'polymer':
        values['number_density_reduced'] = count/volume
    else:
        values['density_g_cm3'] = float(np.sum(mass)/AMU/(volume*.602214076))
    if family == 'argon':
        p = json.loads(PROTOCOL.read_text())['argon']; eps = p['epsilon_over_kB_K']*KB
        values.update(pressure_reduced=values['pressure']*p['sigma_A']**3/eps,
                      energy_reduced=values['potential_per_particle']/eps)
    elif family == 'silicon':
        q, cn = tetrahedral_order(frame.positions, box)
        values.update(lattice_A=volume**(1/3)/side, tetrahedral_order=q, coordination=cn)
    elif family == 'salt':
        values.update(salt_observations(frame.positions, box, frame.types, side))
    elif family == 'polymer':
        values.update(polymer_observations(frame.positions, box))
    else:
        values.update(water_observations(frame.positions, box))
    return values


def name_of(family, side, target, seed, variant='base'):
    return f'{family}-s{side}-T{target:g}-r{seed}-{variant}'


def cutoffs(args):
    terms = list(args.get('potentials', ()))
    if args.get('model') is not None:
        terms.append(args['model'])
    return max(getattr(t, 'cutoff', 0.) for t in terms)


def collect(job):
    family, side, target, seed, variant, out, si_potential = job
    p = json.loads(PROTOCOL.read_text())[family]
    folder = Path(out)/name_of(family, side, target, seed, variant)
    if (folder/'summary.json').exists():
        note = json.loads((folder/'summary.json').read_text())
        if note['protocol_sha256'] != digest(PROTOCOL):
            raise ValueError('Existing protocol differs')
        for filename, sha in note['artifacts'].items():
            if digest(folder/filename) != sha:
                raise ValueError('Existing artifact changed: '+str(folder/filename))
        return dict(case=folder.name, reused=True)
    folder.mkdir(parents=True, exist_ok=False)
    args, metadata = build_system(family, side, target, seed, variant, si_potential)
    write_json(folder/'started.json', dict(protocol_sha256=digest(PROTOCOL),
        program_sha256=digest(__file__), python=platform.python_version(), numpy=np.__version__))
    started = perf_counter(); cutoff = cutoffs(args)
    if 'hot_time' in p:
        hot = dict(args); hot.pop('npt', None)
        hot['nvt'] = NoseHoover(KB*p['hot_temperature'], p['tdamp'], extra_dof=3)
        hot['velocities'] = args['velocities']*np.sqrt(p['hot_temperature']/target)
        with (folder/'preparation.csv').open('w', newline='') as stream:
            writer = None
            for frame in periodic_md(**hot, steps=round(p['hot_time']/p['dt'])):
                if frame.step % 50:
                    continue
                values = dict(step=frame.step, **observations(frame, family, side))
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(values), lineterminator='\n'); writer.writeheader()
                writer.writerow(values)
        if family == 'salt' and values['crystal_order'] >= json.loads(PROTOCOL.read_text())['checks']['salt_hot_order_max']:
            raise ValueError('Registered hot preparation did not disorder the NaCl lattice')
        args['positions'] = frame.positions.copy()
        v = frame.velocities.copy(); v -= np.average(v, axis=0, weights=args['masses'])
        v *= np.sqrt((3*len(v)-3)*KB*target/np.sum(args['masses'][:, None]*v*v))
        args['velocities'] = v
    steps = round(p['end']/p['dt']); stride = round(p['sample']/p['dt'])
    movie_steps = sorted(set(np.linspace(0, steps, 161).round().astype(int).tolist()))
    movie_steps = set(movie_steps)
    rdf_edges = np.linspace(0, json.loads(PROTOCOL.read_text())['sampling']['rdf_max'][family], 101)
    rdf_sum = np.zeros((100, 3 if family == 'salt' else 1)); rdf_count = 0
    rows, coordinates, recorded_steps = [], [], []
    reference_x = reference_box = None
    is_npt = p['ensemble'] == 'NPT'
    dump = gzip.open(folder/'configurations.dump.gz', 'wt', compresslevel=1) if is_npt else None
    try:
        with (folder/'scalars.csv').open('w', newline='') as stream:
            writer = None
            for frame in periodic_md(**args, steps=steps):
                box = np.asarray(frame.settings.box)
                if min(box) <= 2*cutoff:
                    raise ValueError('Cell is shorter than twice the interaction cutoff')
                if frame.step in movie_steps:
                    if dump is not None:
                        write_dump_frame(dump, frame, frame.forces, box)
                    else:
                        coordinates.append(frame.positions.copy())
                    recorded_steps.append(frame.step)
                if frame.step % stride:
                    continue
                values = dict(step=frame.step, time=frame.step*p['dt'], **observations(frame, family, side))
                x = frame.positions[::3] if family == 'water' else frame.positions
                if frame.step == round(p['warm']/p['dt']):
                    reference_x = x.copy(); reference_box = box.copy()
                values['msd'] = 0. if reference_x is None else float(np.mean(np.sum((x-reference_x*box/reference_box)**2, axis=1)))
                if p['warm'] <= values['time'] < p['end']:
                    if rdf_edges[-1] >= min(box)/2:
                        raise ValueError('RDF range extends beyond half the cell')
                    volume = float(np.prod(box))
                    if family == 'salt':
                        first, second = frame.positions[frame.types == 1], frame.positions[frame.types == 2]
                        for col, selected in ((0, first), (2, second)):
                            rdf_sum[:, col] += pair_histogram(selected, box, rdf_edges)/rdf_normalization(len(selected), volume, rdf_edges)
                        d = first[:, None]-second[None, :]; d -= box*np.rint(d/box)
                        counts = np.histogram(np.linalg.norm(d, axis=2), bins=rdf_edges)[0]
                        shells = 4*np.pi/3*np.diff(rdf_edges**3)
                        rdf_sum[:, 1] += counts/(len(first)*len(second)/volume*shells)
                    else:
                        rdf_sum[:, 0] += pair_histogram(x, box, rdf_edges)/rdf_normalization(len(x), volume, rdf_edges)
                    rdf_count += 1
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(values), lineterminator='\n'); writer.writeheader()
                writer.writerow(values); rows.append(values)
        save_checkpoint(folder/'final-checkpoint.npz', frame)
    finally:
        if dump is not None:
            dump.close()
    if not is_npt:
        np.savez_compressed(folder/'configurations.npz', positions=np.array(coordinates),
            steps=np.array(recorded_steps), lengths=args['box'], elapsed_ps=np.array(recorded_steps)*p['dt'],
            types=args.get('types', np.ones(len(frame.positions), dtype=int)))
    rdf = np.column_stack(((rdf_edges[:-1]+rdf_edges[1:])/2, rdf_sum/rdf_count))
    np.savetxt(folder/'rdf.csv', rdf, delimiter=',', header='r,g11,g12,g22' if family == 'salt' else 'r,g', comments='')
    primary = [r for r in rows if p['warm'] <= r['time'] < p['end']]
    midpoint = (p['warm']+p['end'])/2
    keys = [k for k in rows[0] if k not in ('step', 'time')]
    files = ['scalars.csv', 'rdf.csv', 'final-checkpoint.npz', 'configurations.dump.gz' if is_npt else 'configurations.npz']
    if 'hot_time' in p:
        files.append('preparation.csv')
    note = dict(case=folder.name, family=family, side=side, target=target, seed=seed, variant=variant,
        particles=len(frame.positions), dt=p['dt'], time_unit=p['time_unit'], ensemble=p['ensemble'],
        protocol_sha256=digest(PROTOCOL), program_sha256=digest(__file__), preparation=metadata,
        sample_rows=len(primary), elapsed_seconds=perf_counter()-started,
        means={k:float(np.mean([r[k] for r in primary])) for k in keys},
        late_minus_early={k:float(np.mean([r[k] for r in primary if r['time'] >= midpoint])-
                                np.mean([r[k] for r in primary if r['time'] < midpoint])) for k in keys},
        end_msd=rows[-1]['msd'], max_rigid_error=max(r.get('rigid_error', 0.) for r in rows),
        artifacts={name:digest(folder/name) for name in files})
    write_json(folder/'summary.json', note)
    return dict(case=folder.name, seconds=note['elapsed_seconds'], temperature=note['means']['temperature'])


def jobs_for(out, si_potential):
    protocol = json.loads(PROTOCOL.read_text()); jobs = []
    for family in FAMILIES:
        p = protocol[family]
        for side, target, seed in product(p['sides'], p['temperatures'], protocol['seeds']):
            jobs.append((family, side, target, seed, 'base', str(out), si_potential))
    for variant, field in (('longcut', 'cutoff_controls'), ('larger', 'larger_control')):
        p = protocol['water'][field]
        for target, seed in product(p['temperatures'], protocol['seeds']):
            jobs.append(('water', p['side'], target, seed, variant, str(out), si_potential))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--si-potential', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--family', choices=('all',)+FAMILIES, default='all')
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    registration = args.out/'protocol.json'
    if registration.exists() and digest(registration) != digest(PROTOCOL):
        raise ValueError('Registered protocol changed')
    if not registration.exists():
        registration.write_bytes(PROTOCOL.read_bytes())
    jobs = [j for j in jobs_for(args.out.resolve(), str(args.si_potential.resolve())) if args.family in ('all', j[0])]
    identity = args.out/'environment.json'
    if not identity.exists():
        write_json(identity, dict(base_git_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
            python=platform.python_version(), numpy=np.__version__, platform=platform.platform(), workers=args.workers,
            protocol_sha256=digest(PROTOCOL), reference_sha256=digest(ROOT/'benchmarks/materials-campaign-references.json'),
            programs={str(path.relative_to(ROOT)):digest(path) for path in (Path(__file__), ROOT/'benchmarks/system_studies.py')},
            native_modules={str(path.relative_to(ROOT)):digest(path) for path in sorted((ROOT/'matterweave').glob('*.py'))},
            cases=[dict(zip(('family', 'side', 'target', 'seed', 'variant'), job[:5])) for job in jobs]))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(collect, job):job for job in jobs}
        failures = []
        for future in as_completed(futures):
            try:
                print(json.dumps(future.result()), flush=True)
            except Exception as error:
                job = futures[future]; failure = dict(case=name_of(*job[:5]), error=repr(error))
                failures.append(failure); write_json(args.out/(failure['case']+'.failed.json'), failure)
                print(json.dumps(failure), flush=True)
        if failures:
            raise RuntimeError(f'{len(failures)} failed cases retained; see failure records')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Matched source, analytic and numerical controls for the fresh campaign."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from matterweave import Cell, IsotropicNPT, PPPM, State, evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart
from benchmarks.native_physics import reference
from benchmarks.materials_campaign import (FAMILIES, PROTOCOL, build_system, name_of)
from benchmarks.system_studies import AMU, COULOMB, KB, digest, write_json


def final_arguments(path):
    f = next(restart(path, steps=0, pressure=True)); s = f.settings
    return f, dict(positions=f.positions, velocities=f.velocities, box=s.box, masses=s.masses,
        types=f.types, charges=f.charges, model=s.model, potentials=s.potentials,
        constraints=s.constraints, dt=s.dt, pressure=True)


def point(args, positions=None):
    options = dict(args); options.pop('npt', None); options.pop('nvt', None)
    options.pop('constraints', None)
    if positions is not None:
        options['positions'] = positions
    return next(periodic_md(**options, steps=0))


def gradient_error(args):
    f = point(args); errors = []
    for atom, axis in ((0, 0), (1, 1), (10, 2)):
        values = []
        for sign in (-1, 1):
            x = np.array(args['positions'], copy=True); x[atom, axis] += sign*1e-5
            values.append(point(args, x).potential_energy)
        errors.append(abs(f.forces[atom, axis]+(values[1]-values[0])/2e-5))
    return float(max(errors))


def source_commands(family, args, si_potential):
    topology = {}; special = 'special_bonds lj/coul 1 1 1'
    if family == 'argon':
        m = args['model']
        commands = [f'pair_style lj/smooth/linear {m.cutoff:.17g}',
                    f'pair_coeff * * {m.epsilon:.17g} {m.sigma:.17g}']
    elif family == 'silicon':
        commands = ['pair_style sw', f'pair_coeff * * {si_potential} Si']
    elif family == 'polymer':
        m = args['model']; term = args['potentials'][0]
        topology['bonds'] = [(*b, 1) for b in term.bonds]
        commands = [f'pair_style lj/cut {m.cutoff:.17g}', 'pair_coeff * * 1 1',
            'pair_modify shift yes', 'bond_style fene', 'bond_coeff 1 30 1.5 1 1']
        special = 'special_bonds fene'
    elif family == 'salt':
        mixture, electro = args['potentials']
        commands = [f'pair_style born/coul/long {mixture.cutoff:.17g} {electro.cutoff:.17g}']
        for i, j, term in mixture.pairs:
            commands.append('pair_coeff '+f'{i} {j} '+
                ' '.join(format(v, '.17g') for v in (term.amplitude, term.rho, term.sigma,
                                                    term.dispersion, term.repulsion)))
        commands += ['pair_modify shift yes table 0']
    else:
        m = args['model']; electro = args['potentials'][0]
        topology['bonds'] = [(*b, 1) for b in m.special_bonds.bonds]
        commands = [f'pair_style lj/cut/coul/long {m.cutoff:.17g} {electro.cutoff:.17g}',
            'bond_style harmonic', 'bond_coeff 1 0 1', 'pair_modify shift yes table 0']
        for i, j, eps, sigma, _ in m.coefficients:
            commands.append(f'pair_coeff {i} {j} {eps:.17g} {sigma:.17g}')
        special = 'special_bonds lj/coul 0 0 0'
    if family in ('salt', 'water'):
        commands += ['kspace_style pppm 1e-10',
            'kspace_modify gewald '+str(electro.alpha)+' mesh '+
            ' '.join(map(str, electro.mesh))+f' order {electro.order} diff ad']
    return topology, commands, special


def compare(family, side, args, lmp, si_potential, folder, npt=False):
    folder.mkdir(parents=True, exist_ok=False)
    p = json.loads(PROTOCOL.read_text())[family]
    count = len(args['positions']); units = 'lj' if family == 'polymer' else 'metal'
    state = State(range(count), args['masses'] if units == 'lj' else args['masses']/AMU,
        args['positions'], args['velocities'], Cell(args['box']),
        types=args.get('types'), charges=args.get('charges'))
    topology, commands, special = source_commands(family, args, si_potential)
    fixes = []; native = dict(args)
    steps = 0 if family == 'water' else 20
    if npt:
        steps = 10
        target = p['temperatures'][0]
        native['npt'] = IsotropicNPT(KB*target, p['pressure_bar']/1.6021765e6,
            p['tdamp'], p['pdamp'], tchain=3, pchain=3, extra_dof=3)
        fixes = ['unfix integrate',
            f'fix bath all npt temp {target:.17g} {target:.17g} {p["tdamp"]:.17g} '+
            f'iso {p["pressure_bar"]:.17g} {p["pressure_bar"]:.17g} {p["pdamp"]:.17g} '+
            'tchain 3 pchain 3 fixedpoint 0 0 0 flip no', 'fix_modify bath temp full',
            'fix_modify bath press tensor']
    if family == 'water':
        native.pop('constraints')  # Atomic forces before rigid projection.
    thermo, snapshots, boxes = reference(folder, str(lmp), state, topology, commands,
        args['dt'], steps, units=units, special=special, fixes=fixes,
        extra_dof=3, record_boxes=True, independent_thermo=True)
    errors = np.zeros(7)
    for f, row, atoms, box in zip(periodic_md(**native, steps=steps), thermo, snapshots, boxes):
        factor = 1. if units == 'lj' else 1.6021765e6
        errors = np.maximum(errors, [np.max(abs(f.positions-atoms[:, 1:4])),
            np.max(abs(f.velocities-atoms[:, 4:7])), np.max(abs(f.forces-atoms[:, 7:10])),
            abs(f.potential_energy-row[1])/count, abs(f.kinetic_energy-row[2])/count,
            np.max(abs(f.settings.box-box)), np.max(abs(np.array(f.pressure_tensor)-row[5:11]/factor))])
    limits = json.loads(PROTOCOL.read_text())['checks']
    force_limit = limits['source_force_polymer'] if units == 'lj' else limits['source_force_physical']
    energy_limit = 1e-8 if units == 'lj' else limits['source_energy_per_particle_eV']
    return dict(family=family, side=side, ensemble='NPT' if npt else 'NVE', source_frames=steps+1,
        max_position=float(errors[0]), max_velocity=float(errors[1]), max_force=float(errors[2]),
        max_energy_per_particle=float(errors[3]), max_kinetic_per_particle=float(errors[4]),
        max_cell=float(errors[5]), max_pressure_tensor=float(errors[6]),
        force_limit=force_limit, energy_limit_per_particle=energy_limit,
        passed=bool(errors[2] < force_limit and errors[3] < energy_limit),
        input_sha256=digest(folder/'in.run'), data_sha256=digest(folder/'system.data'))


def nve(args, f, family, side, out):
    p = json.loads(PROTOCOL.read_text())[family]; result = []
    limit = json.loads(PROTOCOL.read_text())['checks']['nve_excursion_over_kinetic']
    limit = limit.get(family, limit['default'])
    for half in (False, True):
        options = dict(args); options['dt'] = p['dt']/(2 if half else 1)
        duration = 2. if family == 'polymer' else .2
        rows = [(v.step*options['dt'], v.potential_energy+v.kinetic_energy)
                for v in periodic_md(**options, steps=round(duration/options['dt']))]
        energy = np.array(rows)[:, 1]
        excursion = float(np.max(abs(energy-energy[0]))/f.kinetic_energy)
        path = out/f'{family}-s{side}-dt{2 if half else 1}.csv'
        np.savetxt(path, rows, delimiter=',', header='time,total_energy', comments='')
        result.append(dict(dt=options['dt'], max_excursion_over_initial_kinetic=excursion,
            final_change_over_initial_kinetic=float((energy[-1]-energy[0])/f.kinetic_energy),
            limit=limit, passed=bool(excursion < limit), trace=path.name, trace_sha256=digest(path)))
    return result


def mesh(args, family):
    terms = list(args['potentials']); index = next(i for i, p in enumerate(terms) if isinstance(p, PPPM))
    original = terms[index]; first = point(args)
    terms[index] = replace(original, mesh=tuple(2*n for n in original.mesh))
    second = point(dict(args, potentials=tuple(terms)))
    divisor = len(first.positions)//3 if family == 'water' else len(first.positions)
    return dict(coarse=list(original.mesh), fine=list(terms[index].mesh),
        energy_change_per_entity=float((second.potential_energy-first.potential_energy)/divisor),
        max_force_change=float(np.max(abs(second.forces-first.forces))))


def equation_of_state(family, si_potential, out):
    side, lo, hi, entities = (2, 5.38, 5.48, 8) if family == 'silicon' else (4, 5.50, 5.74, 8)
    args, metadata = build_system(family, side, 295.65 if family == 'silicon' else 1083.,
                                  202612071, si_potential=si_potential)
    rows = []
    for a in np.linspace(lo, hi, 13):
        scale = a/metadata['spacing']
        options = dict(args, positions=args['positions']*scale, box=np.full(3, side*a),
                       velocities=np.zeros_like(args['positions']))
        f = point(options)
        rows.append((a, a**3/entities, f.potential_energy/len(f.positions)))
    poly = np.polynomial.Polynomial.fit([r[1] for r in rows], [r[2] for r in rows], 3).convert()
    np.savetxt(out/(family+'-eos.csv'), rows, delimiter=',', comments='',
               header='lattice_A,volume_A3_per_particle,energy_eV_per_particle')
    roots = [r.real for r in poly.deriv().roots() if abs(r.imag) < 1e-10 and
             rows[0][1] < r.real < rows[-1][1] and poly.deriv(2)(r.real) > 0]
    if len(roots) != 1:
        raise ValueError('No unique energy-volume minimum within the fixed scan')
    v = roots[0]
    return dict(lattice_A=float((entities*v)**(1/3)), energy_per_particle=float(poly(v)),
        bulk_modulus_GPa=float(v*poly.deriv(2)(v)*160.2176634),
        max_fit_residual=float(max(abs(poly(r[1])-r[2]) for r in rows)),
        interpretation='Classical zero-temperature model fit; not the finite-temperature experimental lattice or atomization energy.')


def madelung():
    args, meta = build_system('salt', 4, 1083., 202612071)
    a = 5.64
    args.update(positions=args['positions']*a/meta['spacing'], box=(4*a,)*3,
                velocities=np.zeros_like(args['positions']),
                potentials=(PPPM(cutoff=9., alpha=.6, mesh=(48,)*3, order=6, dielectric=1/COULOMB),))
    f = point(args); actual = f.potential_energy/(len(f.positions)/2)
    constant = 1.747564594633182
    analytic = -constant*COULOMB/(a/2)
    return dict(madelung_constant=constant, lattice_A=a, native_energy_per_ion_pair=actual,
                analytic_energy_per_ion_pair=analytic, absolute_error=abs(actual-analytic))


def lj_analytic():
    args, _ = build_system('argon', 3, 89.85, 202612071)
    m = args['model']; r = 1.3*m.sigma; rc = m.cutoff
    def bare(r):
        s = m.sigma/r
        return 4*m.epsilon*(s**12-s**6), 24*m.epsilon/r*(2*s**12-s**6)
    energy, force = bare(r); edge, edge_force = bare(rc)
    expected = energy-edge+(r-rc)*edge_force
    state = State((0, 1), (1., 1.), ((0., 0., 0.), (r, 0., 0.)), ((0.,)*3,)*2, Cell((6*m.sigma,)*3))
    actual = evaluate(state, [m])
    return dict(distance_A=r, analytic_energy=expected, native_energy=actual.energy,
        energy_error=abs(actual.energy-expected), force_error=abs(actual.forces[0][0]+force-edge_force))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--si-potential', type=Path, required=True)
    parser.add_argument('--lmp', type=Path, required=True)
    parser.add_argument('--family', choices=('all',)+FAMILIES, default='all')
    parser.add_argument('--static-only', action='store_true')
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    p = json.loads(PROTOCOL.read_text())
    if args.static_only:
        report = dict(protocol_sha256=digest(PROTOCOL), program_sha256=digest(__file__),
            silicon_eos=equation_of_state('silicon', args.si_potential.resolve(), args.out),
            salt_eos=equation_of_state('salt', args.si_potential.resolve(), args.out),
            madelung=madelung(), lj_analytic=lj_analytic())
        report['passed'] = bool(report['madelung']['absolute_error'] < 1e-4 and
            report['lj_analytic']['energy_error'] < 1e-12 and report['lj_analytic']['force_error'] < 1e-12)
        write_json(args.out/'static.json', report); print(json.dumps(report), flush=True); return
    for family in FAMILIES:
        if args.family not in ('all', family):
            continue
        saved = args.out/(family+'.json')
        if saved.exists():
            report = json.loads(saved.read_text())
            if report['protocol_sha256'] != digest(PROTOCOL) or report['program_sha256'] != digest(__file__):
                raise ValueError('Saved numerical controls use a different program or protocol')
            for record in report['matched']:
                folder = args.out/f'{family}-s{record["side"]}-{record["ensemble"].lower()}'
                if digest(folder/'in.run') != record['input_sha256'] or digest(folder/'system.data') != record['data_sha256']:
                    raise ValueError('Saved source input changed')
            for record in report['numerical']:
                for branch in record['nve']:
                    if digest(args.out/branch['trace']) != branch['trace_sha256']:
                        raise ValueError('Saved NVE trace changed')
            print(family, 'reused verified controls:', report['passed'], flush=True)
            continue
        report = dict(family=family, protocol_sha256=digest(PROTOCOL), program_sha256=digest(__file__),
            lammps_sha256=digest(args.lmp), matched=[], numerical=[])
        for side in p[family]['sides']:
            source = args.production/name_of(family, side, p[family]['temperatures'][0], p['seeds'][0])/'final-checkpoint.npz'
            f, options = final_arguments(source)
            report['matched'].append(compare(family, side, options, args.lmp.resolve(), args.si_potential.resolve(),
                args.out/f'{family}-s{side}-nve'))
            if family in ('salt', 'silicon'):
                report['matched'].append(compare(family, side, options, args.lmp.resolve(), args.si_potential.resolve(),
                    args.out/f'{family}-s{side}-npt', npt=True))
            numeric = dict(side=side, source_sha256=digest(source), gradient_error=gradient_error(options),
                           nve=nve(options, f, family, side, args.out))
            if family in ('water', 'salt'):
                numeric['mesh'] = mesh(options, family)
            report['numerical'].append(numeric)
        checks = [r['passed'] for r in report['matched']]
        checks += [r['gradient_error'] < p['checks']['gradient_error'] for r in report['numerical']]
        checks += [c['passed'] for r in report['numerical'] for c in r['nve']]
        report['passed'] = bool(all(checks))
        write_json(args.out/(family+'.json'), report)
        print(family, 'numerical checks:', report['passed'], flush=True)


if __name__ == '__main__':
    main()

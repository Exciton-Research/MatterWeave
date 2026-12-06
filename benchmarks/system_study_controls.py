#!/usr/bin/env python3
"""Independent source and numerical controls for the fixed system expansion."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from matterweave import Cell, FENEBonds, State, evaluate
from matterweave.array_md import periodic_md
from matterweave.checkpoint import restart
from benchmarks.native_physics import reference
from benchmarks.system_studies import (AMU, PROTOCOL, build_system, case_name,
    digest, write_json)


def point(args, positions=None):
    options = dict(args)
    # Independent atomic derivatives of the potential, before rigid projection.
    options.pop('constraints', None)
    options.pop('nvt', None)
    if positions is not None:
        options['positions'] = positions
    return next(periodic_md(**options, steps=0))


def gradient(args):
    frame = point(args)
    errors = []
    for atom, axis in ((0, 0), (1, 1), (10, 2)):
        energies = []
        for sign in (-1, 1):
            x = np.array(args['positions'], copy=True)
            x[atom, axis] += sign*1e-5
            energies.append(point(args, x).potential_energy)
        errors.append(abs(frame.forces[atom, axis]+(energies[1]-energies[0])/2e-5))
    return float(max(errors))


def matched(family, side, args, lmp, folder):
    folder.mkdir(parents=True, exist_ok=False)
    count = len(args['positions'])
    state = State(range(count), args['masses'] if family == 'polymer' else args['masses']/AMU,
        args['positions'], args['velocities'], Cell(args['box']),
        types=args.get('types'), charges=args.get('charges'))
    topology = {}
    special = 'special_bonds lj/coul 1 1 1'
    if family == 'aluminium':
        commands = ['pair_style eam/fs', f'pair_coeff * * {AL_POTENTIAL} Al']
    elif family == 'polymer':
        topology['bonds'] = [(*bond, 1) for bond in args['potentials'][0].bonds]
        commands = [f'pair_style lj/cut {2**(1/6):.17g}', 'pair_coeff * * 1 1',
            'pair_modify shift yes', 'bond_style fene', 'bond_coeff 1 30 1.5 1 1']
        special = 'special_bonds fene'
    else:
        electro = args['potentials'][0]
        topology['bonds'] = [(*bond, 1) for bond in args['model'].special_bonds.bonds]
        commands = [f'pair_style lj/cut/coul/long {electro.cutoff} {electro.cutoff}',
            f'pair_coeff 1 1 {.1553*.0433641153:.17g} 3.166', 'pair_coeff 1 2 0 1',
            'pair_coeff 2 2 0 1', 'pair_modify shift yes table 0',
            'bond_style harmonic', 'bond_coeff 1 0 1', 'kspace_style pppm 1e-8',
            f'kspace_modify gewald {electro.alpha} mesh '+
            ' '.join(map(str, electro.mesh))+f' order {electro.order} diff ad']
        special = 'special_bonds lj/coul 0 0 0'
    steps = 0 if family == 'water' else 20
    thermo, snapshots = reference(folder, str(lmp), state, topology, commands,
        args['dt'], steps, units='lj' if family == 'polymer' else 'metal', special=special)
    options = dict(args); options.pop('nvt', None)
    if family == 'water':
        options.pop('constraints')
    errors = np.zeros(5)
    for frame, row, atoms in zip(periodic_md(**options, steps=steps), thermo, snapshots):
        errors = np.maximum(errors, [np.max(abs(frame.positions-atoms[:, 1:4])),
            np.max(abs(frame.velocities-atoms[:, 4:7])), np.max(abs(frame.forces-atoms[:, 7:10])),
            abs(frame.potential_energy-row[1]), abs(frame.kinetic_energy-row[2])])
    protocol = json.loads(PROTOCOL.read_text())['numerical_checks']
    divisor = count//3 if family == 'water' else count
    force_limit = protocol['water_static_lammps_max_force_eV_per_A'] if family == 'water' else protocol['al_poly_lammps_max_force']
    energy_limit = protocol['water_static_lammps_energy_eV_per_molecule'] if family == 'water' else 1e-8
    return dict(family=family, side=side, frames=steps+1,
        max_position=float(errors[0]), max_velocity=float(errors[1]), max_force=float(errors[2]),
        max_total_potential_energy_error=float(errors[3]), energy_error_per_entity=float(errors[3]/divisor),
        max_kinetic_energy_error=float(errors[4]), force_limit=force_limit,
        energy_limit_per_entity=energy_limit,
        passed=bool(errors[2] < force_limit and errors[3]/divisor < energy_limit),
        input_sha256=digest(folder/'in.run'), data_sha256=digest(folder/'system.data'),
        atomic_energy_derivative_error=gradient(args))


def equation_of_state(al_potential, out):
    p = json.loads(PROTOCOL.read_text())['aluminium']
    args = build_system('aluminium', 4, 300, 202612061, al_potential)
    rows = []
    for lattice in np.linspace(p['lattice_A']-.06, p['lattice_A']+.06, 13):
        scaled = dict(args, positions=args['positions']*lattice/p['lattice_A'], box=(4*lattice,)*3,
                      velocities=np.zeros_like(args['velocities']))
        frame = point(scaled)
        rows.append((lattice, lattice**3/4, frame.potential_energy/len(frame.positions)))
    polynomial = np.polynomial.Polynomial.fit([r[1] for r in rows], [r[2] for r in rows], 3).convert()
    minima = [r.real for r in polynomial.deriv().roots() if abs(r.imag) < 1e-10 and
              rows[0][1] < r.real < rows[-1][1] and polynomial.deriv(2)(r.real) > 0]
    if len(minima) != 1:
        raise ValueError('EOS fit has no unique minimum inside its sampled volume range')
    volume = minima[0]
    np.savetxt(out/'aluminium-eos.csv', rows, delimiter=',', header='lattice_A,volume_A3_per_atom,energy_eV_per_atom', comments='')
    residual = max(abs(polynomial(r[1])-r[2]) for r in rows)
    return dict(lattice_A=float((4*volume)**(1/3)), energy_eV_per_atom=float(polynomial(volume)),
        bulk_modulus_GPa=float(volume*polynomial.deriv(2)(volume)*160.2176634),
        max_fit_energy_residual_eV_per_atom=float(residual), points=len(rows),
        source='Mendelev 2008 Al_mm.eam.fs; cubic E(v) fit over the fixed lattice interval',
        reference_lattice_A=4.0453, reference_energy_eV_per_atom=-3.4107,
        reference='NIST ipr1 FCC dynamic relaxation, rounded displayed values; model check, not experiment')


def fene_analytic():
    def force(r):
        return -30*r/(1-r*r/1.5**2)+24*(2/r**13-1/r**7)
    lo, hi = .9, 1.05
    for _ in range(70):
        mid = (lo+hi)/2
        if force(mid) > 0:
            lo = mid
        else:
            hi = mid
    r = (lo+hi)/2
    state = State((0, 1), (1., 1.), ((0., 0., 0.), (r, 0., 0.)), ((0.,)*3,)*2)
    result = evaluate(state, [FENEBonds(((0, 1),))])
    energy = -15*1.5**2*np.log(1-r*r/1.5**2)+4*(r**-12-r**-6)+1
    return dict(equilibrium_bond_length_sigma=r, analytic_force=force(r),
        native_max_force=float(np.max(abs(np.array(result.forces)))),
        analytic_energy=energy, native_energy=result.energy,
        energy_error=abs(energy-result.energy))


def nve_control(family, side, production, out):
    protocol = json.loads(PROTOCOL.read_text()); p = protocol[family]
    name = case_name(family, side, p['temperatures'][0], protocol['seeds'][0])
    source = production/name/'final-checkpoint.npz'
    final = next(restart(source, steps=0, pressure=True))
    settings = final.settings
    options = dict(positions=final.positions, velocities=final.velocities, box=settings.box,
        masses=settings.masses, types=final.types, charges=final.charges,
        model=settings.model, potentials=settings.potentials, constraints=settings.constraints)
    results = []
    for factor in (1, 2):
        dt = p['dt']/factor
        rows = []
        for frame in periodic_md(**options, dt=dt, steps=round(p['end']/20/dt)):
            rows.append((frame.step*dt, frame.potential_energy+frame.kinetic_energy))
        energy = np.array(rows)[:, 1]
        excursion = float(np.max(abs(energy-energy[0]))/final.kinetic_energy)
        np.savetxt(out/f'{name}-nve-dt{factor}.csv', rows, delimiter=',', header='time,total_energy', comments='')
        results.append(dict(dt=dt, steps=len(rows)-1, max_excursion_over_initial_kinetic=excursion,
            final_change_over_initial_kinetic=float((energy[-1]-energy[0])/final.kinetic_energy),
            passed=excursion < protocol['numerical_checks']['nve_max_energy_excursion_over_initial_kinetic']))
    return dict(family=family, side=side, source_checkpoint_sha256=digest(source), runs=results)


def mesh_control(side, production):
    protocol = json.loads(PROTOCOL.read_text()); p = protocol['water']
    name = case_name('water', side, p['temperatures'][0], protocol['seeds'][0])
    source = production/name/'final-checkpoint.npz'
    f = next(restart(source, steps=0, pressure=True)); s = f.settings
    args = dict(positions=f.positions, velocities=f.velocities, box=s.box, masses=s.masses,
                types=f.types, charges=f.charges, model=s.model, potentials=s.potentials)
    coarse = point(args)
    mesh = s.potentials[0].mesh
    args['potentials'] = (replace(s.potentials[0], mesh=tuple(2*n for n in mesh)),)
    fine = point(args)
    delta = abs(coarse.potential_energy-fine.potential_energy)/(len(f.positions)//3)
    force = float(np.max(abs(coarse.forces-fine.forces)))
    limits = protocol['numerical_checks']
    return dict(side=side, coarse_mesh=list(mesh), fine_mesh=[2*n for n in mesh],
        energy_error_eV_per_molecule=float(delta), max_force_error_eV_per_A=force,
        source_checkpoint_sha256=digest(source),
        passed=delta < limits['water_mesh_energy_eV_per_molecule'] and force < limits['water_mesh_max_force_eV_per_A'])


AL_POTENTIAL = None


def main():
    global AL_POTENTIAL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--production', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--lmp', type=Path, required=True)
    parser.add_argument('--al-potential', type=Path, required=True)
    parser.add_argument('--static-only', action='store_true')
    args = parser.parse_args()
    AL_POTENTIAL = args.al_potential.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text())
    if (args.out/'static.json').exists():
        report = json.loads((args.out/'static.json').read_text())
        if report['protocol_sha256'] != digest(PROTOCOL) or report['control_program_sha256'] != digest(__file__):
            raise ValueError('Saved static controls used a different program or protocol')
    else:
        report = dict(protocol_sha256=digest(PROTOCOL), control_program_sha256=digest(__file__),
            lammps_sha256=digest(args.lmp), potential_sha256=digest(AL_POTENTIAL), matched=[])
        for family in ('aluminium', 'polymer', 'water'):
            p = protocol[family]
            for side in p['sides']:
                initial = build_system(family, side, p['temperatures'][0], protocol['seeds'][0], AL_POTENTIAL)
                result = matched(family, side, initial, args.lmp.resolve(), args.out/f'{family}-s{side}')
                report['matched'].append(result); print(json.dumps(result), flush=True)
        report['aluminium_eos'] = equation_of_state(AL_POTENTIAL, args.out)
        report['fene_analytic'] = fene_analytic()
        write_json(args.out/'static.json', report)
    if args.static_only:
        return
    report['nve'] = [nve_control(family, side, args.production, args.out)
        for family in ('aluminium', 'polymer', 'water') for side in protocol[family]['sides']]
    report['water_mesh'] = [mesh_control(side, args.production) for side in protocol['water']['sides']]
    checks = [r['passed'] for r in report['matched']]+[r['passed'] for r in report['water_mesh']]
    checks += [r['passed'] for parent in report['nve'] for r in parent['runs']]
    checks += [r['atomic_energy_derivative_error'] < 2e-5 for r in report['matched']]
    checks += [report['fene_analytic']['energy_error'] < 1e-12,
               report['fene_analytic']['native_max_force'] < 1e-10]
    report['passed'] = bool(all(checks))
    write_json(args.out/'results.json', report)
    print('Numerical controls passed:', report['passed'], flush=True)


if __name__ == '__main__':
    main()

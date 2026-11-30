"""Hermite-force LJ, independent integrals, molecular work and continuation."""

from dataclasses import replace
from decimal import Decimal, localcontext
from itertools import product
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import (SmoothLennardJones, SmoothLennardJonesMixture, RadialMixture,
    PeriodicImages, State, Cell, SpecialBonds, evaluate, read_lammps_data,
    NoseHoover, IsotropicNPT, Langevin, LennardJones)
from matterweave.cell_basis import canonical_cell, rotate
from matterweave.native import potential_spec, potential_from_spec
from tests.test_mie import system
from tests.test_expanded_lj import write_data as write_expanded

try:
    import numpy as np
except ImportError:
    np = None


def model(rule='geometric', mode='none', override=False):
    rows = ((1, 1, .4, .9, 1.4, 2.8), (2, 2, .7, 1.1, 1.7, 3.2))
    return SmoothLennardJonesMixture((*rows, (1, 2, .3, 1., 1.5, 3.)) if override else rows,
                                    mix=rule, cutoff_mode=mode)


def write_data(path, p, *, diagonal=True):
    write_expanded(path, p, diagonal=diagonal)
    path.write_text(path.read_text().replace('# lj/expand', '# lj/smooth'))


def decimal_reference(p, radius):
    """Integrate source polynomial coefficients about the inner cutoff."""
    with localcontext() as ctx:
        ctx.prec = 100
        e, s, a, b, r = map(Decimal.from_float, map(float, (p.epsilon, p.sigma, p.inner, p.cutoff, radius)))
        sixth = (s/a)**6
        energy0 = 4*e*sixth*(sixth-1)
        f0 = 24*e*sixth*(2*sixth-1)/a
        g0 = 24*e*sixth*(7-26*sixth)/a**2
        d = b-a
        if not d:
            sixth = (s/r)**6
            return float(4*e*sixth*(sixth-1)), float(24*e*sixth*(2*sixth-1)/r)
        coefficients = (f0, g0, -(3*f0+2*g0*d)/d**2, (2*f0+g0*d)/d**3)
        edge = energy0-sum(c*d**(i+1)/Decimal(i+1) for i, c in enumerate(coefficients))
        if r < a:
            sixth = (s/r)**6
            energy, force = 4*e*sixth*(sixth-1), 24*e*sixth*(2*sixth-1)/r
        else:
            x = r-a
            energy = energy0-sum(c*x**(i+1)/Decimal(i+1) for i, c in enumerate(coefficients))
            force = sum(c if i == 0 else c*x**i for i, c in enumerate(coefficients))
        if p.cutoff_mode != 'none':energy -= edge
        return float(energy), float(force)


class SmoothPairPhysics(TestCase):
    def test_independent_decimal_polynomial_splice_and_cubic_cutoff_root(self):
        for p in (SmoothLennardJones(.4, .9, 1.4, 2.8), SmoothLennardJones(.7, 1.1, 1., 1.8),
                  SmoothLennardJones(.4, .9, 1.4, 1.400001), SmoothLennardJones(.4, .9, .9, 1.8)):
            for mode in ('none', 'energy_shift', 'force_shift'):
                p = replace(p, cutoff_mode=mode)
                for r in (.8*p.sigma, p.inner-1e-8, p.inner, p.inner+1e-8,
                          (p.inner+p.cutoff)/2, p.cutoff-1e-8, nextafter(p.cutoff, 0.)):
                    for a, b in zip(p.radial(r), decimal_reference(p, r)):
                        self.assertAlmostEqual(a, b, delta=5e-14*max(1., abs(b)))
                if mode != 'none':
                    r = nextafter(p.cutoff, 0.)
                    for a, b in zip(p.radial(r), decimal_reference(p, r)):
                        self.assertAlmostEqual(a/b, 1., delta=2e-13)
                    self.assertEqual(p.radial(p.cutoff), (0., 0.))
        p = SmoothLennardJones(cutoff_mode='energy_shift')
        h = 1e-6
        for r in (p.inner-.01, p.inner+.01, 2.1):
            self.assertAlmostEqual(p.radial(r)[1], -(p.radial(r+h)[0]-p.radial(r-h)[0])/(2*h), delta=2e-10)
        p = SmoothLennardJones(.4,.9,.9,1.8)
        self.assertEqual(p.radial(p.inner)[0], 0.)
        r = nextafter(p.inner, float('inf'))
        for a,b in zip(p.radial(r), decimal_reference(p,r)):
            self.assertAlmostEqual(a/b, 1., delta=2e-15)

    def test_equal_cutoffs_are_lj_and_shifted_force_extension(self):
        s = system()
        for mode in ('none', 'energy_shift', 'force_shift'):
            p = SmoothLennardJones(.4, .9, 2.8, 2.8, cutoff_mode=mode)
            expected = evaluate(s, (LennardJones(.4, .9, 2.8, cutoff_mode=mode if mode != 'none' else 'energy_shift'),), virial=True)
            actual = evaluate(s, (p,), virial=True)
            offset = 6*decimal_reference(p, 2.8)[0] if mode == 'none' else 0.
            self.assertAlmostEqual(actual.energy, expected.energy+offset, delta=1e-15)
            for rows in ((actual.forces, expected.forces), ((actual.virial,), (expected.virial,))):
                for a, b in zip(*rows):
                    for x, y in zip(a, b):self.assertAlmostEqual(x, y, delta=3e-15)
        for options in (dict(inner=0.), dict(inner=3.), dict(epsilon=-1.), dict(sigma=0.), dict(search='bad')):
            with self.assertRaises(ValueError):SmoothLennardJones(**options)
        self.assertEqual(SmoothLennardJones(0.).radial(0.), (0., 0.))
        with self.assertRaises(ValueError):SmoothLennardJones().radial(0.)
        # A finite core force must not require an unused, overflowing curvature.
        energy,force=SmoothLennardJones(1e150,1e-100,1.,2.).radial(1e-100)
        self.assertEqual(energy,0.)
        self.assertAlmostEqual(force/2.4e251,1.,delta=2e-16)

    def test_source_mixing_explicit_pairs_and_registry_composition(self):
        for rule in ('geometric', 'arithmetic', 'sixthpower'):
            p = model(rule, 'energy_shift')
            mixed = p._table._parameters[1, 2]
            distance = lambda a,b:(a*b)**.5 if rule == 'geometric' else (a+b)/2 if rule == 'arithmetic' else ((a**6+b**6)/2)**(1/6)
            epsilon = (.4*.7)**.5
            if rule == 'sixthpower':epsilon *= 2*.9**3*1.1**3/(.9**6+1.1**6)
            self.assertAlmostEqual(mixed.epsilon, epsilon, delta=3e-16)
            for field in ('sigma', 'inner', 'cutoff'):
                self.assertAlmostEqual(getattr(mixed, field), distance(getattr(p._table._parameters[1,1], field),
                    getattr(p._table._parameters[2,2], field)), delta=6e-16)
            self.assertEqual(model(rule, override=True)._table._parameters[1,2].epsilon, .3)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))), p)
            children = RadialMixture(tuple((a,b,potential_spec(child)) for a,b,child in p._table.pairs))
            self.assertEqual(evaluate(system(), (p,), virial=True), evaluate(system(), (children,), virial=True))
        for rows in ((), ((1,2,.4,1.,1.5,3.),), ((1,1,.4,1.,1.5,3.),)*2, ((1,1,.4,1.,3.,1.5),)):
            with self.assertRaises(ValueError):SmoothLennardJonesMixture(rows)

    def test_cartesian_and_nine_affine_molecular_and_self_image_work(self):
        s = replace(system(), cell=Cell((10.,)*3, (.4,-.3,.2)))
        special = SpecialBonds(((0,1),(1,2),(2,3)), lj=(.2,.4,.6))
        p = replace(model('sixthpower', 'energy_shift'), special_bonds=special)
        a = evaluate(s, (p,), virial=True); h = 1e-6
        indices = {(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for i, axis in product(range(4), range(3)):
            energies = []
            for sign in (-1, 1):
                x = [list(row) for row in s.positions]; x[i][axis] += sign*h
                energies.append(evaluate(replace(s, positions=x), (p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis], -(energies[1]-energies[0])/(2*h), delta=3e-9)
        for first, second in product(range(3), repeat=2):
            energies = []
            for sign in (-1, 1):
                transform = lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell, rotation = canonical_cell(tuple(transform(row) for row in s.cell.vectors), s.cell.periodic)
                positions = tuple(rotate(rotation, transform(row)) for row in s.positions)
                energies.append(evaluate(replace(s, positions=positions, cell=cell), (p,)).energy)
            self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]], -(energies[1]-energies[0])/(2*h), delta=3e-9)
        s = State((0,), (1.,), ((.1,.2,.3),), ((0.,)*3,), Cell((1.3,)*3))
        p = PeriodicImages(SmoothLennardJones(.4, 1., 1.4, 2.8, cutoff_mode='energy_shift'))
        a = evaluate(s, (p,), virial=True)
        self.assertEqual(a.forces, ((0.,)*3,))
        energies = [evaluate(replace(s, cell=Cell(tuple(v*(1+sign*h) for v in s.cell.lengths))), (p,)).energy for sign in (-1,1)]
        self.assertAlmostEqual(sum(a.virial[:3]), -(energies[1]-energies[0])/(2*h), delta=3e-8)

    def test_data_coefficients_explicit_and_global_switch_fallback(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'input.data'
            for explicit in (False, True):
                p = model(override=explicit)
                write_data(path, p, diagonal=not explicit)
                self.assertEqual(read_lammps_data(path).pair_coefficients('lj/smooth'), p.coefficients)
            write_data(path, model())
            path.write_text(path.read_text().replace('1 0.4 0.9 1.4 2.8', '1 0.4 0.9'))
            data = read_lammps_data(path)
            self.assertEqual(data.pair_coefficients('lj/smooth', 2.8, inner=1.4), model().coefficients)
            for options in ({}, {'cutoff':2.8}, {'cutoff':1., 'inner':2.}):
                with self.assertRaises(ValueError):data.pair_coefficients('lj/smooth', **options)


@skipUnless(np is not None, 'requires arrays extra')
class SmoothPairRuns(TestCase):
    def test_baths_point_sphere_body_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint, restart
        s, p = system(), model('sixthpower', 'energy_shift', override=True)
        with TemporaryDirectory() as tmp:
            for geometry in ({}, dict(radii=(.2,)*4, angular_velocities=((.1,.2,.3),)*4),
                             dict(semiaxes=((.2,.3,.4),)*4, angular_momenta=((.01,.02,.03),)*4)):
                for control in ({}, dict(nvt=NoseHoover(.1,.3)), dict(npt=IsotropicNPT(.1,.001,.3,1.)),
                                dict(thermostat=Langevin(.1,.3,81))):
                    frames = list(periodic_md(s.positions, s.velocities, s.cell, masses=s.masses, types=s.types,
                        potentials=(p,), dt=.0005, steps=8, pressure=True, **geometry, **control))
                    path = Path(tmp)/'state.npz'; save_checkpoint(path, frames[3])
                    for a, b in zip(restart(path, steps=5, pressure=True), frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field), getattr(b,field))
                        self.assertEqual(a.potential_energy, b.potential_energy)
                        self.assertEqual(a.pressure_tensor, b.pressure_tensor)
                        self.assertEqual(a.extended_energy, b.extended_energy)

    def test_deleted_imported_files_and_both_protocol_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint, restart
        for dictionary in (False, True):
            with TemporaryDirectory() as tmp:
                root = Path(tmp); data, source = root/'input.data', root/'run.json'
                write_data(data, model())
                params = dict(lammps_coefficients='lj/smooth', mix='arithmetic', cutoff_mode='energy_shift')
                entries = dict(smooth_lj_mixture=params) if dictionary else [dict(params, style='smooth_lj_mixture')]
                source.write_text(json.dumps(dict(version=1, system=dict(format='lammps_data', file=data.name),
                    potentials=entries, dt=.0005, stages=[dict(name='free', steps=3),
                    dict(name='bath', steps=3, nvt=dict(temperature=.1, tdamp=.3))])))
                run = read_run(source); data.unlink(); source.unlink()
                frames = list(run_protocol(run, pressure=True))
                path = root/'checkpoint.npz'; save_checkpoint(path, frames[2])
                for a, b in zip(restart(path, steps=None, pressure=True), frames[2:]):
                    np.testing.assert_array_equal(a.positions, b.positions)
                    np.testing.assert_array_equal(a.forces, b.forces)
                    self.assertEqual(a.potential_energy, b.potential_energy)
                    self.assertEqual(a.extended_energy, b.extended_energy)

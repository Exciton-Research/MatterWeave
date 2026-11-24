from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import (Cell, Evaluation, HarmonicBonds, Langevin, LennardJones,
                         LennardJonesMixture, SpecialBonds, State, TabulatedPair, evaluate,
                         pressure_tensor, velocity_verlet)
from matterweave.__main__ import example

try:
    import numpy as np
except ImportError:
    np = None


class MechanicalPressure(TestCase):
    def test_kinetic_tensor_includes_mass_and_bulk_motion(self):
        state = State((0, 1), (2., 3.), ((0.,)*3, (1.,)*3),
                      ((1., -2., 3.), (-1., 2., 1.)), Cell((2., 3., 4.)))
        p = pressure_tensor(state, evaluate(state, [], virial=True))
        expected = (5., 20., 21., -10., 3., -6.)
        self.assertEqual(tuple(p), tuple(x/24 for x in expected))
        self.assertAlmostEqual(p.scalar, 46/72)
        self.assertEqual(p.stress, tuple(-x for x in p))

    def test_pair_images_and_topological_scaling(self):
        state = State((19, 2), (1., 2.), ((7.75, 0., 0.), (.75, 0., 0.)),
                      ((0.,)*3,)*2, Cell((8.,)*3), types=(1, 2))
        scale = SpecialBonds([(19, 2)], (.25, 1., 1.))
        models = (LennardJones(special_bonds=scale), LennardJonesMixture(
            [(1, 1, 1., 1., 2.), (2, 2, 2., .9, 2.3), (1, 2, 1., 1., 2.5)], special_bonds=scale),
            TabulatedPair((.5, 1., 2.), (2., 1., 0.), (1., 24., 0.), special_bonds=scale))
        for model in models:
            for offset in (0., 16., -8.):
                snapshot = replace(state, positions=((7.75+offset, 0., 0.), state.positions[1]))
                ev = evaluate(snapshot, [model], virial=True)
                self.assertEqual(ev.virial, (6., 0., 0., 0., 0., 0.))
                self.assertEqual(pressure_tensor(snapshot, ev).xx, 6./512)
        elongated = HarmonicBonds([(19, 2)], 3., .5)
        self.assertLess(pressure_tensor(state, evaluate(state, [elongated], virial=True)).xx, 0.)

    def test_virial_against_six_affine_energy_derivatives(self):
        state, terms = example("torsion")
        # Deliberately strain bond lengths and bend angles at a general orientation.
        positions = tuple((x+.1*y, y+.2*z, z+.05*x) for x, y, z in state.positions)
        state = replace(state, cell=None, positions=positions)
        h = 1.e-6
        for term in terms:
            w = evaluate(state, [term], virial=True).virial
            for index, (a, b) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
                def strained_energy(strain):
                    positions = tuple(tuple(value + (strain*r[a] if axis == b else 0.)
                                            for axis, value in enumerate(r)) for r in state.positions)
                    return term.evaluate(replace(state, positions=positions)).energy
                derivative = (strained_energy(h) - strained_energy(-h))/(2*h)
                self.assertAlmostEqual(w[index], -derivative, delta=4e-8)

    def test_custom_virials_and_unavailable_measurements(self):
        state = State((0,), (1.,), ((0.,)*3,), ((0.,)*3,), Cell((1.,)*3))
        class Term:
            def evaluate(self, s):
                return Evaluation(0., ((0.,)*3,), (1., 2., 3., 4., 5., 6.))
        self.assertEqual(pressure_tensor(state, evaluate(state, [Term(), Term()], virial=True)),
                         (2., 4., 6., 8., 10., 12.))
        with self.assertRaisesRegex(ValueError, "virial=True"):
            pressure_tensor(state, evaluate(state, []))
        with self.assertRaisesRegex(ValueError, "periodic cell"):
            pressure_tensor(replace(state, cell=None), evaluate(state, [], virial=True))
        class ForcesOnly(LennardJones):
            def evaluate(self, s):
                return Evaluation(0., ((0.,)*3,))
        with self.assertRaisesRegex(ValueError, "virial components"):
            evaluate(state, [ForcesOnly()], virial=True)

    def test_bath_uses_conservative_virial_and_completed_velocity(self):
        state, terms = example("torsion")
        for s, result in velocity_verlet(state, terms, .002, 3, thermostat=Langevin(.8, .2, 5), virial=True):
            self.assertEqual(result.virial, evaluate(s, terms, virial=True).virial)
            self.assertNotEqual(result.forces, evaluate(s, terms).forces)


@skipUnless(np is not None, "requires arrays extra")
class ArrayPressure(TestCase):
    def test_pressure_is_optional_and_reconstructed_on_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint

        state, (bonds, model, angles, torsions) = example("torsion")
        args = state.positions, state.velocities, state.cell.lengths
        opts = dict(model=model, bonds=bonds, angles=angles, dihedrals=torsions,
                    thermostat=Langevin(1.2, .4, 517))
        for workers in (1, 2):
            original = list(periodic_md(*args, **opts, steps=7, workers=workers))
            measured = list(periodic_md(*args, **opts, steps=7, workers=workers, pressure=True))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"saved.npz"
                save_checkpoint(path, original[3])
                resumed = list(restart(path, steps=4, workers=workers, pressure=True))
            for frame, old in zip(measured, original, strict=True):
                self.assertIsNone(old.pressure_tensor)
                np.testing.assert_array_equal(frame.velocities, old.velocities)
                np.testing.assert_array_equal(frame.forces, old.forces)
                s = replace(state, positions=frame.positions, velocities=frame.velocities)
                expected = pressure_tensor(s, evaluate(s, [bonds, model, angles, torsions], virial=True))
                np.testing.assert_allclose(frame.pressure_tensor, expected, atol=2e-15, rtol=0)
            for frame, target in zip(resumed, measured[3:], strict=True):
                self.assertEqual(frame.pressure_tensor, target.pressure_tensor)

    def test_custom_array_and_table(self):
        from matterweave.array_md import periodic_md

        def terms(x, box):
            return 0., np.zeros_like(x), [1., 2., 3., 4., 5., 6.]
        x = np.array([[0., 0., 0.], [1., 0., 0.]])
        model = TabulatedPair((.5, 1., 2.), (2., 1., 0.), (0., 24., 0.),
                              special_bonds=SpecialBonds([(0, 1)], (.25, 1., 1.)))
        for workers in (1, 2):
            frame, = periodic_md(x, np.zeros_like(x), (8.,)*3, model=model, workers=workers,
                                 extra_potentials={"custom": terms}, pressure=True, steps=0)
            np.testing.assert_allclose(np.array(frame.pressure_tensor)*512, [7., 2., 3., 4., 5., 6.])
        with self.assertRaisesRegex(ValueError, "six virial components"):
            next(periodic_md(x, x, (8.,)*3, extra_potentials={"old": lambda x, b: terms(x, b)[:2]},
                             pressure=True, steps=0))

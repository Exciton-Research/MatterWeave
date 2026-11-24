from dataclasses import replace
from math import cos
from unittest import TestCase

from matterweave import Cell, Evaluation, HarmonicBonds, LennardJones, State, evaluate, velocity_verlet


def pair(x):
    return State((10, 20), (1., 1.), ((0., 0., 0.), (x, 0., 0.)), ((0., 0., 0.),)*2)


class Trap:
    """An external potential implemented using only the public API."""
    def evaluate(self, state):
        energy = 0.5 * sum(x*x for row in state.positions for x in row)
        return Evaluation(energy, tuple(tuple(-x for x in row) for row in state.positions))


class Dynamics(TestCase):
    def test_close_pair_force_range(self):
        lj = LennardJones()
        forces = lj.evaluate(pair(1e-22)).forces
        self.assertAlmostEqual(forces[1][0] / 4.8e287, 1., places=14)
        self.assertEqual(forces[0], (-forces[1][0], 0., 0.))
        with self.assertRaisesRegex(ValueError, "finite range"):
            lj.evaluate(pair(1e-25))

    def test_force_gradient(self):
        for model in (LennardJones(), HarmonicBonds(((20, 10),), 3., 1.)):
            with self.subTest(model=model):
                x, h = 1.3, 1e-6
                derivative = (model.evaluate(pair(x+h)).energy -
                              model.evaluate(pair(x-h)).energy) / (2*h)
                forces = model.evaluate(pair(x)).forces
                self.assertAlmostEqual(-derivative, forces[1][0], places=7)
                self.assertAlmostEqual(forces[0][0], -forces[1][0])

    def test_reordering_and_composition(self):
        s = pair(1.3)
        terms = [LennardJones(), HarmonicBonds(((10, 20),), 3., 1.)]
        result = evaluate(s, terms)
        other = evaluate(replace(s, ids=s.ids[::-1], positions=s.positions[::-1]), terms)
        self.assertEqual(result.forces, other.forces[::-1])
        self.assertAlmostEqual(result.energy, sum(t.evaluate(s).energy for t in terms))

    def test_periodic_image(self):
        cell = Cell((8.,)*3)
        for model in (LennardJones(), HarmonicBonds(((10, 20),), 3., 1.)):
            original = model.evaluate(replace(pair(1.25), cell=cell))
            translated = model.evaluate(replace(pair(9.25), cell=cell))
            self.assertEqual(original, translated)

    def test_cutoff_and_invalid_box(self):
        lj = LennardJones()
        self.assertEqual(lj.evaluate(pair(2.5)).energy, 0.)
        self.assertEqual(lj.evaluate(pair(3.)).forces[0], (0.,)*3)
        with self.assertRaises(ValueError):
            lj.evaluate(replace(pair(1.25), cell=Cell((4.,)*3)))

    def test_convergence_with_external_potential(self):
        errors = []
        for n in (10, 20):
            snapshots = list(velocity_verlet(pair(1.), [Trap()], 1/n, n))
            state, _ = snapshots[-1]
            self.assertEqual(state.step, n)
            errors.append(abs(state.positions[1][0] - cos(1.)))
        self.assertAlmostEqual(errors[0]/errors[1], 4., delta=0.02)

from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import Cell, HarmonicAngles, State, velocity_verlet

try:
    import numpy as np
except ImportError:
    np = None


class Bending(TestCase):
    def setUp(self):
        self.state = State((20, 30, 10), (1.,)*3,
                           ((0., 0., 0.), (0., 2., 0.), (1., 0., 0.)), ((0.,)*3,)*3)
        self.angle = HarmonicAngles(((10, 20, 30),), 3., pi / 3)

    def test_right_angle(self):
        result = self.angle.evaluate(self.state)
        torque = 3 * (pi/2 - pi/3)
        self.assertAlmostEqual(result.energy, 1.5 * (pi/6)**2)
        expected = ((-torque/2, -torque, 0.), (torque/2, 0., 0.), (0., torque, 0.))
        for actual, analytic in zip(result.forces, expected):
            for component, target in zip(actual, analytic):
                self.assertAlmostEqual(component, target)

    def test_periodic_energy_gradient(self):
        state = replace(self.state, cell=Cell((8.,)*3),
                        positions=((7.8, 0., 0.), (7.2, 1.2, .3), (.9, .3, -.1)))
        result = self.angle.evaluate(state)
        h = 1e-6
        for row in range(3):
            for axis in range(3):
                energies = []
                for shift in (-h, h):
                    x = [list(p) for p in state.positions]
                    x[row][axis] += shift
                    energies.append(self.angle.evaluate(replace(state, positions=x)).energy)
                force = (energies[0] - energies[1]) / (2*h)
                self.assertAlmostEqual(result.forces[row][axis], force, places=8)

    def test_topology_and_degenerate_angles(self):
        for invalid in (((0, 0, 2),), ((1, 2, 3), (3, 2, 1)), ((1, 2),), ((1.2, 2, 3),)):
            with self.assertRaises(ValueError):
                HarmonicAngles(invalid, 1., 1.)
        with self.assertRaisesRegex(ValueError, "unknown"):
            HarmonicAngles(((1, 2, 3),), 1., 1.).evaluate(self.state)
        for stiffness, theta0 in ((0., 1.), (1., -1.), (1., pi + 1.), (1., float("nan"))):
            with self.assertRaises(ValueError):
                HarmonicAngles((), stiffness, theta0)
        for direction, equilibrium in ((-1., pi), (1., 0.)):
            line = replace(self.state, positions=((0., 0., 0.), (2.*direction, 0., 0.), (1., 0., 0.)))
            result = replace(self.angle, theta0=equilibrium).evaluate(line)
            self.assertEqual(result.energy, 0.)
            self.assertEqual(result.forces, ((0.,)*3,)*3)
            with self.assertRaisesRegex(ValueError, "collinear"):
                self.angle.evaluate(line)
        with self.assertRaisesRegex(ValueError, "zero-length"):
            self.angle.evaluate(replace(self.state, positions=((0.,)*3,)*3))

    @skipUnless(np is not None, "requires arrays extra")
    def test_array_collinearity_and_row_indices(self):
        from matterweave.array_md import periodic_lj

        def frame(positions, angles):
            return next(periodic_lj(positions, ((0.,)*3,)*3, (12.,)*3, steps=0, angles=angles))

        x = [(1., 1., 0.), (2., 2., 0.), (3., 3., 0.)]
        angle = HarmonicAngles(((0, 1, 2),), 4., pi)
        baseline = frame(x, None)
        for model in (angle, HarmonicAngles((), 4., 1.)):
            straight = frame(x, model)
            np.testing.assert_array_equal(straight.forces, baseline.forces)
            self.assertEqual(straight.potential_energy, baseline.potential_energy)
        with self.assertRaisesRegex(ValueError, "collinear"):
            frame(x, replace(angle, theta0=1.))
        for triplet in ((-1, 1, 2), (0, 3, 2)):
            with self.assertRaisesRegex(ValueError, "row indices"):
                frame(x, replace(angle, angles=(triplet,)))

    @skipUnless(np is not None, "requires arrays extra")
    def test_array_trajectory_and_restart(self):
        from matterweave.__main__ import example
        from matterweave.array_md import periodic_lj
        from matterweave.checkpoint import restart, save_checkpoint

        initial, terms = example("bent-chain")
        # Shift one end by a full box to exercise minimum images for both arms.
        x = np.array(initial.positions)
        x[1, 0] += initial.cell.lengths[0]
        initial = replace(initial, positions=x)
        bonds, model, angles = terms
        frames = list(periodic_lj(x, initial.velocities, initial.cell.lengths, bonds=bonds,
                                  model=model, angles=angles, workers=2, dt=.002, steps=20))
        for frame, (state, result) in zip(frames, velocity_verlet(initial, terms, .002, 20), strict=True):
            np.testing.assert_allclose(frame.forces, result.forces, rtol=0, atol=1e-11)
            np.testing.assert_allclose(frame.positions, state.positions, rtol=0, atol=1e-12)
            np.testing.assert_allclose(frame.velocities, state.velocities, rtol=0, atol=1e-12)
            self.assertAlmostEqual(frame.potential_energy, result.energy, places=11)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "chain.npz"
            save_checkpoint(path, frames[7])
            for actual, expected in zip(restart(path, steps=13, workers=2), frames[7:], strict=True):
                self.assertEqual(actual.settings.angles, angles)
                self.assertEqual(actual.potential_energy, expected.potential_energy)
                for field in ("positions", "velocities", "forces"):
                    np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))

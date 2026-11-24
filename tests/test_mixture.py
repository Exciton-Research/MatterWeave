from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import Cell, Langevin, LennardJones, LennardJonesMixture, State, velocity_verlet

try:
    import numpy as np
except ImportError:
    np = None


LIKE = ((3, 3, .5, .8, 1.8), (9, 9, 2., 1., 2.4))
CROSS = (9, 3, .35, 1.1, 3.)


def pair(types=(3, 9), r=1.3):
    return State((12, 17), (1., 2.), ((0., 1., 0.), (r, 1., 0.)),
                 ((.1, 0., 0.), (-.1, 0., 0.)), Cell((8.,)*3), types=types)


class Mixtures(TestCase):
    def test_pair_energy_force_and_cutoff(self):
        for rows, rule, types, eps, sigma, cutoff in (
            (LIKE, "geometric", (9, 3), 1., sqrt(.8), sqrt(1.8*2.4)),
            (LIKE, "arithmetic", (3, 9), 1., .9, 2.1),
            (LIKE, "sixthpower", (3, 9), 2*.8**3/(1+.8**6),
             ((1+.8**6)/2)**(1/6), ((1.8**6+2.4**6)/2)**(1/6)),
            (LIKE+(CROSS,), "arithmetic", (3, 9), .35, 1.1, 3.),
            (LIKE+(CROSS,), "geometric", (3, 3), .5, .8, 1.8),
            (LIKE+(CROSS,), "geometric", (9, 9), 2., 1., 2.4),
        ):
            model = LennardJonesMixture(rows, mix=rule, skin=.2)
            for r in (1.3, cutoff-1e-6, cutoff+1e-6):
                with self.subTest(rule=rule, types=types, r=r):
                    q = (sigma/r)**6
                    qc = (sigma/cutoff)**6
                    energy = 4*eps*(q*(q-1)-qc*(qc-1)) if r < cutoff else 0.
                    force = 24*eps/r*q*(2*q-1) if r < cutoff else 0.
                    actual = model.evaluate(pair(types, r))
                    self.assertAlmostEqual(actual.energy, energy, places=13)
                    self.assertAlmostEqual(actual.forces[1][0], force, places=13)
                    self.assertEqual(actual.forces[0][0], -actual.forces[1][0])
            if len(rows) == 3 or rule == "geometric":
                self.assertEqual(model.evaluate(pair(types, cutoff)).forces, ((0.,)*3,)*2)

    def test_invalid_types_and_coefficients(self):
        for types in ((0, 3), (1,), (9., 3), (True, 3), (2**63, 1)):
            with self.assertRaises(ValueError):
                pair(types)
        for rows in ((), LIKE + ((3, 8, 1., 1., 1.),), LIKE + (CROSS, (3, 9, 1., 1., 1.)),
                     ((1, 1, 1., 0., 1.),)):
            with self.assertRaises(ValueError):
                LennardJonesMixture(rows)
        with self.assertRaisesRegex(ValueError, "type 7"):
            LennardJonesMixture(LIKE).evaluate(pair((3, 7), 3.))
        with self.assertRaisesRegex(ValueError, "mix must"):
            LennardJonesMixture(LIKE, mix="unknown")


@skipUnless(np is not None, "requires arrays extra")
class ArrayMixtures(TestCase):
    def test_restart_preserves_dynamics_and_types(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint

        state = pair(r=5.3)  # Across the boundary and inside only the explicit cross cutoff.
        for model in (LennardJonesMixture(LIKE+(CROSS,), skin=.4), LennardJones(), None):
            for bath in (None, Langevin(.8, .2, 123)):
                direct = list(velocity_verlet(state, [model] if model else [], .002, 8,
                                              thermostat=bath))
                for workers in (1, 2):
                    frames = list(periodic_md(state.positions, state.velocities, state.cell.lengths,
                                              masses=state.masses, types=state.types, model=model,
                                              workers=workers, steps=8, thermostat=bath))
                    for frame, (expected, result) in zip(frames, direct, strict=True):
                        np.testing.assert_allclose(frame.velocities, expected.velocities, atol=1e-14)
                        np.testing.assert_allclose(frame.forces, result.forces, atol=1e-13)
                        self.assertAlmostEqual(frame.potential_energy, result.energy)
                    with TemporaryDirectory() as tmp:
                        path = Path(tmp)/"saved.npz"
                        save_checkpoint(path, frames[3])
                        resumed = restart(path, steps=5, workers=workers)
                        for frame, target in zip(resumed, frames[3:], strict=True):
                            np.testing.assert_array_equal(frame.types, state.types)
                            np.testing.assert_array_equal(frame.positions, target.positions)
                            np.testing.assert_array_equal(frame.velocities, target.velocities)
                            np.testing.assert_array_equal(frame.forces, target.forces)
                            self.assertEqual(frame.settings.model, model)
                            self.assertEqual(frame.potential_energy, target.potential_energy)

    def test_ternary_override_with_other_cross_pairs_mixed(self):
        from matterweave.array_md import periodic_md

        state = State((10, 8, 11), (1.,)*3, ((0., 0., 0.), (1.4, 0., 0.), (.7, 1.2, 0.)),
                      ((0.,)*3,)*3, Cell((8.,)*3), types=(3, 9, 2001))
        model = LennardJonesMixture(LIKE+(CROSS, (2001, 2001, 2., .7, 2.)), mix="arithmetic")
        expected_force = np.zeros((3, 3))
        expected_energy = 0.
        for i, j, eps, sig, cutoff in ((0, 1, .35, 1.1, 3.), (0, 2, 1., .75, 1.9),
                                       (1, 2, 2., .85, 2.2)):
            delta = np.subtract(state.positions[i], state.positions[j])
            r = np.linalg.norm(delta)
            q, qc = (sig/r)**6, (sig/cutoff)**6
            expected_energy += 4 * eps * (q*(q-1) - qc*(qc-1))
            force = 24 * eps * q * (2*q-1) / r**2 * delta
            expected_force[i] += force
            expected_force[j] -= force
        direct = model.evaluate(state)
        self.assertAlmostEqual(direct.energy, expected_energy)
        np.testing.assert_allclose(direct.forces, expected_force, atol=1e-14)
        for workers in (1, 2):
            frames = periodic_md(state.positions, state.velocities, state.cell.lengths,
                                 types=state.types, model=model, workers=workers, steps=0)
            frame, = frames
            self.assertAlmostEqual(frame.potential_energy, expected_energy)
            np.testing.assert_allclose(frame.forces, expected_force, atol=1e-14)

    def test_type_validation_and_isolated_particles(self):
        from matterweave.array_md import periodic_md

        state = pair(r=4.)
        model = LennardJonesMixture(LIKE)
        for types in ([3, True], np.array([3, 9.]), np.array([3, 2**63], dtype="u8"),
                      [9], [3, 8]):
            with self.assertRaises(ValueError):
                next(periodic_md(state.positions, state.velocities, state.cell.lengths,
                                 types=types, model=model))

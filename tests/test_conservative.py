"""Force derivatives, cutoff continuity, backend agreement and restart."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import Cell, LennardJones, LennardJonesMixture, State, TabulatedPair

try:
    import numpy as np
except ImportError:
    np = None


def state(r):
    return State([0, 1], [1., 2.], [[0., 0., 0.], [r, 0., 0.]],
                 [[.1, .2, 0.], [-.1, 0., .1]], Cell((8.,)*3), types=[1, 2])


def models():
    return [LennardJones(cutoff_mode="force_shift", skin=.2),
            LennardJonesMixture([(1, 1, 1., 1., 2.5), (2, 2, .7, .9, 2.8)],
                                cutoff_mode="force_shift", skin=.2),
            TabulatedPair([.8, 1.4, 2.], [1.44, .36, 0.], [2.4, 1.2, 0.],
                          interpolation="hermite", skin=.2)]


class Conservative(TestCase):
    def test_force_is_energy_gradient(self):
        for model in models():
            for r in (1.1, 1.4, 1.75):
                h = 1e-6
                derivative = (model.evaluate(state(r+h)).energy-model.evaluate(state(r-h)).energy)/(2*h)
                self.assertAlmostEqual(model.evaluate(state(r)).forces[1][0], -derivative, places=7)

    def test_hermite_reproduces_quadratic(self):
        table = models()[-1]
        for r in (.8, 1., 1.4, 1.9):
            value = table.evaluate(state(r))
            self.assertAlmostEqual(value.energy, (2-r)**2, places=14)
            self.assertAlmostEqual(value.forces[1][0], 2*(2-r), places=14)

    def test_smooth_cutoff(self):
        for model in (models()[0], models()[-1]):
            edge = model.cutoff
            result = model.evaluate(state(edge-1e-7))
            self.assertLess(abs(result.energy), 1e-12)
            self.assertLess(abs(result.forces[1][0]), 1e-6)
            self.assertEqual(model.evaluate(state(edge)).energy, 0.)


@skipUnless(np is not None, "requires arrays extra")
class Backends(TestCase):
    def test_array_agreement_and_restart(self):
        from matterweave import pressure_tensor, velocity_verlet
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint
        initial = state(1.3)
        for model in models():
            direct = list(velocity_verlet(initial, [model], .002, 12, virial=True))
            for workers in (1, 2):
                frames = list(periodic_md(initial.positions, initial.velocities, initial.cell.lengths,
                              types=initial.types, masses=initial.masses, model=model,
                              dt=.002, steps=12, workers=workers, pressure=True))
                for actual, (expected, evaluation) in zip(frames, direct):
                    np.testing.assert_allclose(actual.positions, expected.positions, atol=1e-14, rtol=0)
                    np.testing.assert_allclose(actual.forces, evaluation.forces, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(actual.pressure_tensor, pressure_tensor(expected, evaluation), atol=1e-14)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/"smooth.npz"
                    save_checkpoint(path, frames[5])
                    for actual, expected in zip(restart(path, steps=7, workers=workers, pressure=True), frames[5:]):
                        self.assertEqual(actual.settings.model, model)
                        np.testing.assert_array_equal(actual.positions, expected.positions)
                        np.testing.assert_array_equal(actual.forces, expected.forces)

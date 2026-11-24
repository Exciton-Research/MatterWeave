from math import cos
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import Cell, HarmonicBonds, LennardJones, State, TabulatedPair, velocity_verlet

try:
    import numpy as np
except ImportError:
    np = None


def pair_state(distance):
    return State((0, 1), (1., 2.), ((0., 0., 0.), (distance, 0., 0.)),
                 ((0., 0., 0.), (.1, 0., 0.)), Cell((8.,)*3))


class Tables(TestCase):
    def test_interpolation_and_cutoffs(self):
        model = TabulatedPair([.5, 1., 2.], [7, 6, 0], [.5, 2., -4.], skin=.2)
        for r in (.5, 1., 1.5, 2., 2.5):
            if r == .5:
                energy, force = 7, .5
            elif r < 2:
                t = (r*r - 1)/3
                energy, force = 6*(1-t), r*(2-4*t)
            else:
                energy = force = 0
            actual = model.evaluate(pair_state(r))
            self.assertAlmostEqual(actual.energy, energy)
            self.assertAlmostEqual(actual.forces[1][0], force)
            self.assertEqual(actual.forces[0][0], -actual.forces[1][0])
        with self.assertRaisesRegex(ValueError, "first tabulated radius"):
            model.evaluate(pair_state(.49))

    def test_invalid_tables(self):
        for r, e, f in (([1], [1], [1]), ([1, 2], [1], [1, 1]), ([-1, 2], [0, 1], [1, 1]),
                        ([1, 1], [1, 1], [0, 0]), ([1, 2], [0, float("nan")], [1, 1])):
            with self.assertRaises(ValueError):
                TabulatedPair(r, e, f)


@skipUnless(np is not None, "requires arrays extra")
class ArrayModels(TestCase):
    def test_bonds_with_and_without_tabulated_forces(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint

        table = TabulatedPair([.7, 1., 2.], [2, 1, 0], [3, 2, 0], skin=.1)
        bond = HarmonicBonds(((0, 1),), 3., 1.)
        state = pair_state(6.6)
        for model in (None, table):
            terms = [bond] if model is None else [bond, model]
            direct = list(velocity_verlet(state, terms, .002, 40))
            for workers in (1, 2):
                frames = list(periodic_md(state.positions, state.velocities, state.cell.lengths,
                                          masses=state.masses, model=model, bonds=bond,
                                          workers=workers, dt=.002, steps=40))
                for frame, (expected, evaluation) in zip(frames, direct, strict=True):
                    np.testing.assert_allclose(frame.positions, expected.positions, atol=1e-13, rtol=0)
                    np.testing.assert_allclose(frame.forces, evaluation.forces, atol=1e-12, rtol=0)
                    self.assertAlmostEqual(frame.potential_energy, evaluation.energy)
                    if model is None:
                        self.assertFalse(frame.neighbors_rebuilt)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/"state.npz"
                    save_checkpoint(path, frames[7])
                    for actual, expected in zip(restart(path, steps=33, workers=workers),
                                                frames[7:], strict=True):
                        np.testing.assert_array_equal(actual.velocities, expected.velocities)
                        self.assertEqual(actual.potential_energy, expected.potential_energy)

    def test_array_table_range(self):
        from matterweave.array_md import periodic_md

        model = TabulatedPair([1., 2.], [2., 0.], [3., .5])
        for workers in (1, 2):
            for r in (1., 1.5, 2., 2.5, .9):
                state = pair_state(r)
                frames = periodic_md(state.positions, state.velocities, (8.,)*3,
                                     model=model, workers=workers, steps=0)
                if r < 1.:
                    with self.assertRaisesRegex(ValueError, "first tabulated radius"):
                        next(frames)
                else:
                    actual, expected = next(frames), model.evaluate(state)
                    np.testing.assert_allclose(actual.forces, expected.forces)
                    self.assertAlmostEqual(actual.potential_energy, expected.energy)
                frames.close()

    def test_collective_harmonic_restraint(self):
        from matterweave.array_md import periodic_md

        def restraint(x, box):
            self.assertFalse(x.flags.writeable)
            self.assertFalse(box.flags.writeable)
            d = x - x.mean(axis=0)
            return .5 * (d*d).sum(), -d

        x = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
        center = x.mean(axis=0)
        for frame in periodic_md(x, np.zeros_like(x), (2.,)*3, steps=200, dt=.005,
                                 extra_potentials={"collective": restraint}):
            expected = center + (x - center)*cos(.005*frame.step)
            np.testing.assert_allclose(frame.positions, expected, rtol=0., atol=1e-6)
            np.testing.assert_allclose(frame.forces.sum(axis=0), 0., atol=6e-16)

    def test_callback_restart_and_validation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint

        state = pair_state(1.2)
        def run(terms, model=None):
            return periodic_md(state.positions, state.velocities, (8.,)*3, steps=5,
                               model=model, extra_potentials=terms)

        terms = {"trap-k1": lambda x, box: (.5 * np.sum(x*x), -x)}
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"state.npz"
            for model in (None, LennardJones(), TabulatedPair([1., 2.], [1., 0.], [1., 0.])):
                frames = list(run(terms, model))
                save_checkpoint(path, frames[2])
                with self.assertRaisesRegex(ValueError, "trap-k1"):
                    restart(path, steps=3)
                for actual, expected in zip(restart(path, steps=3, extra_potentials=terms),
                                            frames[2:], strict=True):
                    np.testing.assert_array_equal(actual.forces, expected.forces)
                    np.testing.assert_array_equal(actual.velocities, expected.velocities)
                    self.assertEqual(actual.potential_energy, expected.potential_energy)
        for result in ((0., [1, 2, 3]), ([0.], np.zeros((2, 3))), (float("nan"), np.zeros((2, 3)))):
            with self.assertRaisesRegex(ValueError, "bad-term"):
                next(run({"bad-term": lambda x, box: result}))

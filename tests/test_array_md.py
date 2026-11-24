from dataclasses import replace
from itertools import product
from unittest import TestCase, skipUnless

try:
    import numpy as np
except ImportError:
    np = None

from matterweave import Cell, LennardJones, State, velocity_verlet


@skipUnless(np is not None, "requires arrays extra")
class ArrayDynamics(TestCase):
    def test_half_list_across_blocks(self):
        from matterweave.array_md import periodic_lj

        rng = np.random.default_rng(31)
        x = 1.3 * np.indices((11,)*3).reshape(3, -1).T
        rng.shuffle(x)
        x += rng.uniform(-0.02, 0.02, x.shape)
        v = rng.normal(0., 0.8, x.shape)
        one = periodic_lj(x, v, (14.3,)*3, workers=1, steps=3)
        two = periodic_lj(x, v, (14.3,)*3, workers=2, steps=3)
        for half, full in zip(one, two, strict=True):
            np.testing.assert_array_equal(half.forces, full.forces)
            np.testing.assert_array_equal(half.positions, full.positions)
            np.testing.assert_allclose(half.potential_energy, full.potential_energy, rtol=2e-14)

    def test_sparse_periodic_box(self):
        from matterweave.array_md import periodic_lj

        box = (1e7,)*3
        x = ((0.25, 0., 0.), (1e7 - 1., 0., 0.), (5e6, 5e6, 5e6))
        v = ((0.,)*3,)*3
        state = State((0, 1, 2), (1.,)*3, x, v, Cell(box))
        direct = LennardJones(search="all").evaluate(state)
        for workers in (1, 2):
            frame = next(periodic_lj(x, v, box, workers=workers, steps=0))
            np.testing.assert_allclose(frame.forces, direct.forces, rtol=1e-14)
            self.assertAlmostEqual(frame.potential_energy, direct.energy)

    def test_close_pair_force_range(self):
        from matterweave.array_md import periodic_lj

        for workers in (1, 2):
            def first_frame(r):
                return next(periodic_lj([(0., 0., 0.), (r, 0., 0.)], np.zeros((2, 3)),
                                        (8.,)*3, steps=0, workers=workers))

            frame = first_frame(1e-22)
            np.testing.assert_allclose(frame.forces, [(-4.8e287, 0, 0), (4.8e287, 0, 0)],
                                       rtol=3e-15, atol=0.)
            np.testing.assert_allclose(frame.potential_energy, 4e264, rtol=3e-15)
            with self.assertRaisesRegex(ValueError, "finite range"):
                first_frame(1e-25)

    def test_moving_trajectory_against_direct_forces(self):
        from matterweave.array_md import periodic_lj

        positions = [(4.95, 0., 0.), (1.3, 0., 0.), (2.8, 1., 0.)]
        velocities = [(0.8, 0., 0.), (0., 0., 0.), (-0.2, 0., 0.)]
        masses = (1., 2., 0.5)
        state = State((3, 7, 11), masses, positions, velocities, Cell((5., 6., 7.)))
        direct = list(velocity_verlet(state, [LennardJones(search="all")], 0.002, 100))
        for workers in (1, 2):
            frames = periodic_lj(positions, velocities, state.cell.lengths, masses=masses,
                                 model=LennardJones(skin=0.05), workers=workers, steps=100)
            for frame, (reference, result) in zip(frames, direct, strict=True):
                np.testing.assert_allclose(frame.forces, result.forces, atol=1e-11)
                np.testing.assert_allclose(frame.positions, reference.positions, atol=1e-12)
                np.testing.assert_allclose(frame.velocities, reference.velocities, atol=1e-12)
                self.assertAlmostEqual(frame.potential_energy, result.energy)
                self.assertAlmostEqual(frame.kinetic_energy, reference.kinetic_energy)
            self.assertGreater(frame.positions[0, 0], 5.)

    def test_multicell_pair_coverage_and_snapshots(self):
        from matterweave.array_md import periodic_lj

        sites = tuple(product(range(5), range(3), range(2)))
        state = State(tuple(range(len(sites))), (1.,)*len(sites),
                      tuple((2.1*x-20., 2.2*y+8., 1.8*z) for x,y,z in sites),
                      ((0.1,0.,0.),)*len(sites), Cell((11.,8.,6.)))
        model = LennardJones(epsilon=0.75, sigma=1.25, cutoff=2.9, skin=0.)
        frames = list(periodic_lj(state.positions, state.velocities, state.cell.lengths,
                                  model=model, steps=2, workers=3))
        expected = replace(model, search="all").evaluate(state)
        np.testing.assert_allclose(frames[0].forces, expected.forces, atol=1e-12)
        self.assertAlmostEqual(frames[0].potential_energy, expected.energy)
        np.testing.assert_array_equal(frames[0].positions, state.positions)
        self.assertFalse(np.shares_memory(frames[0].positions, frames[1].positions))

    def test_overlap_and_empty_neighborhoods(self):
        from matterweave.array_md import periodic_lj

        velocities = np.zeros((2, 3))
        frame = next(periodic_lj([(0,0,0), (4,0,0)], velocities, (10,)*3, steps=0))
        self.assertEqual(frame.potential_energy, 0.)
        np.testing.assert_array_equal(frame.forces, velocities)
        with self.assertRaisesRegex(ValueError, "overlap"):
            next(periodic_lj(velocities, velocities, (10,)*3))

    def test_periodic_bonds_and_nonbonded_forces(self):
        from matterweave import HarmonicBonds
        from matterweave.array_md import periodic_lj

        bonds = HarmonicBonds(((0, 1), (1, 2)), 23., 1.15)
        state = State((0, 1, 2), (1., 2., 1.), ((5., 0., 0.), (.2, 0., 0.), (1.4, .2, 0.)),
                      ((.1, 0., 0.),)*3, Cell((6.,)*3))
        frames = periodic_lj(state.positions, state.velocities, state.cell.lengths,
                             masses=state.masses, bonds=bonds, steps=20)
        serial = velocity_verlet(state, [LennardJones(), bonds], 0.002, 20)
        for frame, (expected, evaluation) in zip(frames, serial, strict=True):
            np.testing.assert_allclose(frame.forces, evaluation.forces, atol=1e-12)
            np.testing.assert_allclose(frame.positions, expected.positions, atol=1e-13)
            self.assertAlmostEqual(frame.potential_energy, evaluation.energy)

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import (Langevin, LennardJones, LennardJonesMixture, SpecialBonds,
                         State, TabulatedPair, evaluate, velocity_verlet)
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None

EXAMPLE = Path(__file__).resolve().parents[1]/"examples"/"weighted-chain.json"


class BondWeights(TestCase):
    def test_folded_chain_analytic(self):
        run = read_run(EXAMPLE)
        result = evaluate(run.state, run.potentials)
        # All three harmonic bonds are at rest. Only end beads contribute.
        r = 1.25
        q, qc = r**-6, 2.5**-6
        energy = .5 * 4 * (q*(q-1) - qc*(qc-1))
        force = .5 * 24 / r * q * (2*q-1)
        self.assertAlmostEqual(result.energy, energy, places=14)
        self.assertAlmostEqual(result.forces[3][1], force, places=14)
        self.assertAlmostEqual(result.forces[0][1], -force, places=14)
        self.assertEqual(result.forces[1:3], ((0.,)*3,)*2)

    def test_ring_branches_disconnected_and_reordered_ids(self):
        # Each probe places just two particles within the cutoff.
        ids = (17, -4, 61, 3, 9, 22, 8)
        edges = ((17, -4), (-4, 61), (61, 3), (3, 17), (61, 9), (9, 22))
        model = LennardJones(skin=.2, special_bonds=SpecialBonds(edges, (.2, .6, .85)))
        for a, b, weight in ((3, 17, .2), (17, 61, .6), (17, 9, .85), (17, 22, 1.),
                             (-4, 22, .85), (22, 8, 1.)):
            positions = {i: (k*4.+10, 0., 0.) for k, i in enumerate(ids)}
            positions[a], positions[b] = (0., 0., 0.), (1.4, 0., 0.)
            for order in (ids, ids[::-1]):
                state = State(order, (1.,)*7, [positions[i] for i in order], ((0.,)*3,)*7)
                base = LennardJones().evaluate(state)
                actual = model.evaluate(state)
                self.assertAlmostEqual(actual.energy, weight * base.energy)
                for v, w in zip(actual.forces, base.forces):
                    self.assertAlmostEqual(v[0], weight * w[0])

    def test_bad_topology_and_weights(self):
        for weights in ((1, 1), (1, 1, 1, 1), (-.1, 1, 1), (1.01, 0, 0),
                        (0, True, 1), (float("nan"), 0, 0)):
            with self.assertRaises(ValueError):
                SpecialBonds([], weights)
        for edges in ([(0, 0)], [(4, 3), (3, 4)], [(1.5, 0)], [(False, 7)]):
            with self.assertRaises(ValueError):
                SpecialBonds(edges, (1, 1, 1))
        state = read_run(EXAMPLE).state
        with self.assertRaisesRegex(ValueError, "unknown special bond"):
            LennardJones(special_bonds=SpecialBonds([(0, 8)], (0, 0, 0))).evaluate(state)


@skipUnless(np is not None, "requires arrays extra")
class ArrayBondWeights(TestCase):
    def test_exclusion_precedes_overlap_and_table_range(self):
        from matterweave.array_md import periodic_md

        topology = SpecialBonds([(0, 1)], (0., .5, 1.))
        state = State((0, 1), (1., 1.), ((1., 0., 0.),)*2, ((0.,)*3,)*2)
        for model in (TabulatedPair((.9, 2.), (1., 0.), (2., 0.), special_bonds=topology),
                      LennardJones(special_bonds=topology)):
            for r in (0., .2):
                snapshot = replace(state, positions=((1., 0., 0.), (1.+r, 0., 0.)))
                self.assertEqual(model.evaluate(snapshot).energy, 0.)
                for workers in (1, 2):
                    frame, = periodic_md(snapshot.positions, snapshot.velocities, (8.,)*3,
                                         model=model, workers=workers, steps=0)
                    np.testing.assert_array_equal(frame.forces, np.zeros((2, 3)))
                    self.assertEqual(frame.potential_energy, 0.)

    def test_threaded_dynamics_rebuild_and_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint

        run = read_run(EXAMPLE)
        bonds, lj = run.potentials
        weights = SpecialBonds(bonds.bonds, (.2, .6, .85))
        models = (replace(lj, special_bonds=weights, skin=.001),
                  LennardJonesMixture([(1, 1, 1., 1., 2.), (2, 2, .7, .85, 2.3)],
                                      skin=.001, special_bonds=weights),
                  TabulatedPair([.8, 1.3, 2.], [2., 1., 0.], [3., 2., 1.],
                                skin=.001, special_bonds=weights))
        state = replace(run.state, types=(1, 2, 1, 2))
        bath = Langevin(1., .2, 7)
        for model in models:
            serial = list(velocity_verlet(state, (bonds, model), run.dt, 12, thermostat=bath))
            for workers in (1, 2):
                frames = list(periodic_md(state.positions, state.velocities, state.cell.lengths,
                                          types=state.types, dt=run.dt, steps=12, bonds=bonds,
                                          model=model, thermostat=bath, workers=workers))
                self.assertTrue(any(f.neighbors_rebuilt for f in frames[1:]))
                for frame, (s, result) in zip(frames, serial, strict=True):
                    self.assertAlmostEqual(frame.potential_energy, result.energy)
                    np.testing.assert_allclose(frame.forces, result.forces, atol=1e-13)
                    np.testing.assert_allclose(frame.positions, s.positions, atol=1e-14)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/"weighted.npz"
                    save_checkpoint(path, frames[5])
                    for frame, target in zip(restart(path, steps=7, workers=workers), frames[5:], strict=True):
                        self.assertEqual(frame.settings.model, model)
                        self.assertEqual(frame.potential_energy, target.potential_energy)
                        np.testing.assert_array_equal(frame.velocities, target.velocities)
                        np.testing.assert_array_equal(frame.forces, target.forces)

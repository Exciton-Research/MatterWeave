from dataclasses import replace
from itertools import product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from matterweave import Cell, LennardJones, State, VerletList, neighbor_pairs, velocity_verlet
from matterweave import neighbors


def snapshot(positions, cell=None):
    n = len(positions)
    return State(tuple(range(n)), (1.,)*n, positions, ((0.,)*3,)*n, cell)


class NeighborSearch(TestCase):
    def test_pairs_and_forces_match_reference(self):
        rng = Random(26)
        for cell in (None, Cell((5., 6., 9.)), Cell((5., 10., 15.))):
            with self.subTest(cell=cell):
                points = [tuple(1.2*i + rng.uniform(-0.1, 0.1) for i in site)
                          for site in product(range(4), repeat=3)]
                if cell:
                    points = [tuple(x + rng.randint(-4, 4)*length
                                    for x, length in zip(row, cell.lengths))
                              for row in points]
                state = snapshot(points, cell)
                reference = list(neighbor_pairs(state, 2.5, "all"))
                self.assertTrue(reference)
                for method in ("cell", "auto"):
                    self.assertEqual(list(neighbor_pairs(state, 2.5, method)), reference)
                    self.assertEqual(LennardJones(search=method).evaluate(state),
                                     LennardJones(search="all").evaluate(state))

    def test_periodic_seam_cutoff_and_small_bins(self):
        state = snapshot([(0., 0., 0.), (9., 0., 0.), (2., 0., 0.)], Cell((10., 4., 4.)))
        self.assertEqual(list(neighbor_pairs(state, 2., "cell")),
                         [(0, 1, (1., 0., 0.), 1.)])
        moved = replace(state, positions=((0., 0., 0.), (4., 0., 0.), (2., 0., 0.)))
        self.assertEqual(list(neighbor_pairs(moved, 2., "cell")), [])

    def test_invalid_search_and_overlap(self):
        state = snapshot([(0.,)*3]*2)
        for cutoff, method in ((0., "all"), (float("nan"), "auto"), (1., "other")):
            with self.assertRaises(ValueError):
                list(neighbor_pairs(state, cutoff, method))
        with self.assertRaisesRegex(ValueError, "overlap"):
            LennardJones(search="cell").evaluate(state)

    def test_skin_threshold_and_pair_entry(self):

        search = VerletList(2., 0.5, "cell")
        def at(left, right):
            return snapshot([(left, 0., 0.), (right, 0., 0.)])

        states = [at(0., 2.375), at(0.25, 2.125), at(0.375, 2.125)]
        references = [list(neighbor_pairs(state, 2., "all")) for state in states]
        with patch.object(neighbors, "_candidates", wraps=neighbors._candidates) as builds:
            for state, expected, count in zip(states, references, (1, 1, 2)):
                self.assertEqual(list(search.pairs(state)), expected)
                self.assertEqual(builds.call_count, count)

    def test_invalidations_and_interleaved_iterators(self):

        search = VerletList(2., 0.5)
        state = snapshot([(0., 0., 0.), (1., 0., 0.), (4., 0., 0.)])
        pending = search.pairs(state)
        for changed in (replace(state, cell=Cell((5.,)*3)),
                        replace(state, positions=state.positions[::-1], ids=state.ids[::-1]),
                        snapshot([(4., 0., 0.)])):
            self.assertEqual(list(search.pairs(changed)), list(neighbor_pairs(changed, 2., "all")))
        self.assertEqual(list(pending), list(neighbor_pairs(state, 2., "all")))

    def test_periodic_trajectory(self):

        state = snapshot([(4.95, 0., 0.), (1.3, 0., 0.), (2.8, 1., 0.)], Cell((5.,)*3))
        state = replace(state, velocities=((0.8, 0., 0.), (0., 0., 0.), (-0.2, 0., 0.)))
        cached = velocity_verlet(state, [LennardJones(skin=0.3, search="cell")], 0.002, 150)
        direct = velocity_verlet(state, [LennardJones(search="all")], 0.002, 150)
        for frame, reference in zip(cached, direct, strict=True):
            self.assertEqual(frame, reference)
        self.assertGreater(frame[0].positions[0][0], 5.)

    def test_skin_validation(self):
        for skin in (-1., float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                LennardJones(skin=skin)

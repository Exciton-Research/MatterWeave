from dataclasses import replace
from itertools import product
from random import Random
from unittest import TestCase

from matterweave import Cell, LennardJones, State, neighbor_pairs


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

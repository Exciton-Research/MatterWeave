from dataclasses import replace
from math import cos
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import Cell, FourierDihedrals, LennardJones, State
from matterweave.__main__ import example

try:
    import numpy as np
except ImportError:
    np = None


class Torsions(TestCase):
    def setUp(self):
        self.x = ((7.8, .4, .1), (.7, .2, .3), (1.6, 1., -.2),
                  (2.4, .9, .5), (3., 1.7, .6))
        self.state = State((14, 2, 8, 10, 3), (1.,)*5, self.x, ((0.,)*3,)*5, Cell((8.,)*3))
        self.terms = ((1.2, 3, .37), (-.4, 2, -.53), (.3, 0, .8))
        self.model = FourierDihedrals(((14, 2, 8, 10), (2, 8, 10, 3)), self.terms)

    def test_periodic_gradient_and_reversal(self):
        result = self.model.evaluate(self.state)
        h = 1e-6
        for row in range(5):
            for axis in range(3):
                energies = []
                for shift in (-h, h):
                    x = [list(p) for p in self.x]
                    x[row][axis] += shift
                    energies.append(self.model.evaluate(replace(self.state, positions=x)).energy)
                self.assertAlmostEqual(result.forces[row][axis], (energies[0]-energies[1])/(2*h),
                                       delta=4e-8)
        reverse = replace(self.model, dihedrals=tuple(q[::-1] for q in self.model.dihedrals))
        self.assertEqual(reverse.evaluate(self.state), result)

    def test_invalid_topology_and_geometry(self):
        for groups in (((0, 1, 2, 3), (3, 2, 1, 0)), ((0, 1, 2, 0),), ((1, 2, 3),)):
            with self.assertRaises(ValueError):
                FourierDihedrals(groups, self.terms)
        for terms in ((), ((1., -1, 0.),), ((1., 2.5, 0.),), ((1., 1, float("nan")),)):
            with self.assertRaises(ValueError):
                replace(self.model, terms=terms)
        with self.assertRaisesRegex(ValueError, "unknown dihedral"):
            replace(self.model, dihedrals=((1, 2, 8, 3),)).evaluate(self.state)
        line = replace(self.state, positions=tuple((i, 0., 0.) for i in range(5)))
        with self.assertRaisesRegex(ValueError, "bond planes"):
            self.model.evaluate(line)
        constant = replace(self.model, terms=((.3, 0, .8),)).evaluate(line)
        self.assertAlmostEqual(constant.energy, 2*.3*(1+cos(.8)))
        self.assertEqual(constant.forces, ((0.,)*3,)*5)

    @skipUnless(np is not None, "requires arrays extra")
    def test_array_overlap_and_row_indices(self):
        from matterweave.array_md import periodic_lj

        rows = FourierDihedrals(((0, 1, 2, 3), (1, 2, 3, 4)), self.terms)
        def frame(model):
            return next(periodic_lj(self.x, self.state.velocities, self.state.cell.lengths,
                                    model=LennardJones(cutoff=.5), steps=0, dihedrals=model))
        expected = self.model.evaluate(self.state)
        actual = frame(rows)
        self.assertAlmostEqual(actual.potential_energy, expected.energy)
        np.testing.assert_allclose(actual.forces, expected.forces, rtol=0, atol=2e-13)
        with self.assertRaisesRegex(ValueError, "row indices"):
            frame(replace(rows, dihedrals=((-1, 1, 2, 3),)))

    @skipUnless(np is not None, "requires arrays extra")
    def test_restart_with_and_without_angles(self):
        from matterweave.array_md import periodic_lj
        from matterweave.checkpoint import restart, save_checkpoint

        state, (bonds, model, angles, torsion) = example("torsion")
        torsion = replace(torsion, terms=self.terms)
        with TemporaryDirectory() as directory:
            for bending in (angles, None):
                frames = list(periodic_lj(state.positions, state.velocities, state.cell.lengths,
                                          model=model, bonds=bonds, angles=bending, dihedrals=torsion,
                                          steps=15, workers=2))
                path = Path(directory) / "restart.npz"
                save_checkpoint(path, frames[5])
                for actual, expected in zip(restart(path, steps=10, workers=2), frames[5:], strict=True):
                    self.assertEqual(actual.settings.dihedrals, torsion)
                    self.assertEqual(actual.settings.angles, bending)
                    self.assertEqual(actual.potential_energy, expected.potential_energy)
                    for field in ("positions", "velocities", "forces"):
                        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))

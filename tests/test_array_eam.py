"""Analytic, independent-reference and restart gates for the optional EAM path."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import Cell, EAM, IsotropicNPT, Langevin, State, evaluate

try:
    import numpy as np
except ImportError:
    np = None


@skipUnless(np is not None, 'requires arrays extra')
class ArrayEmbedding(TestCase):
    def model(self):
        r = np.arange(31)*.1
        return EAM(('X',), (tuple((np.arange(101)*.1)**2),), (tuple((3-r)**2),),
                   ((0.,)*31,), .1, .1, 3., array_backend='numpy')

    def compare(self, state, model):
        from matterweave.array_eam import _ArrayEAM
        actual = _ArrayEAM(model, state.types)(np.asarray(state.positions), state.cell, True)
        expected = evaluate(state, (model,), virial=True)
        self.assertAlmostEqual(actual.energy, expected.energy, delta=2e-10)
        np.testing.assert_allclose(actual.forces, expected.forces, atol=2e-10, rtol=2e-12)
        np.testing.assert_allclose(actual.virial, expected.virial, atol=2e-9, rtol=2e-12)
        return actual

    def test_analytic_embedding_force_and_virial(self):
        s = State((1, 2), (1., 1.), ((0., 0., 0.), (1.3, 0., 0.)), ((0., 0., 0.),)*2, Cell((8.,)*3))
        actual = self.compare(s, self.model())
        self.assertAlmostEqual(actual.energy, 2*1.7**4, places=11)
        self.assertAlmostEqual(actual.forces[1, 0], 8*1.7**3, places=10)
        self.assertAlmostEqual(actual.virial[0], 1.3*8*1.7**3, places=10)

    def test_skew_partial_periodicity_and_large_image_offsets(self):
        rng = np.random.default_rng(19173)
        for tilts in ((0., 0., 0.), (20., 3., -8.), (-18., 6., 7.)):
            for periodic in ((True,)*3, (True, False, True), (False,)*3):
                cell = Cell((15., 16., 17.), tilts, periodic)
                x = (rng.uniform(-.7, 1.2, (14, 3))+rng.integers(-4, 5, (14, 3))*periodic)@np.array(cell.vectors)
                self.compare(State(range(14), (1.,)*14, x, np.zeros_like(x), cell), self.model())

    def test_alloy_fs_and_null_element_mapping(self):
        base = self.model()
        for density in ((base.density[0], tuple(1.4*x for x in base.density[0])),
                        tuple(tuple((k+1)*x for x in base.density[0]) for k in range(4))):
            model = EAM(('X', 'Y'), (base.embedding[0], tuple(.6*x for x in base.embedding[0])),
                        density, ((0.,)*31,)*3, .1, .1, 3., type_elements=((1, 'X'), (2, 'Y'), (9, None)), array_backend='numpy')
            s = State(range(4), (1.,)*4, ((0., 0., 0.), (1.3, .1, 0.), (.6, 1.5, .2), (0., 0., 0.)),
                      ((0., 0., 0.),)*4, Cell((9.,)*3), types=(1, 2, 1, 9))
            actual = self.compare(s, model)
            np.testing.assert_array_equal(actual.forces[-1], 0.)

    def test_endpoint_extrapolation_and_isolated_sites(self):
        from matterweave.array_eam import _ArrayTable
        model = self.model()
        for table in (model._embedding[0], model._density[0]):
            x = np.array((-.3, 0., .025, .1, table.spacing*(len(table.values)-1), table.spacing*len(table.values)+.5))
            a, b = _ArrayTable(table).at(x)
            expected = np.array([table.at(float(value)) for value in x])
            np.testing.assert_allclose(a, expected[:, 0], atol=1e-13)
            np.testing.assert_allclose(b, expected[:, 1], atol=1e-13)
        s = State((1,), (1.,), ((0., 0., 0.),), ((0., 0., 0.),), Cell((8.,)*3))
        self.compare(s, model)

    def test_strict_cutoff_and_file_backend_selection(self):
        from matterweave.array_eam import _ArrayEAM
        from matterweave.native import potential_from_spec
        model = replace(self.model(), embedding=((0.,)*101,), pair=((1.,)*31,))
        for distance, expected in ((np.nextafter(3., 0.), 1/np.nextafter(3., 0.)), (3., 0.), (np.nextafter(3., 4.), 0.)):
            a = _ArrayEAM(model, (1, 1))(np.array(((0., 0., 0.), (distance, 0., 0.))), Cell((8.,)*3), True)
            self.assertAlmostEqual(a.energy, expected, places=14)
        with TemporaryDirectory() as directory:
            path = Path(directory)/'small.eam'
            path.write_text('synthetic\n1 1. 1. FCC\n5 .1 5 .1 .4\n'+' '.join(map(str, [0., 1., 4., 9., 16.]+[0.]*5+[4., 3., 2., 1., 0.]))+'\n')
            model = potential_from_spec(dict(style='eam', file=str(path), format='funcfl', element='Cu', array_backend='numpy', skin=.4))
            self.assertEqual(model.array_backend, 'numpy')
            self.assertEqual(model.skin, .4)

    def test_cached_candidates_rebuild_after_motion_and_cell_change(self):
        from matterweave.array_eam import _ArrayEAM
        model = self.model()
        s = State((1, 2), (1., 1.), ((0., 0., 0.), (3.4, 0., 0.)), ((0., 0., 0.),)*2, Cell((10.,)*3))
        kernel = _ArrayEAM(model, s.types)
        for displacement, length in ((0., 10.), (-.05, 10.), (-.6, 10.), (-.6, 9.)):
            x = np.array(s.positions); x[1, 0] += displacement
            current = replace(s, positions=x, cell=Cell((length,)*3))
            expected = evaluate(current, (model,), virial=True)
            actual = kernel(x, current.cell, True)
            np.testing.assert_allclose(actual.forces, expected.forces, atol=1e-11)
            self.assertAlmostEqual(actual.energy, expected.energy, places=11)

    def test_exact_restart_for_nve_npt_and_langevin(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint, restart
        rng = np.random.default_rng(34109)
        x = np.array(((0., 0., 0.), (1.5, 0., 0.), (0., 1.5, 0.), (1.5, 1.5, 0.)))
        v = rng.normal(0., .1, x.shape); v -= v.mean(axis=0)
        controls = ({}, dict(npt=IsotropicNPT(.1, .01, .3, 5., tchain=3, pchain=3, extra_dof=3)),
                    dict(thermostat=Langevin(.1, .3, 7319, zero=True)),
                    dict(thermostat=Langevin(.1, .3, 7319, zero=True, extra_dof=3)))
        for cell in (Cell((8.,)*3), Cell((8.,)*3, (.1, .2, .05))):
            for control in controls:
                if cell.tilts != (0., 0., 0.) and 'npt' in control:
                    continue
                frames = list(periodic_md(x, v, cell, potentials=(self.model(),), steps=45, dt=.0005, pressure=True, **control))
                with TemporaryDirectory() as folder:
                    path = Path(folder)/'phase.npz'
                    save_checkpoint(path, frames[19])
                    repeated = list(restart(path, steps=26, pressure=True))
                for a, b in zip(repeated, frames[19:], strict=True):
                    for key in ('positions', 'velocities', 'forces'):
                        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
                    self.assertEqual(a.potential_energy, b.potential_energy)
                    self.assertEqual(a.pressure_tensor, b.pressure_tensor)
                    self.assertEqual(a.settings.potentials[0].array_backend, 'numpy')

    def test_overlap_unknown_types_and_cutoff_are_rejected(self):
        from matterweave.array_eam import _ArrayEAM
        model = self.model()
        for x, cell, types in ((np.zeros((2, 3)), Cell((8.,)*3), (1, 1)),
                               (np.array(((0., 0., 0.), (1., 0., 0.))), Cell((8.,)*3), (1, 2)),
                               (np.array(((0., 0., 0.), (1., 0., 0.))), Cell((5.,)*3), (1, 1))):
            with self.assertRaises(ValueError):
                _ArrayEAM(model, types)(x, cell, True)

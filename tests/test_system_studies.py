"""Analytic geometry and thermal conventions used by the new system studies."""

from unittest import TestCase, skipUnless

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from benchmarks.system_studies import (KB, build_system, chain_coordinates,
        polymer_observations, rdf_normalization, water_observations)
    from benchmarks.analyze_system_studies import interval
    from matterweave.array_md import periodic_md


@skipUnless(np is not None, 'requires NumPy array extra')
class StudyObservations(TestCase):
    def test_four_parent_interval_uses_between_parent_scatter(self):
        result = interval([1., 2., 3., 4.])
        self.assertAlmostEqual(result['mean'], 2.5)
        self.assertAlmostEqual(result['standard_error'], np.sqrt(5/3)/2)
        self.assertAlmostEqual(result['high']-result['mean'], 3.182446305284263*np.sqrt(5/3)/2)
        with self.assertRaises(ValueError):
            interval([1.]*300)  # A long trace is not 300 independent parents.

    def test_periodic_straight_chain_has_analytic_gyration(self):
        # Eight equally spaced beads: Rg^2=(n^2-1)*b^2/12.
        x = np.zeros((8, 3)); x[:, 0] = np.arange(8)*.8+3.7
        lengths = np.array([5., 5., 5.])
        wrapped = x % lengths
        values = polymer_observations(wrapped, lengths)
        self.assertAlmostEqual(values['rg2'], (8**2-1)*.8**2/12)
        self.assertAlmostEqual(values['end_to_end2'], (7*.8)**2)
        self.assertAlmostEqual(values['bond_length'], .8)
        np.testing.assert_allclose(chain_coordinates(x, lengths),
                                   chain_coordinates(wrapped, lengths), atol=2e-15)

    def test_directed_water_bond_and_periodic_geometry(self):
        shape = np.array([[0., 0., 0.], [1., 0., 0.], [-1/3, np.sqrt(8)/3, 0.]])
        x = np.concatenate((shape, shape+[2.8, 0., 0.]))+[8., 2., 2.]
        lengths = np.array([10., 10., 10.])
        result = water_observations(x % lengths, lengths)
        self.assertAlmostEqual(result['coordination'], 1.)
        self.assertAlmostEqual(result['hbonds'], .5)
        self.assertLess(result['rigid_error'], 2e-15)

    def test_finite_particle_rdf_integrates_unordered_pair_count(self):
        edges = np.linspace(0., 2., 21)
        normalized_counts = rdf_normalization(4, 100., edges)
        self.assertAlmostEqual(normalized_counts.sum(), 6*(4*np.pi/3*2**3)/100.)

    def test_initial_temperature_uses_removed_com_and_rigid_modes_once(self):
        for family, target in (('polymer', .8), ('water', 300.)):
            args = build_system(family, 4, target, 202612061)
            frame = next(periodic_md(**args, steps=0))
            count = len(frame.positions)
            scale = 1. if family == 'polymer' else KB
            temperature = 2*frame.kinetic_energy/(3*count-frame.removed_dof)/scale
            self.assertAlmostEqual(temperature, target, places=8)
            np.testing.assert_allclose(np.average(frame.velocities, axis=0,
                weights=args['masses']), 0., atol=1e-12)
            if family == 'water':
                self.assertEqual(frame.removed_dof, 3*64+3)

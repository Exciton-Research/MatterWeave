"""Analytic geometry, topology and units for the fresh material studies."""

from unittest import TestCase, skipUnless

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from benchmarks.materials_campaign import (DIAMOND, build_system, lattice,
        observations, salt_observations, shuffled_chains, tetrahedral_order)
    from matterweave.array_md import periodic_md
    from benchmarks.analyze_materials_campaign import decision, size_contrast


@skipUnless(np is not None, 'requires NumPy')
class MaterialPreparations(TestCase):
    def test_shared_seed_sensitivity_covers_negative_size_correlation(self):
        result = size_contrast([1., 2., 3., 4.], [4., 3., 2., 1.])
        self.assertAlmostEqual(result['mean'], 0.)
        self.assertLess(result['low'], result['registered_interval']['low'])
        self.assertEqual(result['low'], result['paired_sensitivity_interval']['low'])
        self.assertEqual(result['high'], result['paired_sensitivity_interval']['high'])

    def test_zero_inclusion_is_not_a_practical_margin_check(self):
        self.assertEqual(decision(dict(low=-.06, high=.06), .05)['status'], 'inconclusive')
        result = decision(dict(low=.01, high=.04), .05)
        self.assertEqual(result['status'], 'within_margin')
        self.assertTrue(result['excludes_zero'])
        self.assertEqual(decision(dict(low=.06, high=.09), .05)['status'], 'beyond_margin')

    def test_tail_swaps_preserve_occupancy_and_bond_length(self):
        for side in (4, 8):
            x, accepted = shuffled_chains(side, np.random.default_rng(7741), 100)
            self.assertGreater(accepted, 0)
            self.assertEqual(len(set(map(tuple, x))), side**3)
            delta = np.diff(x.reshape(-1, 8, 3), axis=1)
            delta -= side*np.rint(delta/side)
            np.testing.assert_array_equal(np.sum(delta*delta, axis=2), 1.)

    def test_diamond_has_analytic_tetrahedral_order(self):
        x = lattice(2, 5.43, DIAMOND)
        q, coordination = tetrahedral_order(x, np.full(3, 10.86))
        self.assertAlmostEqual(q, 1., places=14)
        self.assertEqual(coordination, 4.)

    def test_salt_order_distinguishes_a_lattice_from_a_uniform_sample(self):
        args, _ = build_system('salt', 3, 1083., 88)
        ordered = salt_observations(args['positions'], args['box'], args['types'], 3)
        self.assertAlmostEqual(ordered['crystal_order'], 1., places=14)
        random = np.random.default_rng(444).uniform(size=(216, 3))*args['box']
        disordered = salt_observations(random, args['box'], args['types'], 3)
        self.assertLess(disordered['crystal_order'], .03)

    def test_thermal_modes_and_reduced_units(self):
        for family, side, target in (('argon', 3, 89.85), ('water', 4, 300.), ('polymer', 4, .8)):
            args, _ = build_system(family, side, target, 7741)
            f = next(periodic_md(**args, steps=0))
            values = observations(f, family, side)
            self.assertAlmostEqual(values['temperature'], target, places=8)
            if family == 'polymer':
                self.assertNotIn('density_g_cm3', values)
                self.assertAlmostEqual(values['number_density_reduced'], .85)
            else:
                self.assertIn('density_g_cm3', values)

    def test_water_cutoff_controls_share_preparation(self):
        first, _ = build_system('water', 5, 300., 88)
        second, _ = build_system('water', 5, 300., 88, 'longcut')
        np.testing.assert_array_equal(first['positions'], second['positions'])
        np.testing.assert_array_equal(first['velocities'], second['velocities'])
        self.assertEqual(first['potentials'][0].alpha, .6)
        self.assertEqual(second['potentials'][0].cutoff, 7.5)
        self.assertLess(2*second['potentials'][0].cutoff, min(second['box']))

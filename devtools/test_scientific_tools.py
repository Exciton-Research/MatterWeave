#!/usr/bin/env python3
"""Analytic controls for correlation and MBAR overlap diagnostics."""

import unittest

try:import numpy as np
except ImportError:np=None

from benchmarks.fluid_free_energy import analyze_windows,inefficiency,overlap


@unittest.skipUnless(np is not None,'NumPy is optional')
class ScientificDiagnostics(unittest.TestCase):
    def test_identical_state_free_energy_and_fixed_common_sample_selection(self):
        windows=[dict(energy=[[0.,0.,0.] for _ in range(20)],kinetic=list(range(20)),structure=[1.]*20) for _ in range(3)]
        result=analyze_windows(windows,dict(temperature=1.),fixed_strides=[2,3,4])
        self.assertEqual(result['selected_counts'],[10,7,5])
        self.assertEqual(result['selected_strides'],[2,3,4])
        self.assertEqual(result['bar_per_particle'],0.)
        self.assertEqual(result['mbar_per_particle'],0.)

    def test_identical_ensembles_have_maximal_overlap(self):
        result=overlap(np.zeros((2,20)),(10,10),(0.,0.))
        np.testing.assert_allclose(result['matrix'],.5,atol=1e-14)
        self.assertAlmostEqual(result['spectral_gap'],1.,places=14)

    def test_disjoint_ensembles_have_zero_overlap(self):
        reduced=np.asarray([[0.]*10+[10000.]*10,[10000.]*10+[0.]*10])
        result=overlap(reduced,(10,10),(0.,0.))
        np.testing.assert_allclose(result['matrix'],np.eye(2),atol=1e-14)
        self.assertAlmostEqual(result['spectral_gap'],0.,places=14)

    def test_ar1_correlation_estimate_resolves_known_inefficiency(self):
        rng=np.random.default_rng(11);values=np.zeros(12000)
        for i in range(1,len(values)):values[i]=.8*values[i-1]+rng.normal()
        result=inefficiency(values[1000:]);expected=(1+.8)/(1-.8)
        self.assertLess(abs(result['g']/expected-1),.3)
        self.assertTrue(inefficiency([2.]*20)['constant'])
        self.assertEqual(inefficiency([1.,-1.]*20)['g'],1.)


if __name__=='__main__':unittest.main()

#!/usr/bin/env python3
"""Correlated stress transforms and guarded thermal fractions."""

import unittest

try:
    import numpy as np
except ImportError:
    np=None
if np is not None:
    from benchmarks.copper_precision_stress import fractions,fraction_shift,joint_covariance,stress_group
    from benchmarks.copper_precision_statistics import T15


@unittest.skipUnless(np is not None,'requires arrays extra')
class Stress(unittest.TestCase):
    def test_exact_shared_parent_fraction_is_not_assigned_independent_noise(self):
        x=np.linspace(-.4,.4,16)
        # B carries 40% of A's parent variation; C is constant. The
        # original fraction is exact within AB without pairing AB to CD.
        a=np.asarray([100+x,94+.4*x,90+0*x,96+.3*x])
        f=fractions(a)['volume_fractions']
        self.assertAlmostEqual(f['original']['mean'],.4)
        self.assertAlmostEqual(f['reverse']['mean'],.4)
        self.assertLess(f['original']['standard_error'],1e-8)
        shifts=fraction_shift(a,a+2.)
        for item in shifts.values():
            self.assertAlmostEqual(item['mean'],0.); self.assertLess(item['standard_error'],1e-8)
        cov=joint_covariance(a)
        self.assertEqual(cov[0,2],0.); self.assertGreater(cov[0,1],0.)

    def test_fraction_is_withheld_when_thermal_denominator_interval_touches_zero(self):
        a=np.zeros((4,16)); a[2]=np.linspace(-1.,1.,16)
        self.assertIsNone(fractions(a)['volume_fractions'])
        self.assertIsNone(fraction_shift(a,a+1))
        with self.assertRaises(ValueError): joint_covariance(np.zeros((4,8)))

    def test_pressure_interaction_and_residual_keep_paired_covariance(self):
        x=np.linspace(-.02,.02,16); a=np.zeros((4,4,16)); a[:,1,:]=np.asarray([100+x,95+x,90+2*x,95+2*x])
        p=np.asarray([0*x,1+x,4+2*x,1+x]); cauchy=a.sum(axis=1)
        result=stress_group(a,p,cauchy-.03,p+.02)
        c=result['cauchy']['contrasts']['interaction']['total']['estimate']
        g=result['green']['contrasts']['interaction']['total']['estimate']
        residual=result['green_minus_finite_second_piola']['contrasts']['total']['total']['estimate']
        self.assertAlmostEqual(c['mean'],0.)
        self.assertAlmostEqual(g['mean'],2.)
        expected=T15*np.sqrt(2*np.var(x,ddof=1)/16)
        self.assertAlmostEqual(g['halfwidth'],expected)
        self.assertAlmostEqual(residual['mean'],0.); self.assertLess(residual['halfwidth'],1e-10)


if __name__=='__main__': unittest.main()

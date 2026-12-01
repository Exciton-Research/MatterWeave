#!/usr/bin/env python3
"""Independent additive and mixed-response oracles for the two volume paths."""
from unittest import TestCase
import numpy as np
from benchmarks.copper_path_analysis import four_corner,elastic

class Paths(TestCase):
    def test_additive_response_has_no_path_interaction(self):
        v=np.arange(8,dtype=float);a=3*v;b=a+2;c=3*(v+10)+2;d=c-2
        r=four_corner(a,b,c,d)
        self.assertEqual(r['contrasts']['mixed_difference']['mean'],0.)
        self.assertAlmostEqual(r['contrasts']['mixed_difference']['standard_error'],0.,places=12)
        for path in ('original','reverse'):
            self.assertAlmostEqual(r['volume_fractions'][path]['mean'],30/32)
            self.assertAlmostEqual(r['variance_closure'][path]['summed_variance'],r['variance_closure'][path]['total_variance'])

    def test_mixed_term_has_known_interaction_and_pairing_variance(self):
        v=np.arange(8,dtype=float);a=3*v;b=4*v+2;c=4*(v+10)+2;d=3*(v+10)
        r=four_corner(a,b,c,d)
        self.assertAlmostEqual(r['contrasts']['mixed_difference']['mean'],10.)
        self.assertAlmostEqual(r['contrasts']['mixed_difference']['standard_error']**2,2*v.var(ddof=1)/8)
        self.assertAlmostEqual(r['contrasts']['temperature_at_cold_volume']['mean'],5.5)
        self.assertAlmostEqual(r['contrasts']['temperature_at_warm_volume']['mean'],15.5)
        self.assertAlmostEqual(r['volume_fractions']['original']['mean'],40/45.5)
        self.assertAlmostEqual(r['volume_fractions']['reverse']['mean'],30/45.5)
        self.assertEqual(r['covariance_of_state_means'][0][2],0.)

    def test_unresolved_total_withholds_fraction(self):
        v=np.arange(8,dtype=float);r=four_corner(v,v+1,v,v-1)
        self.assertIsNone(r['volume_fractions']['original']);self.assertIsNone(r['volume_fractions']['reverse'])
        with self.assertRaises(ValueError):four_corner(v[:7],v,v,v)

    def test_stress_sign_and_engineering_shear_conventions(self):
        self.assertEqual(elastic('simple_xy_shear',dict(pxy=-2),dict(pxy=2),.01),dict(C44=200.))
        self.assertEqual(elastic('isotropic',dict(pressure=-3),dict(pressure=3),.01),dict(B=100.))
        self.assertEqual(elastic('uniaxial_x',dict(pxx=-2,pyy=-1,pyz=0,pzz=-1),dict(pxx=2,pyy=1,pzz=1),.01),dict(C11=200.,C12=100.))

#!/usr/bin/env python3
"""Independent algebra and archive-integrity checks for the copper inference."""
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np
from benchmarks.copper_confirmation_analysis import contrasts, expansion, interval, stiffness, verify_case, analyze, describe


class Inference(TestCase):
    def test_shared_parent_covariance_closes_direct_total_variance(self):
        a = np.array([99., 102., 98., 103., 97., 105., 96., 100.])
        b = a*.8+np.array([1., -1., 2., 0., -2., 1., 3., -1.])
        c = np.array([62., 65., 61., 67., 63., 69., 60., 64.])
        result = contrasts(a, b, c)
        expected = (np.var(a, ddof=1)+np.var(c, ddof=1))/8
        self.assertAlmostEqual(result['summed_variance_GPa2'], expected)
        self.assertAlmostEqual(result['total_GPa']['standard_error']**2, expected)
        self.assertAlmostEqual(result['temperature_GPa']['standard_error']**2, np.var(b-a, ddof=1)/8)
        self.assertAlmostEqual(result['temperature_GPa']['mean']+result['volume_GPa']['mean'], result['total_GPa']['mean'])
        self.assertNotAlmostEqual(result['temperature_GPa']['standard_error']**2+result['volume_GPa']['standard_error']**2, expected)
        covariance = np.cov(np.array([a,b,c]), ddof=1)/8
        covariance[0,2] = covariance[2,0] = covariance[1,2] = covariance[2,1] = 0.
        means = np.array([a.mean(), b.mean(), c.mean()])
        def fraction(v): return (v[2]-v[1])/(v[2]-v[0])
        gradient = np.array([(fraction(means+np.eye(3)[i]*1e-4)-fraction(means-np.eye(3)[i]*1e-4))/2e-4 for i in range(3)])
        self.assertAlmostEqual(result['volume_fraction']['standard_error']**2, gradient@covariance@gradient, places=9)

    def test_ratio_is_withheld_near_zero_and_not_clipped_for_opposing_contributions(self):
        a = np.arange(8.)+100
        self.assertIsNone(contrasts(a, a-5, a[::-1])['volume_fraction'])
        result = contrasts(a, a+10, a-10)
        self.assertGreater(result['volume_fraction']['mean'], 1.)
        with self.assertRaises(ValueError): interval([1.]*7)

    def test_hooke_slopes_and_log_expansion(self):
        h = .005; values = {}
        for sign in (-1,1):
            values['uniaxial_x',sign] = dict(pxx=-170*h*sign, pyy=-120*h*sign, pzz=-120*h*sign)
            values['simple_xy_shear',sign] = dict(pxy=-75*h*sign)
            values['isotropic',sign] = dict(pressure=-3*(410/3)*h*sign)
        measured = stiffness(values,h)
        np.testing.assert_allclose([measured[k] for k in ('C11','C12','C44','B')], [170,120,75,410/3])
        result = expansion(np.ones(8)*3.6, np.ones(8)*3.6*np.exp(300*17e-6), 300)
        self.assertAlmostEqual(result['mean'],17e-6)
        self.assertAlmostEqual(result['standard_error'],0.)

    def test_archive_checks_original_bytes_in_compressed_initial_state(self):
        with TemporaryDirectory() as temp:
            root=Path(temp); payload=b'{"x": [1, 2]}\n'
            (root/'initial.json.gz').write_bytes(gzip.compress(payload,mtime=0))
            (root/'complete.json').write_text(json.dumps(dict(name='case',sha256={'initial.json':hashlib.sha256(payload).hexdigest()})))
            self.assertEqual(verify_case(root)['name'],'case')
            (root/'initial.json.gz').write_bytes(gzip.compress(b'changed',mtime=0))
            with self.assertRaises(ValueError): verify_case(root)

    def test_pilot_and_incomplete_cohort_are_rejected(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'environment.json').write_text(json.dumps(dict(pilot=True,settings={})))
            with self.assertRaisesRegex(ValueError,'pilots'): analyze(root)
            from benchmarks.copper_confirmation import PROTOCOL
            p=json.loads(PROTOCOL.read_text())
            (root/'environment.json').write_text(json.dumps(dict(pilot=False,settings=p)))
            (root/'npt-collection.json').write_text(json.dumps(dict(failed=0,planned=48,cases=[])))
            with self.assertRaisesRegex(ValueError,'every planned'): analyze(root)

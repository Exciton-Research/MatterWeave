"""Seed counts, paired sensitivity and uncertainty scope in the follow-up."""

from unittest import TestCase, skipUnless

try:
    import numpy as np
except ImportError:
    np=None

if np is not None:
    from benchmarks.analyze_materials_followup import interval,independent,size_contrast


@skipUnless(np is not None,'requires NumPy')
class FollowupIntervals(TestCase):
    def test_student_width_uses_actual_fixed_group_count(self):
        for n,t in ((4,3.182446305284263),(16,2.131449545559323)):
            x=np.arange(n,dtype=float)
            result=interval(x)
            expected=t*x.std(ddof=1)/np.sqrt(n)
            self.assertAlmostEqual(result['high']-result['mean'],expected)
            self.assertEqual(result['groups'],n)

    def test_incomplete_and_nonfinite_groups_are_rejected(self):
        for x in ([1,2,3],np.arange(15),[1,2,3,np.nan]):
            with self.assertRaises(ValueError):interval(x)
            with self.assertRaises(ValueError):independent(x,[1,2,3,4])

    def test_size_envelope_covers_both_dependence_assumptions(self):
        a=np.arange(16,dtype=float)
        for b in (a+2,2-a):
            result=size_contrast(a,b)
            for key in ('registered_interval','paired_sensitivity_interval'):
                self.assertLessEqual(result['low'],result[key]['low'])
                self.assertGreaterEqual(result['high'],result[key]['high'])

    def test_distinct_native_source_groups_are_not_paired(self):
        result=independent([1,2,3,4],[4,3,2,1])
        self.assertAlmostEqual(result['mean'],0)
        self.assertAlmostEqual(result['standard_error'],np.sqrt(5/6))
        self.assertEqual(result['groups'],[4,4])

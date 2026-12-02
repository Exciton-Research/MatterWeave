"""Independent covariance and ratio checks for the component interpretation."""

from unittest import TestCase,skipUnless

try:
    import numpy as np
except ImportError:
    np=None
if np is not None:
    from benchmarks.copper_ensemble_statistics import component_paths,diagnostic_interval


@skipUnless(np is not None,'requires arrays extra')
class EnsembleStatistics(TestCase):
    def test_paired_component_covariance_matches_direct_parent_contrast(self):
        r=np.arange(8,dtype=float);a=np.empty((4,2,8))
        a[0]=[10+r,4-r];a[1]=[13+2*r,3-1.5*r]
        a[2]=[9+.3*r,2+.1*r];a[3]=[11+.2*r,3-.1*r]
        result=component_paths(a,('affine','fluctuation'))
        change=a[1].sum(axis=0)-a[0].sum(axis=0)
        row=result['contrasts']['temperature_at_cold_volume']
        self.assertAlmostEqual(row['total']['mean'],change.mean())
        self.assertAlmostEqual(row['total']['standard_error']**2,change.var(ddof=1)/8)
        self.assertLess(row['covariance_of_component_changes'][0][1],0.)
        for row in result['contrasts'].values():
            self.assertAlmostEqual(row['variance_closure']['component_sum'],row['variance_closure']['direct_total'])

    def test_component_shares_are_not_clipped_or_given_a_wrong_denominator(self):
        a=np.array([[[10.]*8,[4.]*8],[[13.]*8,[3.]*8],[[11.]*8,[1.]*8],[[12.]*8,[2.]*8]])
        row=component_paths(a,('affine','fluctuation'))['contrasts']['temperature_at_cold_volume']
        self.assertEqual(row['total']['mean'],2.)
        self.assertEqual(row['shares_of_total_change']['affine']['mean'],1.5)
        self.assertEqual(row['shares_of_total_change']['fluctuation']['mean'],-.5)
        a[1,1]=1.;row=component_paths(a,('affine','fluctuation'))['contrasts']['temperature_at_cold_volume']
        self.assertEqual(row['total']['mean'],0.)
        self.assertTrue(all(x is None for x in row['shares_of_total_change'].values()))

    def test_diagnostic_requires_the_whole_interval_inside_the_margin(self):
        self.assertTrue(diagnostic_interval([0.]*8,.2)['within_margin'])
        result=diagnostic_interval([-.8,-.6,-.4,-.2,.2,.4,.6,.8],.2)
        self.assertEqual(result['estimate']['mean'],0.)
        self.assertFalse(result['within_margin'])
        with self.assertRaises(ValueError):diagnostic_interval([0.]*7,.2)
        with self.assertRaises(ValueError):diagnostic_interval([0.]*8,0.)

    def test_incomplete_component_cohort_is_rejected(self):
        for a in (np.zeros((4,2,7)),np.full((4,2,8),np.nan)):
            with self.assertRaises(ValueError):component_paths(a,('affine','fluctuation'))

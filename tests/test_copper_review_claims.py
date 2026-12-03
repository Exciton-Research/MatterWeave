"""Regression for the reviewed paper's zero-spanning Mishin D interval."""

import importlib.util
import json
from pathlib import Path
from unittest import TestCase, skipUnless

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('copper_review', ROOT/'paper/generate_copper_review.py')
review = importlib.util.module_from_spec(spec); spec.loader.exec_module(review)


class CopperReviewClaims(TestCase):
    @skipUnless(np is not None, 'requires arrays extra')
    def test_original_parent_residuals_distinguish_A_and_D(self):
        from benchmarks.copper_confirmation_analysis import interval
        report = json.loads((ROOT/'benchmarks/results/copper-ensemble/analysis.json').read_text())
        rows = {r['condition']['corner']: r for r in report['conditions'] if r['condition']['model'] == 'mishin'}
        for corner, expected in (('A', 'excludes zero'), ('D', 'includes zero')):
            original = rows[corner]['method_minus_strain']['energy']
            repeated = interval(original['replicas'])
            self.assertEqual(repeated, original)
            self.assertGreater(repeated['mean'], 0.)
            self.assertEqual(review.decision(repeated), expected)
        self.assertLess(rows['D']['method_minus_strain']['energy']['lower'], 0.)

    def test_touching_zero_and_rounding_do_not_create_a_detection(self):
        for bounds in ((0., .3), (-.3, 0.), (-1e-12, .3), (-.3, 1e-12)):
            self.assertEqual(review.decision(dict(zip(('lower', 'upper'), bounds))), 'includes zero')
        for bounds in ((1e-12, .3), (-.3, -1e-12)):
            self.assertEqual(review.decision(dict(zip(('lower', 'upper'), bounds))), 'excludes zero')

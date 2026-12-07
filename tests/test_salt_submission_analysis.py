#!/usr/bin/env python3
"""Independent numerical reference and incomplete-authorship gate checks."""

from copy import deepcopy
from math import sqrt
from unittest import TestCase, skipUnless

from paper.generate_salt_submission import PACKAGE, load, missing_metadata

try:
    import numpy
    import scipy
except ImportError:
    scientific_dependencies = False
else:
    scientific_dependencies = True
    from benchmarks.analyze_salt_submission import bonferroni


class SubmissionAnalysis(TestCase):
    @skipUnless(scientific_dependencies, 'requires NumPy and SciPy')
    def test_two_state_interval_against_tabulated_student_critical_value(self):
        result = bonferroni([1., 2., 3., 4.], 2, .05)
        half = 4.176534846104503*sqrt(5/12)
        self.assertAlmostEqual(result['mean'], 2.5, places=14)
        self.assertAlmostEqual(result['low'], 2.5-half, places=12)
        self.assertAlmostEqual(result['high'], 2.5+half, places=12)
        self.assertEqual(result['groups'], 4)

    def test_confirmation_flags_cannot_replace_missing_authors_and_rights(self):
        metadata = deepcopy(load(PACKAGE/'authors.json'))
        metadata.update(authors=[], corresponding_author_email=None,
                        software_license=None, data_license=None)
        for key, value in tuple(metadata.items()):
            if type(value) is bool:
                metadata[key] = True
        missing = missing_metadata(metadata)
        self.assertIn('Author names, order and affiliations', missing)
        self.assertIn('Corresponding-author email', missing)
        self.assertIn('Confirmed software reuse license', missing)
        self.assertIn('Confirmed dataset reuse license', missing)

"""Protocol separation and unchanged physical state at refined restarts."""

import json
from pathlib import Path
from unittest import TestCase, skipUnless

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from benchmarks.materials_followup import PRECISION, SALT, jobs


@skipUnless(np is not None, 'requires NumPy')
class MaterialFollowupDesign(TestCase):
    def test_fixed_counts_and_disjoint_fresh_seeds(self):
        tasks = jobs(Path('out'),Path('Si.sw'),Path('parents'))
        self.assertEqual(len(tasks),96)
        self.assertEqual(sum(j['family']=='argon' for j in tasks),32)
        self.assertEqual(sum(j['family']=='polymer' for j in tasks),32)
        self.assertEqual(sum(j['family']=='silicon' for j in tasks),16)
        self.assertEqual(sum(j['kind']=='salt' for j in tasks),16)
        fresh = set(j['seed'] for j in tasks if j['kind']=='fresh')
        old = set(json.loads(SALT.read_text())['seeds'])
        self.assertFalse(fresh & old)

    def test_prior_margins_and_refined_resolution_are_preserved(self):
        p=json.loads(PRECISION.read_text());s=json.loads(SALT.read_text())
        self.assertEqual(p['analysis']['polymer_window_margin_sigma2'],.05)
        self.assertEqual(p['analysis']['polymer_size_margin_sigma2'],.10)
        self.assertEqual(p['analysis']['argon_reference_pressure_margin_reduced'],.08)
        self.assertEqual(s['salt']['mesh_per_side'],24)
        self.assertNotIn('hot_time',s['salt'])
        self.assertEqual(s['design']['new_independent_native_parents'],0)
        self.assertEqual(s['salt']['warm']+s['design']['native_parent_age_ps'],12.)

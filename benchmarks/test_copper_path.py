#!/usr/bin/env python3
"""Frozen follow-up case coverage and conditional volume-path construction."""
import json
from collections import Counter
from unittest import TestCase
from benchmarks.copper_path import PROTOCOL,cases,settings,pair_commands

class Design(TestCase):
    def test_complete_cases_distinct_names_and_declared_duration(self):
        p=json.loads(PROTOCOL.read_text());rows=cases(p)
        self.assertEqual(len(rows),p['expected']['total_per_engine'])
        self.assertEqual(len({r['name'] for r in rows}),len(rows))
        self.assertEqual(dict(Counter(r['phase'] for r in rows)),{k:p['expected'][k] for k in ('primary','robust_roots','robust_branches')})
        self.assertEqual(sum(settings(r,p)[r['ensemble'].lower()]['duration_ps'] for r in rows),p['expected']['duration_ps_per_engine'])
        self.assertTrue(set(p['recordings']) <= {r['name'] for r in rows})

    def test_all_stress_corners_and_eight_parents(self):
        rows=cases(json.loads(PROTOCOL.read_text()))
        for campaign in ('stress','large','mishin'):
            chosen=[r for r in rows if r['campaign']==campaign and r.get('response')=='prestress']
            self.assertEqual(len(chosen),32)
            for t in (300,600):
                for v in (300,600):
                    group=[r for r in chosen if r['target']==t and r['reference_temperature']==v]
                    self.assertEqual({r['replica'] for r in group},set(range(8)))
                    self.assertTrue(all(r['amount']==0 for r in group))

    def test_variants_hold_parent_volume_and_initial_seed(self):
        p=json.loads(PROTOCOL.read_text());rows=cases(p)
        chosen=[r for r in rows if r['campaign']=='convergence' and r['ensemble']=='NVT']
        for baseline in {r['baseline_case'] for r in chosen}:
            group=[r for r in chosen if r['baseline_case']==baseline]
            self.assertEqual(len(group),3)
            self.assertEqual(len({r['root_name'] for r in group}),1)
            self.assertEqual(len({r['bath_seed'] for r in group}),1)
            self.assertTrue(all(r['parent_archive']=='baseline' for r in group))
        self.assertEqual(pair_commands('/tmp/Cu',dict(format='setfl')),['pair_style eam/alloy','pair_coeff * * "/tmp/Cu" Cu'])

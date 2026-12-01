#!/usr/bin/env python3
"""Curated observation integrity and reverse-volume movie labels."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from benchmarks.publish_copper_path import check_artifacts,title
from benchmarks.research_followup import digest

class Publication(TestCase):
    def test_changed_observation_is_rejected(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);p=folder/'observations';p.write_bytes(b'original bytes\n')
            entries={p.name:digest(p)};check_artifacts(folder,entries)
            p.write_bytes(b'changed bytes\n')
            with self.assertRaises(ValueError):check_artifacts(folder,entries)

    def test_cooling_retains_warm_volume_label_and_unstrained_is_not_unstressed(self):
        base=dict(particles=864,target=300,reference_temperature=600,amount=.005)
        self.assertIn('V600',title(dict(case=base)))
        text=title(dict(case=dict(base,response='prestress',amount=0.)))
        self.assertIn('unstrained cell',text);self.assertNotIn('unstressed',text)

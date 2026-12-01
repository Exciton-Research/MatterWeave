#!/usr/bin/env python3
"""Original-byte preservation and independently checked archive trial receipts."""
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from benchmarks.publish_copper_confirmation import copy_original, original_digest, verify_controls
from benchmarks.copper_confirmation_analysis import verify_case


class Archive(TestCase):
    def test_compressed_originals_remain_verifiable_and_tampering_is_detected(self):
        with TemporaryDirectory() as temp:
            root=Path(temp); source=root/'source'; target=root/'published'; source.mkdir()
            originals={'initial.json':b'{"phase": [1, 2, 3]}\n','lammps/system.data':b'original data\n\n1 1 1.5\n',
                       'lammps/screen.txt':b'original console with  spaces\n','run.json':b'{"dt": 0.002}\n'}
            hashes={}
            for name,payload in originals.items():
                path=source/name;path.parent.mkdir(exist_ok=True);path.write_bytes(payload)
                copy_original(path,target/name);hashes[name]=hashlib.sha256(payload).hexdigest()
                self.assertEqual(original_digest(target/name),hashes[name])
            (target/'complete.json').write_text(json.dumps(dict(name='case',sha256=hashes)))
            self.assertEqual(verify_case(target)['name'],'case')
            path=target/'lammps/system.data.gz'
            path.write_bytes(gzip.compress(b'changed original data',mtime=0))
            with self.assertRaisesRegex(ValueError,'digest differs'):verify_case(target)

    def test_movie_labels_distinguish_heating_paths_at_the_same_temperature(self):
        from benchmarks.publish_copper_confirmation import movie_title
        case=dict(particles=864,target=600,reference='own_npt_volume',amount=.005)
        warm=movie_title(dict(ensemble='NVT',case=case))
        fixed=movie_title(dict(ensemble='NVT',case=dict(case,reference='cold_npt_volume',reference_temperature=300)))
        self.assertIn('V600',warm)
        self.assertIn('V300',fixed)
        self.assertIn('600 K',fixed)
        self.assertNotEqual(warm,fixed)

    def test_control_aggregate_must_equal_every_trial_receipt(self):
        with TemporaryDirectory() as temp:
            root=Path(temp);trial=root/'00-trial';trial.mkdir()
            payload=b'step,total\n0,1.2\n'
            (trial/'observations.csv').write_bytes(payload)
            receipt=dict(steps=20,source_sha256={'observations.csv':hashlib.sha256(payload).hexdigest()})
            (trial/'result.json').write_text(json.dumps(receipt))
            (root/'results.json').write_text(json.dumps(dict(planned=1,cases=[receipt])))
            verify_controls(root,1)
            with self.assertRaisesRegex(ValueError,'incomplete'):verify_controls(root,2)
            changed=dict(receipt,steps=21)
            (root/'results.json').write_text(json.dumps(dict(planned=1,cases=[changed])))
            with self.assertRaisesRegex(ValueError,'inconsistent'):verify_controls(root,1)
            (root/'results.json').write_text(json.dumps(dict(planned=1,cases=[receipt])))
            (trial/'observations.csv').write_bytes(b'changed\n')
            with self.assertRaisesRegex(ValueError,'changed'):verify_controls(root,1)

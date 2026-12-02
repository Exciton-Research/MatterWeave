"""Archival controls preserve failed and incomplete evidence without inference."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

try:
    import numpy as np
except ImportError:
    np = None
if np is not None:
    from benchmarks.publish_copper_ensemble import check_artifacts, complete_collection, store_original


@skipUnless(np is not None, 'requires arrays extra')
class EnsembleArchive(TestCase):
    def test_lossless_storage_and_duplicate_protection(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp); source = folder/'source'; dest = folder/'dest'; source.mkdir(); dest.mkdir()
            original = b'LAMMPS observations\n0 -1234.56789012345\n'
            (source/'screen.txt').write_bytes(original); artifacts = {}; storage = {}
            store_original(source, dest, Path('screen.txt'), artifacts, storage)
            self.assertEqual(gzip.decompress((dest/'screen.txt.gz').read_bytes()), original)
            check_artifacts(dest, artifacts, storage)
            with self.assertRaisesRegex(ValueError, 'Refuse to replace'):
                store_original(source, dest, Path('screen.txt'), artifacts, storage)
            (dest/'screen.txt.gz').write_bytes(gzip.compress(original+b'changed'))
            with self.assertRaisesRegex(ValueError, 'original differs'):
                check_artifacts(dest, artifacts, storage)

    def test_partial_success_cannot_be_published(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'collection.json').write_text(json.dumps(dict(planned=224, completed=223, failed=1, cases=[])))
            with self.assertRaisesRegex(ValueError, 'All 224 successful'):
                complete_collection(folder)

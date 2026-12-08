"""Keep study-result publication separate from public package navigation."""

from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

try:
    import numpy
except ImportError:
    numpy = None

if numpy is not None:
    from benchmarks import copper_precision_completion as completion


@unittest.skipUnless(numpy is not None, 'requires arrays extra')
class PrecisionDocumentation(unittest.TestCase):
    def test_publishing_results_preserves_public_guides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'docs').mkdir()
            public = [root / 'README.md', root / 'docs/README.md',
                      root / 'docs/copper-precision-reporting.md']
            original = '# Package guide\n\nInstall · Run · Analyze\n'
            for path in public:
                path.write_text(original, encoding='utf-8')
            paper = root / 'papers'
            paper.mkdir()
            (paper / 'copper-precision-results.md').write_text('# Study results\n')
            media = root / 'media'
            media.mkdir()
            (media / 'verification.json').write_text('{"passed": true}')
            package = ModuleType('papers')
            package.__path__ = []
            generator = ModuleType('papers.generate_copper_precision')
            generator.verified = Mock(side_effect=[{'cases': [None] * 576},
                                                    {'cases': [None] * 32}])
            with patch.object(completion, 'ROOT', root), patch.dict(sys.modules, {
                'papers': package, 'papers.generate_copper_precision': generator,
            }):
                completion.documentation(root / 'results', paper, media)
            for path in public:
                self.assertEqual(path.read_text(encoding='utf-8'), original)
            report = (root / 'docs/copper-precision-results.md').read_text()
            self.assertTrue(report.startswith('# Study results\n'))
            self.assertIn('main-A.mp4', report)

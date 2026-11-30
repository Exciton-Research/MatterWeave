#!/usr/bin/env python3
"""Regression checks for archive isolation and documentation diagnostics."""

import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from devtools.ci import archive_fixtures
from devtools import check_docs
from devtools.generate_api import type_name


class ToolChecks(unittest.TestCase):
    def test_parameter_types_preserve_union_and_literal_details(self):
        from typing import Optional,Literal
        self.assertEqual(type_name(Optional[float]),'float | None')
        self.assertEqual(type_name(Literal['auto','all']),"Literal['auto', 'all']")
        self.assertEqual(type_name(tuple[float,...]),'tuple[float, ...]')

    def test_archive_rejects_escape_and_links(self):
        for name, kind in [('root/tests/../../escape', tarfile.REGTYPE),
                           ('root/tests/link', tarfile.SYMTYPE)]:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                folder = Path(temporary); archive = folder/'unsafe.tar.gz'
                with tarfile.open(archive, 'w:gz') as stream:
                    member = tarfile.TarInfo(name); member.type = kind
                    member.linkname = '../../escape'; stream.addfile(member, io.BytesIO())
                with self.assertRaises(ValueError): archive_fixtures(archive, folder/'out')
                self.assertFalse((folder/'escape').exists())

    def test_markdown_missing_anchor_and_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); (root/'docs').mkdir(); (root/'paper').mkdir()
            (root/'README.md').write_text('# Root\n[ok](docs/a.md#use-api)\n', encoding='utf-8')
            (root/'docs/a.md').write_text('# Use `API`\n# Use `API`\n[duplicate](#use-api-1)\n', encoding='utf-8')
            with patch.object(check_docs, 'ROOT', root):
                self.assertEqual(check_docs.check_links()['local_links'], 2)
                (root/'README.md').write_text('[bad](docs/a.md#missing)\n[bad](missing.md)', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'missing anchor'): check_docs.check_links()
                (root/'README.md').write_text('[parent](../)\n', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'outside standalone checkout'): check_docs.check_links()


if __name__ == '__main__': unittest.main()

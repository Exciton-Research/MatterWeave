#!/usr/bin/env python3
"""A failed or timed-out test module cannot produce a passing suite receipt."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from devtools.test_suite import run_module

class Deadlines(TestCase):
    def test_success_failure_and_deadline_remain_distinct(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);(folder/'tests').mkdir();(folder/'tests/__init__.py').write_text('')
            for name,body in [('good','pass'),('bad','self.fail("retained failure")'),('slow','import time;time.sleep(30)')]:
                (folder/f'tests/test_{name}.py').write_text('import unittest\nclass Case(unittest.TestCase):\n def test_case(self):\n  '+body+'\n')
            out=folder/'logs';out.mkdir()
            good=run_module('tests.test_good',folder,out,10.)
            bad=run_module('tests.test_bad',folder,out,10.)
            slow=run_module('tests.test_slow',folder,out,.5)
            self.assertEqual(good['status'],'passed');self.assertEqual(good['tests'],1)
            self.assertEqual(bad['status'],'failed');self.assertNotEqual(bad['exit_code'],0)
            self.assertIn('retained failure',(out/bad['log']).read_text())
            self.assertEqual(slow['status'],'timeout');self.assertNotEqual(slow['exit_code'],0)

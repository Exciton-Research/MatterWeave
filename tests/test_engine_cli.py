"""Exercise the new numerical options through the installed module entry point."""

import csv
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave.runfile import _parse


class RunOptions(TestCase):
    def test_force_modes_in_run_file(self):
        base = dict(version=1, positions=[[0., 0., 0.], [1.3, 0., 0.]], box=[8., 8., 8.])
        run = _parse(dict(base, potentials={'lennard_jones': dict(cutoff_mode='force_shift')}))
        self.assertEqual(run.potentials[0].cutoff_mode, 'force_shift')
        run = _parse(dict(base, potentials={'tabulated_pair': dict(radii=[1., 2.], energies=[1., 0.],
                     forces=[2., 0.], interpolation='hermite')}))
        self.assertEqual(run.potentials[0].interpolation, 'hermite')


@skipUnless(importlib.util.find_spec('numpy'), 'requires arrays extra')
class CommandLine(TestCase):
    def test_extended_energy_output_and_restart(self):
        with TemporaryDirectory() as tmp:
            source, checkpoint = Path(tmp)/'run.json', Path(tmp)/'run.npz'
            spec = dict(version=1, positions=[[0., 0., 0.], [1.3, 0., 0.]],
                        velocities=[[.1, 0., 0.], [-.1, 0., 0.]], box=[8., 8., 8.],
                        steps=3, potentials={}, nvt=dict(temperature=1., tdamp=.2))
            source.write_text(json.dumps(spec))
            def cli(*args):
                result = subprocess.run([sys.executable, '-m', 'matterweave', *map(str, args)],
                                        text=True, capture_output=True, timeout=15)
                self.assertEqual(result.returncode, 0, result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            first = cli('--input', source, '--extended-energy', '--checkpoint', checkpoint)
            rest = cli('--resume', checkpoint, '--steps', 2, '--extended-energy')
            self.assertEqual(first[-1], rest[0])
            self.assertAlmostEqual(float(first[0]['extended_energy']), .01)

    def test_malformed_checkpoint_is_readable_error(self):
        import numpy as np
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/'invalid.npz'
            np.savez(source, metadata='[]')
            result = subprocess.run([sys.executable, '-m', 'matterweave', '--resume', str(source)],
                                    text=True, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 2)
            self.assertNotIn('Traceback', result.stderr)
            self.assertIn('metadata', result.stderr)

    def test_protocol_restart_rejects_extended_energy_before_output(self):
        with TemporaryDirectory() as tmp:
            source, checkpoint = Path(tmp)/'stages.json', Path(tmp)/'stages.npz'
            source.write_text(json.dumps(dict(version=1, positions=[[0.,0.,0.]], box=[8.,8.,8.],
                velocities=[[1.,0.,0.]], potentials={}, stages=[
                    dict(name='nvt', steps=2, nvt=dict(temperature=1., tdamp=.2)),
                    dict(name='nve', steps=2)])))
            subprocess.run([sys.executable, '-m', 'matterweave', '--input', str(source), '--steps', '1',
                            '--checkpoint', str(checkpoint)], check=True, capture_output=True, timeout=15)
            result = subprocess.run([sys.executable, '-m', 'matterweave', '--resume', str(checkpoint),
                                     '--steps', '1', '--extended-energy'], text=True, capture_output=True, timeout=15)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, '')
            self.assertIn('single', result.stderr)

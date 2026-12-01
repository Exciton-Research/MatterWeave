"""Imported native potential files must remain usable after restart."""

import csv
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave.runfile import read_run
from matterweave.native import potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def write_funcfl(path):
    path.write_text('synthetic test potential\n1 1. 1. FCC\n5 1. 5 .5 2.\n'+
                    '0 1 4 9 16\n0 0 0 0 0\n4 3 2 1 0\n')


class RunFiles(TestCase):
    def test_relative_potential_file_resolution(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_funcfl(directory/'model.eam')
            spec = dict(version=1,positions=[[0.,0.,0.],[1.,0.,0.]],box=[8.]*3,
                potentials=[dict(style='eam',file='model.eam',format='funcfl',element='X')])
            source = directory/'run.json'
            source.write_text(json.dumps(spec))
            run = read_run(source)
            self.assertEqual(run.potentials[0].elements,('X',))
            self.assertNotIn('file',potential_spec(run.potentials[0]))


    def test_file_and_embedded_eam_accept_validated_backend_selection(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_funcfl(directory/'model.eam')
            for backend in ('reference', 'numpy'):
                descriptor = dict(style='eam', file='model.eam', format='funcfl', element='X', array_backend=backend)
                source = directory/'run.json'
                spec = dict(version=1, positions=[[0.,0.,0.],[1.,0.,0.]], box=[8.]*3, potentials=[descriptor])
                source.write_text(json.dumps(spec))
                run = read_run(source)
                self.assertEqual(run.potentials[0].array_backend, backend)
                embedded = potential_spec(run.potentials[0])
                self.assertNotIn('file', embedded)
                spec['potentials'] = [embedded]
                source.write_text(json.dumps(spec))
                self.assertEqual(read_run(source).potentials[0].array_backend, backend)
                embedded['array_backend'] = 'unsupported'
                source.write_text(json.dumps(spec))
                with self.assertRaisesRegex(ValueError, 'array_backend'):
                    read_run(source)


@skipUnless(np is not None,'requires arrays extra')
class Execution(TestCase):
    def test_protocol_checkpoint_embeds_external_tables(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import restart,save_checkpoint
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            table = directory/'model.eam'
            write_funcfl(table)
            spec = dict(version=1,positions=[[0.,0.,0.],[1.,0.,0.]],box=[8.]*3,
                potentials=[dict(style='eam',file='model.eam',format='funcfl',element='X')],
                stages=[dict(name='first',steps=4),dict(name='second',steps=4)])
            source = directory/'run.json'
            source.write_text(json.dumps(spec))
            run = read_run(source)
            self.assertNotIn('file',run.protocol['potentials'][0])
            full = list(run_protocol(run))
            checkpoint = directory/'run.npz'
            save_checkpoint(checkpoint,full[2])
            table.unlink()
            for actual,expected in zip(restart(checkpoint,steps=6),full[2:]):
                np.testing.assert_array_equal(actual.positions,expected.positions)
                np.testing.assert_array_equal(actual.forces,expected.forces)

    def test_charged_constrained_cli_restart(self):
        example = Path(__file__).resolve().parents[1]/'examples/native-charged-chain.json'
        with TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/'chain.npz'
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args)],
                    capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',example,'--extended-energy','--pressure','--temperature')
            first = cli('--input',example,'--steps',11,'--checkpoint',checkpoint,
                        '--extended-energy','--pressure','--temperature')
            rest = cli('--resume',checkpoint,'--steps',19,'--extended-energy','--pressure','--temperature')
            self.assertEqual(full,first+rest[1:])

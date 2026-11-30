"""Independent binary fixtures, particle metadata, trajectory cadence and imports."""

from dataclasses import replace
import json
from math import sqrt
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import MappingProxyType
from unittest import TestCase, skipUnless

from matterweave import (Cell, State, LammpsData, DCDWriter, write_dcd,
                        read_dcd, iter_dcd, read_dcd_header)

try:
    import numpy as np
except ImportError:
    np = None


def fixture(endian='<', cell=True, degrees=False):
    """Independent hand-built one-particle, two-frame CHARMM fixture."""
    def record(payload):
        mark = struct.pack(endian+'i', len(payload))
        return mark+payload+mark
    words = [2, 7, 3, 10, 0, 0, 0, 0, 0, .125, int(cell), 0, 0, 0, 0, 0, 0, 0, 0, 24]
    data = record(b'CORD'+struct.pack(endian+'9if10i', *words))
    data += record(struct.pack(endian+'i', 1)+b'Independent fixture'.ljust(80, b' '))
    data += record(struct.pack(endian+'i', 1))
    for frame in range(2):
        if cell:
            # a=4, b=5, c=6, gamma=60 degrees; alpha=beta=90.
            values = (4., 60. if degrees else .5, 5., 90. if degrees else 0., 90. if degrees else 0., 6.)
            data += record(struct.pack(endian+'6d', *values))
        for v in (frame+.25, -frame-.5, 1.125):
            data += record(struct.pack(endian+'f', v))
    return data


def system():
    return State((9, 2), (1., 2.), ((8.1, -4.7, .4), (1.1, .8, 1.2)),
                 ((.01, .02, 0.), (-.02, .01, .01)),
                 Cell((4., 5., 6.), (.2, .1, .15), (True, False, True)),
                 step=17, types=(2, 1), charges=(.1, -.1))


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


class DCDCoordinates(TestCase):
    def test_independent_endian_and_degree_fixtures(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'fixture.dcd'
            for endian in ('<', '>'):
                for degrees in (False, True):
                    path.write_bytes(fixture(endian, degrees=degrees))
                    frames = list(iter_dcd(path, masses=2., periodic=(True, False, True)))
                    h = read_dcd_header(path)
                    self.assertEqual((h.atom_count, h.frame_count, h.start, h.interval, h.last_step), (1, 2, 7, 3, 10))
                    self.assertEqual(h.endian, 'little' if endian == '<' else 'big')
                    self.assertEqual(h.titles, ('Independent fixture',))
                    self.assertEqual(h.dt, .125)
                    for i, frame in enumerate(frames):
                        self.assertEqual(frame.state.positions, ((i+.25, -i-.5, 1.125),))
                        self.assertEqual(frame.state.step, 7+3*i)
                        self.assertEqual(frame.state.velocities, ((0.,)*3,))
                        self.assertEqual(frame.state.cell.periodic, (True, False, True))
                        for actual, expected in zip(frame.state.cell.lengths, (4., 5*sqrt(.75), 6.)):
                            self.assertAlmostEqual(actual, expected, delta=2e-15)
                        self.assertAlmostEqual(frame.state.cell.tilts[0], 2.5, delta=1e-15)
                    self.assertEqual(read_dcd(path, frame=1, mass_by_type={1:2.}, periodic=(True, False, True)).state, frames[1].state)

    def test_writer_id_sort_wrapping_precision_and_counts(self):
        s = system()
        with TemporaryDirectory() as tmp:
            for endian in ('little', 'big'):
                for unwrap in (True, False):
                    path = Path(tmp)/(endian+str(unwrap)+'.dcd')
                    with DCDWriter(path, dt=.002, interval=3, unwrap=unwrap, endian=endian) as writer:
                        for step in (17, 20, 23):
                            writer.write(replace(s, step=step))
                            self.assertEqual(read_dcd_header(path).last_step, step)
                    frames = list(iter_dcd(path, template=s))
                    self.assertEqual(frames[-1].state.ids, (2, 9))
                    self.assertEqual(frames[0].state.masses, (2., 1.))
                    self.assertEqual(frames[0].state.types, (1, 2))
                    self.assertEqual(frames[0].state.charges, (-.1, .1))
                    self.assertEqual(frames[0].state.cell.periodic, s.cell.periodic)
                    for row, i in enumerate((1, 0)):
                        p = s.positions[i]
                        if not unwrap:
                            from math import floor
                            fractions = s.cell.fractional(p)
                            p = s.cell.cartesian(tuple(v-floor(v) if flag else v for v, flag in zip(fractions, s.cell.periodic)))
                        self.assertEqual(frames[0].state.positions[row], tuple(map(f32, p)))
                    self.assertEqual(read_dcd_header(path).frame_count, 3)
                    for a, b in zip(frames[0].state.cell.tilts, s.cell.tilts):
                        self.assertAlmostEqual(a, b, delta=1e-16)

    def test_template_origin_topology_and_missing_properties(self):
        s = system()
        origin = (2., -3., .5)
        template = LammpsData(s, MappingProxyType({'Bonds':((9, 2, 4),)}),
            MappingProxyType({'Bond Coeffs':(('4', '10', '1.2'),)}), (30, 40), origin, 'full')
        object.__setattr__(template, 'type_labels', MappingProxyType({'atom':{1:'A', 2:'B'}}))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'positions.dcd'
            world = replace(s, positions=tuple(tuple(a+b for a, b in zip(p, origin)) for p in s.positions))
            write_dcd(path, (world,))
            data = read_dcd(path, template=template)
            self.assertEqual(data.rows('Bonds'), ((1, 0, 4),))
            self.assertEqual(data.molecule_ids, (40, 30))
            self.assertEqual(data.coefficients, template.coefficients)
            self.assertEqual(data.type_number('atom', 'A'), 1)
            self.assertEqual(data.state.positions[0], tuple(f32(a+b)-b for a, b in zip(s.positions[1], origin)))
            self.assertEqual(data.state.velocities, ((0.,)*3,)*2)
            self.assertNotIn('step', data.run_fields())
            for options in ({}, {'masses':1., 'template':s}, {'template':replace(s, radii=(.1, .2))},
                            {'masses':(1.,)}, {'masses':(-1., 1.)}, {'masses':1., 'ids':(1, 1)},
                            {'mass_by_type':((1, 1.), (1, 2.))}, {'template':replace(s, ids=(1, 2)), 'charges':(0., 0.)}):
                with self.assertRaises(ValueError):
                    read_dcd(path, **options)

    def test_open_frames_fallback_and_explicit_boundaries(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'open.dcd'
            path.write_bytes(fixture(cell=False))
            data = read_dcd(path, masses=1.)
            self.assertIsNone(data.state.cell)
            fallback = Cell((4., 5., 6.), periodic=(False, True, False))
            self.assertEqual(read_dcd(path, masses=1., cell=fallback).state.cell, fallback)
            self.assertEqual(read_dcd(path, masses=1., cell=fallback, periodic=(False,)*3).state.cell.periodic, (False,)*3)
            with self.assertRaisesRegex(ValueError, 'require.*cell'):
                read_dcd(path, masses=1., periodic=(True,)*3)
            out = Path(tmp)/'written.dcd'
            write_dcd(out, (replace(system(), cell=None),))
            self.assertFalse(read_dcd_header(out).unit_cell)
            self.assertIsNone(read_dcd(out, masses=1.).state.cell)

    def test_malformed_records_limits_extensions_and_truncation(self):
        content = fixture()
        variants = [content[:i] for i in (0, 3, 15, 91, 105, 195, len(content)-1)]
        variants += [content+b'extra', content.replace(b'CORD', b'VELD'), content[:88]+b'bad!'+content[92:]]
        for offset, value in ((40, 1), (52, 1), (84, 0), (12, -1), (16, 0), (20, 9)):
            bad = bytearray(content)
            bad[offset:offset+4] = struct.pack('<i', value)
            variants.append(bytes(bad))
        # Independent malformed cell and nonfinite coordinate records.
        bad = bytearray(content); bad[200:208] = struct.pack('<d', -4.); variants.append(bytes(bad))
        bad = bytearray(content); bad[256:260] = struct.pack('<f', float('nan')); variants.append(bytes(bad))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad.dcd'
            for i, content in enumerate(variants):
                path.write_bytes(content)
                with self.subTest(case=i), self.assertRaises(ValueError):
                    list(iter_dcd(path, masses=1.))
            path.write_bytes(fixture())
            for options in ({'max_atoms':0}, {'max_atoms':False}, {'periodic':(1, 1, 1)}, {'origin':(0., 0.)}):
                with self.assertRaises(ValueError):
                    read_dcd(path, masses=1., **options)
            for frame in (-1, False, .5, 2):
                with self.assertRaises(ValueError):
                    read_dcd(path, masses=1., frame=frame)

    def test_writer_failures_preserve_valid_prefix_and_exclusive_output(self):
        s = system()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'out.dcd'
            with DCDWriter(path, interval=2) as writer:
                writer.write(s)
                before = path.read_bytes()
                for bad in (replace(s, step=18), replace(s, step=19, ids=(1, 2)),
                            replace(s, step=19, cell=None), replace(s, step=19, positions=((1e300, 0., 0.), (0.,)*3))):
                    with self.assertRaises(ValueError):
                        writer.write(bad)
                    self.assertEqual(path.read_bytes(), before)
                writer.write(replace(s, step=19))
            with self.assertRaises(ValueError):
                writer.write(s)
            with self.assertRaises(FileExistsError):
                write_dcd(path, (s,))
            for options in ({'interval':0}, {'interval':True}, {'dt':-1}, {'dt':1e300}, {'dt':1e-300},
                            {'unwrap':1}, {'endian':'native'}, {'title':'x'*81}, {'title':'bad\n'}):
                with self.assertRaises(ValueError):
                    DCDWriter(Path(tmp)/'never', **options)
            with self.assertRaises(ValueError):
                write_dcd(Path(tmp)/'empty', ())
            self.assertFalse((Path(tmp)/'empty').exists())
            self.assertEqual(len(list(iter_dcd(path, template=s))), 2)

    def test_runfile_template_topology_and_cli_fixed_cadence(self):
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'positions.dcd').write_bytes(fixture())
            (root/'template.data').write_text('DCD template\n\n1 atoms\n1 atom types\n\n'
                '0 4 xlo xhi\n0 5 ylo yhi\n0 6 zlo zhi\n\nMasses\n\n1 2\n\nAtoms # full\n\n1 3 1 .2 0 0 0\n')
            source = root/'run.json'
            spec = dict(version=1, system=dict(file='positions.dcd', format='dcd', frame=1, template_file='template.data'),
                        potentials={}, steps=5, dt=.002)
            source.write_text(json.dumps(spec))
            run = read_run(source)
            self.assertEqual(run.state.step, 0)
            self.assertEqual(run.state.masses, (2.,))
            self.assertEqual(run.state.charges, (.2,))
            self.assertEqual(run.state.positions, ((1.25, -1.5, 1.125),))
            self.assertIn(root/'template.data', run.source_paths)
            for backend in ('python', 'numpy') if np is not None else ('python',):
                out = root/(backend+'.dcd')
                command = [sys.executable, '-m', 'matterweave', '--input', str(source), '--backend', backend,
                           '--dump', str(out), '--dump-format', 'dcd', '--dump-every', '2']
                result = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual((read_dcd_header(out).frame_count, read_dcd_header(out).last_step), (3, 4))
                self.assertEqual([f.state.step for f in iter_dcd(out, masses=2.)], [0, 2, 4])
                self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)


@skipUnless(np is not None, 'requires arrays extra')
class DCDContinuation(TestCase):
    def test_import_after_source_deletion_protocol_and_checkpoint(self):
        from matterweave.checkpoint import restart, save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path, source = root/'input.dcd', root/'run.json'
            write_dcd(path, (system(),))
            stages = [dict(name='nve', steps=3, dt=.001),
                      dict(name='nvt', steps=3, dt=.002, nvt=dict(temperature=.1, tdamp=.3)),
                      dict(name='npt', steps=3, dt=.001, npt=dict(mode='tri', temperature=.1, pressure=.001, tdamp=.3, pdamp=1.))]
            source.write_text(json.dumps(dict(version=1, system=dict(file='input.dcd', format='dcd', masses=[2., 1.],
                periodic=[True]*3), velocities=[[.01, .02, 0.], [-.02, .01, .01]], potentials={},
                stages=stages)))
            run = read_run(source)
            result = subprocess.run([sys.executable, '-m', 'matterweave', '--input', str(source),
                '--dump', str(root/'cli.dcd'), '--dump-format', 'dcd', '--dump-every', '2'],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(read_dcd_header(root/'cli.dcd').dt, 0.)
            self.assertEqual([f.state.step for f in iter_dcd(root/'cli.dcd', masses=1.)], [0, 2, 4, 6, 8])
            path.unlink(); source.unlink()
            frames = list(run_protocol(run, pressure=True))
            unique = [f for i, f in enumerate(frames) if not i or f.step != frames[i-1].step]
            write_dcd(root/'staged.dcd', unique, dt=0.)
            self.assertEqual(read_dcd_header(root/'staged.dcd').frame_count, len(unique))
            for i, frame in enumerate(frames):
                save_checkpoint(root/'state.npz', frame)
                actual = list(restart(root/'state.npz', steps=frames[-1].step-frame.step, pressure=True))
                for a, b in zip(actual, frames[i:]):
                    for field in ('positions', 'velocities', 'forces'):
                        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
                    self.assertEqual(a.potential_energy, b.potential_energy)
            save_checkpoint(root/'resume.npz', next(f for f in frames if f.step == 5))
            result = subprocess.run([sys.executable, '-m', 'matterweave', '--resume', str(root/'resume.npz'),
                '--steps', '4', '--dump', str(root/'resumed.dcd'), '--dump-format', 'dcd', '--dump-every', '2'],
                capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(read_dcd_header(root/'resumed.dcd').dt, 0.)
            self.assertEqual([f.state.step for f in iter_dcd(root/'resumed.dcd', masses=1.)], [5, 7, 9])

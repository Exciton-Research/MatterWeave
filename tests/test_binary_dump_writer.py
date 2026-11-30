#!/usr/bin/env python3
"""Full-precision binary trajectory export, file guards and command-line cadence."""

from contextlib import redirect_stdout,redirect_stderr
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
from unittest.mock import patch

from matterweave import (BinaryDumpWriter,write_lammps_binary_dump,
    read_lammps_binary_dump,iter_lammps_binary_dump,Cell)
from tests.test_dump_import import sample

try:
    import numpy as np
except ImportError:
    np=None


class BinaryExport(TestCase):
    def test_full_precision_all_shapes_endian_chunks_and_metadata(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for shape in ('point','sphere','ellipsoid'):
                for endian in ('little','big'):
                    p=root/(shape+'-'+endian+'.bin');s=sample(shape)
                    with BinaryDumpWriter(p,endian=endian,units='lj',preserve_ids=True,chunk_atoms=1) as w:
                        w.write(s,time=.034);w.write(replace(s,step=20),time=.04)
                    a,b=tuple(iter_lammps_binary_dump(p));self.assertEqual(a.state,s);self.assertEqual(b.state,replace(s,step=20));self.assertEqual(a.header.chunks,2);self.assertEqual(b.header.units,'lj');self.assertEqual(a.header.time,.034);self.assertEqual(b.header.time,.04);self.assertEqual(a.header.endian,endian)

    def test_default_reindex_preserved_identity_and_force_columns(self):
        s=replace(sample(),ids=(9,4));f=((.1,.2,.3),(-.1,-.2,-.3))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'row.bin';b=root/'identity.bin'
            with BinaryDumpWriter(a) as w:w.write(s,forces=f)
            with BinaryDumpWriter(b,preserve_ids=True) as w:w.write(s,forces=f)
            rows=read_lammps_binary_dump(a);ids=read_lammps_binary_dump(b);self.assertEqual(rows.state.ids,(1,2));self.assertEqual(rows.state.positions,s.positions);self.assertEqual(ids.state.ids,(4,9));self.assertEqual(ids.state.positions,tuple(reversed(s.positions)));k=rows.header.columns.index('fx');self.assertEqual(tuple(row[k:k+3] for row in rows.values),f)

    def test_variable_steps_counts_cells_and_final_valid_prefix(self):
        a=sample();b=replace(a,cell=Cell((7.,8.,9.),(-.4,.2,-.3),(False,True,False)),step=21);c=replace(a,cell=Cell((4.,5.,6.),(-.2,.1,-.15)),step=21)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'varying.bin';write_lammps_binary_dump(p,(a,b,c),preserve_ids=True);frames=tuple(iter_lammps_binary_dump(p));self.assertEqual(tuple(x.state for x in frames),(a,b,c))
            before=p.read_bytes()
            with self.assertRaises(FileExistsError):write_lammps_binary_dump(p,(a,))
            self.assertEqual(p.read_bytes(),before)
            p2=Path(tmp)/'prefix.bin'
            with BinaryDumpWriter(p2) as w:
                w.write(a);saved=p2.read_bytes()
                with self.assertRaises(ValueError):w.write(a,forces=((float('nan'),)*3,)*2)
                self.assertEqual(p2.read_bytes(),saved)
            self.assertEqual(len(tuple(iter_lammps_binary_dump(p2))),1)

    def test_invalid_first_frame_does_not_create_file_and_closed_writer(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'output.bin';w=BinaryDumpWriter(p)
            with self.assertRaises(ValueError):w.write(replace(sample(),cell=None))
            self.assertFalse(p.exists())
            with self.assertRaises(ValueError):w.write(replace(sample(),step=-1))
            self.assertFalse(p.exists());w.close();w.close()
            with self.assertRaisesRegex(ValueError,'closed'):w.write(sample())
            with self.assertRaisesRegex(ValueError,'at least one'):
                with BinaryDumpWriter(p):pass
            self.assertFalse(p.exists())

    def test_constructor_limits_and_exact_integer_identity(self):
        for kw in (dict(endian='auto'),dict(units='bad units'),dict(preserve_ids=1),dict(chunk_atoms=0),dict(max_atoms=0),dict(max_values=0)):
            with self.assertRaises(ValueError):BinaryDumpWriter('unused',**kw)
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for kw in (dict(max_atoms=1),dict(max_values=1)):
                w=BinaryDumpWriter(root/'unused.bin',**kw)
                with self.assertRaises(ValueError):w.write(sample())
                self.assertFalse(w.path.exists())
            with BinaryDumpWriter(root/'bad-id.bin',preserve_ids=True) as w:
                with self.assertRaises(ValueError):w.write(replace(sample(),ids=(0,1)))
                with self.assertRaises(ValueError):w.write(replace(sample(),ids=(1,2**53)))
                w.write(sample())


@skipUnless(np is not None,'requires arrays extra')
class BinaryExportFrames(TestCase):
    def test_finite_frame_rotations_masses_forces_and_charges(self):
        from matterweave.array_md import periodic_md
        from matterweave import HeatDrive
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for shape in ('point','sphere','ellipsoid'):
                s=sample(shape);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[HeatDrive(.001,every=3)],dt=.001,steps=6,pressure=True,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta));p=root/(shape+'.bin');write_lammps_binary_dump(p,frames,chunk_atoms=1);decoded=tuple(iter_lammps_binary_dump(p));self.assertEqual(len(decoded),7)
                for frame,data in zip(frames,decoded):
                    for name in ('positions','velocities','charges','radii','angular_velocities','semiaxes','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(data.state,name),getattr(frame,name))
                    k=data.header.columns.index('fx');np.testing.assert_array_equal(tuple(row[k:k+3] for row in data.values),frame.forces)

    def test_cli_regular_cadence_and_forced_final_frame(self):
        from matterweave.__main__ import main
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'run.json';source.write_text(json.dumps(dict(version=1,positions=((1.,2.,3.),(2.,3.,4.)),velocities=((.1,.2,.3),(-.1,-.2,-.3)),masses=(1.,2.),box=(8.,9.,10.),potentials=[dict(style='heat_drive',rate=.001,every=3)],dt=.001,steps=7)));target=root/'trajectory.bin';argv=['matterweave','--input',str(source),'--backend','numpy','--dump',str(target),'--dump-format','binary','--dump-every','3']
            with patch('sys.argv',argv),redirect_stdout(StringIO()),redirect_stderr(StringIO()):main()
            self.assertEqual([f.state.step for f in iter_lammps_binary_dump(target)],[0,3,6,7]);self.assertEqual(read_lammps_binary_dump(target,frame=3).header.columns[:3],('id','type','mass'))

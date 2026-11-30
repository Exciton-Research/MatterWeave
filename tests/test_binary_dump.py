#!/usr/bin/env python3
"""Binary custom headers, chunk assembly, cell conversion and malformed inputs."""

from dataclasses import replace
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import read_lammps_binary_dump,iter_lammps_binary_dump,Cell

try:
    import numpy as np
except ImportError:
    np=None


COLUMNS=('id','type','mass','xu','yu','zu','vx','vy','vz','q','c_extra[1]')
ROWS=((9.,2.,3.,2.,3.,4.,.1,.2,.3,-.2,7.),(4.,1.,2.,1.,2.,3.,-.1,-.2,-.3,.2,8.))


def fixture(*,order='<',bigint=8,revision=2,step=7,columns=COLUMNS,rows=ROWS,
            bounds=(0.,8.,0.,9.,0.,10.),kind=0,boundary=(0,)*6,units='lj',time=.014,
            chunks=(0,1,0,1),magic=True):
    b='q' if bigint==8 else 'i';parts=[]
    def pack(fmt,*values):parts.append(struct.pack(order+fmt,*values))
    if magic:pack(b,-10);parts.append(b'DUMPCUSTOM');pack('2i',1,revision)
    pack(2*b,step,len(rows));pack('i',kind);pack('6i',*boundary);pack(str(len(bounds))+'d',*bounds);pack('i',len(columns))
    if magic and revision==2:
        raw=units.encode();pack('i',len(raw));parts.append(raw);pack('B',int(time is not None))
        if time is not None:pack('d',time)
        raw=' '.join(columns).encode();pack('i',len(raw));parts.append(raw)
    pack('i',len(chunks));start=0
    for size in chunks:
        pack('i',size*len(columns));values=tuple(v for row in rows[start:start+size] for v in row);pack(str(len(values))+'d',*values);start+=size
    return b''.join(parts)


class BinaryDumpImport(TestCase):
    def test_endian_integer_width_chunks_and_carried_units(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'owners.bin'
            for order in ('<','>'):
                for bigint in (4,8):
                    path.write_bytes(fixture(order=order,bigint=bigint)+fixture(order=order,bigint=bigint,step=8,units='',time=None));a,b=tuple(iter_lammps_binary_dump(path,bigint_bytes=bigint));self.assertEqual(a.state.ids,(4,9));self.assertEqual(a.state.masses,(2.,3.));self.assertEqual(a.state.positions,((1.,2.,3.),(2.,3.,4.)));self.assertEqual(a.values,(ROWS[1],ROWS[0]));self.assertEqual(a.header.columns,COLUMNS);self.assertEqual(a.header.time,.014);self.assertEqual(b.header.units,'lj');self.assertIsNone(b.header.time);self.assertEqual(a.header.chunks,4);self.assertEqual(b.state.step,8);self.assertEqual(a.header.endian,'little' if order=='<' else 'big')

    def test_legacy_revision_one_and_explicit_metadata(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'old.bin'
            for revision,magic in ((1,True),(0,False)):
                path.write_bytes(fixture(order='>',revision=revision,magic=magic));s=read_lammps_binary_dump(path,endian='big',columns=COLUMNS,mass_by_type={1:5.,2:6.});self.assertEqual(s.state.masses,(5.,6.));self.assertEqual(s.header.revision,revision)
                with self.assertRaises(ValueError):read_lammps_binary_dump(path)
            path.write_bytes(fixture())
            with self.assertRaisesRegex(ValueError,'differ'):read_lammps_binary_dump(path,columns=COLUMNS[:-1]+('other',))

    def test_restricted_bounds_scaled_images_and_finite_spin(self):
        columns=('id','type','mass','xs','ys','zs','ix','iy','iz','radius','omegax','omegay','omegaz');rows=((1.,1.,2.,.25,.5,.75,1.,-2.,0.,.3,.1,.2,.3),);bounds=(-1.,10.,-2.,8.,3.,13.,2.,-1.,1.);cell=Cell((8.,9.,10.),(2.,-1.,1.));wanted=cell.cartesian((1.25,-1.5,.75))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'tilted.bin';path.write_bytes(fixture(columns=columns,rows=rows,bounds=bounds,kind=1,chunks=(1,)));s=read_lammps_binary_dump(path);self.assertEqual(s.state.cell,cell);self.assertEqual(s.origin,(0.,-2.,3.));self.assertEqual(s.state.positions,(wanted,));self.assertEqual(s.state.radii,(.3,));self.assertEqual(s.state.angular_velocities,((.1,.2,.3),))

    def test_general_vectors_origin_and_velocity_rotation(self):
        bounds=(0.,8.,0.,-9.,0.,0.,0.,0.,10.,2.,3.,4.);rows=((1.,1.,2.,-2.5,5.,7.,-.2,.1,.3,0.,1.),)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'general.bin';path.write_bytes(fixture(rows=rows,bounds=bounds,kind=2,chunks=(1,)));s=read_lammps_binary_dump(path);self.assertEqual(s.state.cell,Cell((8.,9.,10.)));self.assertEqual(s.state.positions,((2.,4.5,3.),));self.assertEqual(s.state.velocities,((.1,.2,.3),));self.assertEqual(s.values,rows);self.assertEqual(s.source_to_native,((0.,1.,0.),(-1.,0.,0.),(0.,0.,1.)))

    def test_integer_properties_never_silently_round_or_overflow(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.bin'
            for pid in (1.5,0.,float(2**53)):
                path.write_bytes(fixture(rows=((pid,)+ROWS[0][1:],),chunks=(1,)))
                with self.assertRaises(ValueError):read_lammps_binary_dump(path)
            path.write_bytes(fixture(rows=(ROWS[0],ROWS[0])))
            with self.assertRaises(ValueError):read_lammps_binary_dump(path)

    def test_truncation_limits_invalid_headers_and_nonfinite_values(self):
        content=fixture()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.bin'
            for end in (1,7,8,17,25,31,52,len(content)-1):
                path.write_bytes(content[:end])
                with self.assertRaises(ValueError):read_lammps_binary_dump(path)
            path.write_bytes(content)
            for options in (dict(max_atoms=1),dict(max_values=2),dict(max_columns=2),dict(max_chunks=2),dict(max_header_bytes=1),dict(endian='unknown'),dict(bigint_bytes=2),dict(frame=-1),dict(frame=9)):
                with self.assertRaises(ValueError):read_lammps_binary_dump(path,**options)
            for data in (fixture(revision=3),fixture(boundary=(9,)*6),fixture(rows=((float('nan'),)+ROWS[0][1:],),chunks=(1,)),fixture(chunks=(1,)),fixture(kind=3)):
                path.write_bytes(data)
                with self.assertRaises(ValueError):read_lammps_binary_dump(path)


@skipUnless(np is not None,'requires arrays extra')
class BinaryDumpPersistence(TestCase):
    def test_deleted_input_and_binary_source_continue_exactly(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            root=Path(tmp);binary=root/'source.bin';binary.write_bytes(fixture());path=root/'run.json';path.write_text(json.dumps(dict(version=1,system=dict(format='lammps_binary_dump',file=binary.name),potentials=[dict(style='heat_drive',rate=.01,every=3)],dt=.001,stages=[dict(name='one',steps=5),dict(name='two',steps=7,dt=.002)])));run=read_run(path);path.unlink();binary.unlink();frames=list(run_protocol(run,pressure=True));saved=root/'state.npz';save_checkpoint(saved,frames[7]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[7:]))
            for a,b in zip(after,frames[7:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

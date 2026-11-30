"""Independent CHARMM fixed-atom records and bounded coordinate export."""

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from unittest import TestCase

from matterweave import Cell,State,DCDWriter,write_dcd,read_dcd,iter_dcd,read_dcd_header


def fixture(endian='<',cell=True,free=(2,0)):
    def record(payload):
        marker=struct.pack(endian+'i',len(payload));return marker+payload+marker
    words=[3,7,2,11,0,0,0,0,4-len(free),.125,int(cell),0,0,0,0,0,0,0,0,24];data=record(b'CORD'+struct.pack(endian+'9if10i',*words));data+=record(struct.pack(endian+'i',1)+b'Independent fixed-atom fixture'.ljust(80,b' '));data+=record(struct.pack(endian+'i',4));data+=record(struct.pack(endian+str(len(free))+'i',*(i+1 for i in free)))
    for frame in range(3):
        if cell:data+=record(struct.pack(endian+'6d',4+frame,0.,5.,0.,0.,6.))
        indices=range(4) if not frame else free
        for axis in range(3):data+=record(struct.pack(endian+str(len(indices))+'f',*(i+axis*.25+(frame if i in free else 0) for i in indices)))
    return data


def system():
    return State((40,10,30,20),(1.,2.,3.,4.),((4.,.1,.2),(1.,.2,.3),(3.,.3,.4),(2.,.4,.5)),((0.,)*3,)*4,Cell((8.,9.,10.),(.2,-.1,.3)),step=7,types=(1,2,1,2))


class FixedDCD(TestCase):
    def test_independent_both_endian_unsorted_free_indices_and_all_fixed(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'fixture.dcd'
            for endian,cell,free in product(('<','>'),(True,False),((2,0),())):
                path.write_bytes(fixture(endian,cell,free));frames=list(iter_dcd(path,masses=1.));h=read_dcd_header(path);self.assertEqual(h.fixed_atom_count,4-len(free));self.assertEqual(h.free_atom_indices,free)
                for f in frames:
                    index=f.frame_index;expected=tuple(tuple(i+k*.25+(index if i in free else 0) for k in range(3)) for i in range(4));self.assertEqual(f.state.positions,expected);self.assertEqual(f.state.step,7+2*index);self.assertEqual(f.state.velocities,((0.,)*3,)*4)
                    if cell:self.assertEqual(f.state.cell.lengths,(4.+index,5.,6.))

    def test_random_frame_template_mapping_and_immutable_yields(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'in.dcd';path.write_bytes(fixture());template=system();frames=list(iter_dcd(path,template=template));first=frames[0].state.positions;self.assertEqual(read_dcd(path,frame=2,template=template).state,frames[2].state);self.assertEqual(frames[0].state.positions,first);self.assertEqual(frames[2].state.ids,(10,20,30,40));self.assertEqual(frames[2].state.masses,(2.,4.,3.,1.));self.assertEqual(frames[2].state.positions[1],(1.,1.25,1.5));self.assertEqual(frames[2].state.positions[3],(3.,3.25,3.5))

    def test_writer_fixed_ids_sorted_rows_first_full_later_compact_and_default_bytes(self):
        s=system();frames=[replace(s,step=7+2*f,positions=tuple(tuple(x+(f if pid in (10,30) else 0) for x in row) for pid,row in zip(s.ids,s.positions))) for f in range(3)]
        with TemporaryDirectory() as tmp:
            for endian in ('little','big'):
                path=Path(tmp)/(endian+'.dcd');write_dcd(path,frames,interval=2,endian=endian,fixed_ids=(40,20));h=read_dcd_header(path);self.assertEqual(h.fixed_atom_count,2);self.assertEqual(h.free_atom_indices,(0,2));values=list(iter_dcd(path,template=s));self.assertEqual(len(values),3)
                for f,wanted in zip(values,frames):
                    for row,pid in zip(f.state.positions,f.state.ids):
                        expected=wanted.positions[s.ids.index(pid)]
                        for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=2e-7)
                marker='<' if endian=='little' else '>';raw=path.read_bytes();offset=0;sizes=[]
                while offset<len(raw):
                    size=struct.unpack_from(marker+'I',raw,offset)[0];self.assertEqual(raw[offset:offset+4],raw[offset+4+size:offset+8+size]);sizes.append(size);offset+=8+size
                self.assertEqual(sizes,[84,84,4,8,48,16,16,16,48,8,8,8,48,8,8,8])
            a=Path(tmp)/'a.dcd';b=Path(tmp)/'b.dcd';write_dcd(a,(s,));write_dcd(b,(s,),fixed_ids=());self.assertEqual(a.read_bytes(),b.read_bytes())

    def test_all_fixed_writer_retains_coordinates_and_cell_changes(self):
        s=system();frames=(s,replace(s,step=8,cell=Cell((9.,10.,11.))))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'all.dcd';write_dcd(path,frames,fixed_ids=s.ids);data=list(iter_dcd(path,template=s));self.assertEqual(data[0].state.positions,data[1].state.positions);self.assertEqual(data[1].state.cell.lengths,(9.,10.,11.));self.assertEqual(read_dcd_header(path).free_atom_indices,())

    def test_moving_fixed_atom_rejected_before_append_and_float32_resolution(self):
        s=system()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'out.dcd'
            with DCDWriter(path,fixed_ids=(10,)) as writer:
                writer.write(s);before=path.read_bytes();p=list(s.positions);p[1]=(1.25,.2,.3)
                with self.assertRaisesRegex(ValueError,'fixed coordinates changed'):writer.write(replace(s,step=8,positions=p))
                self.assertEqual(path.read_bytes(),before);p[1]=(1.+1e-15,.2,.3);writer.write(replace(s,step=8,positions=p))
            self.assertEqual(read_dcd_header(path).frame_count,2);self.assertEqual(read_dcd(path,frame=1,template=s).state.positions[0][0],1.)
            for fixed in ((10,10),(True,),None,17):
                with self.assertRaises(ValueError):DCDWriter(Path(tmp)/'never',fixed_ids=fixed)
            writer=DCDWriter(Path(tmp)/'unknown',fixed_ids=(999,))
            with self.assertRaisesRegex(ValueError,'unknown'):writer.write(s)
            self.assertFalse((Path(tmp)/'unknown').exists())

    def test_bad_fixed_counts_free_indices_records_and_partial_axes(self):
        good=fixture();variants=[]
        for count in (-1,5):
            data=bytearray(good);data[40:44]=struct.pack('<i',count);variants.append(bytes(data))
        for values in ((1,1),(0,3),(5,1)):
            data=bytearray(good);data[200:208]=struct.pack('<2i',*values);variants.append(bytes(data))
        data=bytearray(good);data[196:200]=struct.pack('<i',4);variants.append(bytes(data));variants.extend((good[:-1],good[:-20],good+b'extra'))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.dcd'
            for content in variants:
                path.write_bytes(content)
                with self.assertRaises(ValueError):list(iter_dcd(path,masses=1.))
            path.write_bytes(good)
            with self.assertRaisesRegex(ValueError,'atom count'):read_dcd_header(path,max_atoms=3)

    def test_runfile_import_normalizes_selected_fixed_frame(self):
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'fixed.dcd';path.write_bytes(fixture());runfile=root/'run.json';runfile.write_text(json.dumps(dict(version=1,system=dict(format='dcd',file='fixed.dcd',frame=2,masses=1.),dt=.001,steps=0)));run=read_run(runfile);self.assertEqual(run.state.positions[1],(1.,1.25,1.5));self.assertEqual(run.state.positions[0],(2.,2.25,2.5));self.assertEqual(run.state.step,0);path.unlink();self.assertEqual(run.state.positions[3],(3.,3.25,3.5))

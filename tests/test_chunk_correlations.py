"""Fixed chunk COM references, identity checks and independent range limits."""

from dataclasses import replace
import json
from unittest import TestCase,skipUnless

from matterweave import State,Cell,ChunkReference,chunk_reference,chunk_correlations
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    return State(range(4),(1.,3.,2.,4.),((0.,0.,0.),(2.,0.,0.),(0.,1.,0.),(0.,3.,0.)),((1.,0.,0.),(3.,0.,0.),(0.,2.,0.),(0.,4.,0.)))


class ChunkCorrelationPhysics(TestCase):
    def test_closed_com_displacement_differs_from_per_owner_msd(self):
        s=fixture();reference=chunk_reference(s,(1,1,2,2));delta=((.375,0.,0.),(-.125,0.,0.),(.25,.5,-.125),(.25,.5,-.125));current=replace(s,positions=tuple(tuple(v+d for v,d in zip(row,offset)) for row,offset in zip(s.positions,delta)),velocities=tuple(tuple(-.5*v for v in row) for row in s.velocities),step=8);r=chunk_correlations(current,(1,1,2,2),reference);self.assertEqual(r.displacements,((0.,0.,0.),(.25,.5,-.125)));self.assertEqual(r.mean_squared_displacements,((0.,)*4,(.0625,.25,.015625,.328125)));self.assertEqual(r.velocity_autocorrelations[0],(-3.125,0.,0.,-3.125));self.assertAlmostEqual(r.velocity_autocorrelations[1][3],-50/9,delta=1e-15);self.assertEqual(r.reference_step,0);self.assertEqual(r.step,8)

    def test_owner_permutation_and_chunk_order_match_by_identity(self):
        s=fixture();reference=chunk_reference(s,(1,1,2,2));current=replace(s,positions=tuple((x+.25,y+.5,z) for x,y,z in s.positions));expected=chunk_correlations(current,(1,1,2,2),reference);order=(2,0,3,1);reordered=permuted(current,order);labels=tuple((1,1,2,2)[i] for i in order);self.assertEqual(chunk_reference(permuted(s,order),labels),reference);actual=chunk_correlations(reordered,labels,reference,chunks=(2,1));self.assertEqual(actual.labels,(2,1));self.assertEqual(actual.displacements,expected.displacements[::-1]);self.assertEqual(actual.velocity_autocorrelations,expected.velocity_autocorrelations[::-1])

    def test_membership_mass_and_label_changes_are_rejected(self):
        s=fixture();reference=chunk_reference(s,(1,1,2,2))
        for current,labels in ((s,(1,2,1,2)),(s,(1,1,4,4)),(replace(s,masses=(1.,3.,2.,5.)),(1,1,2,2))):
            with self.assertRaises(ValueError):chunk_correlations(current,labels,reference)
        with self.assertRaises(ValueError):chunk_correlations(s,(1,1,2,2),object())
        empty=chunk_reference(s,(1,1,2,2),ids=());self.assertEqual(chunk_correlations(s,(1,1,2,2),empty,ids=()).mean_squared_displacements,((0.,)*4,)*2)

    def test_split_anchor_retains_sub_ulp_com_motion(self):
        origin=float(2**45);s=State((0,1),(1.,3.),((origin,0.,0.),(origin+1.,0.,0.)),((0.,)*3,)*2);reference=chunk_reference(s,(1,1));current=replace(s,positions=((origin+1/128,0.,0.),s.positions[1]));now=chunk_reference(current,(1,1));self.assertEqual(reference.chunks[0].center,now.chunks[0].center);r=chunk_correlations(current,(1,1),reference);self.assertEqual(r.displacements,((1/512,0.,0.),));self.assertEqual(r.mean_squared_displacements,((1/262144,0.,0.,1/262144),))

    def test_mass_ratio_and_total_mass_range_do_not_destroy_means(self):
        s=State((0,1),(1e308,)*2,((2.,0.,0.),(4.,0.,0.)),((1e-150,0.,0.),)*2);reference=chunk_reference(s,(1,1));self.assertEqual(reference.chunks[0].center,(3.,0.,0.));self.assertAlmostEqual(chunk_correlations(s,(1,1),reference).velocity_autocorrelations[0][0]/1e-300,1.,delta=3e-16)
        s=State((0,1),(1e-300,1e300),((0.,)*3,)*2,((1e300,0.,0.),(0.,)*3));reference=chunk_reference(s,(1,1));self.assertAlmostEqual(reference.chunks[0].velocity[0]/1e-300,1.,delta=3e-16)
        s=State((0,1),(1.,1.),((1e308,0.,0.),(-1e308,0.,0.)),((0.,)*3,)*2);reference=chunk_reference(s,(1,1));self.assertEqual(reference.chunks[0].center,(0.,)*3);self.assertEqual(chunk_correlations(s,(1,1),reference).displacements,((0.,)*3,))
        s=State((0,),(1.,),((0.,)*3,),((1e154,1e154,-1e154),));reference=chunk_reference(s,(1,));current=replace(s,velocities=((1e154,)*3,));row=chunk_correlations(current,(1,),reference).velocity_autocorrelations[0];self.assertEqual(row[3],row[0])
        tiny=float.fromhex('0x0.0000000000001p-1022');s=State((0,1),(1.,1.),((0.,)*3,)*2,((3*tiny,0.,0.),(5*tiny,0.,0.)));self.assertEqual(chunk_reference(s,(1,1)).chunks[0].velocity,(4*tiny,0.,0.))
        s=State((0,1),(1e-300,1e300),((1e300,0.,0.),(0.,)*3),((0.,)*3,)*2);reference=chunk_reference(s,(1,1));self.assertAlmostEqual(reference.chunks[0].center[0]/1e-300,1.,delta=3e-16);current=replace(s,positions=((2e300,0.,0.),(0.,)*3));self.assertAlmostEqual(chunk_correlations(current,(1,1),reference).displacements[0][0]/1e-300,1.,delta=3e-16)

    def test_reference_json_roundtrip_and_corrupt_data(self):
        s=fixture();reference=chunk_reference(s,(1,1,2,2),chunks=(1,2,3));data=json.loads(json.dumps(reference.to_dict()));self.assertEqual(ChunkReference.from_dict(data),reference);self.assertEqual(chunk_correlations(s,(1,1,2,2),reference).labels,(1,2,3))
        invalid=[];copy=json.loads(json.dumps(data));copy['version']=True;invalid.append(copy);copy=json.loads(json.dumps(data));copy['chunks'][1]['label']=1;invalid.append(copy);copy=json.loads(json.dumps(data));copy['chunks'][0]['masses'][0]=0.;invalid.append(copy);copy=json.loads(json.dumps(data));copy['step']=-1;invalid.append(copy);copy=json.loads(json.dumps(data));copy['chunks'][0]['ids']=[1,0];invalid.append(copy)
        for value in invalid:
            with self.assertRaises(ValueError):ChunkReference.from_dict(value)
        with self.assertRaises(ValueError):ChunkReference.from_dict(data,max_atoms=1)
        with self.assertRaises(ValueError):ChunkReference.from_dict(data,max_chunks=1)


@skipUnless(np is not None,'requires arrays extra')
class ChunkCorrelationContinuation(TestCase):
    def test_saved_reference_and_trajectory_continue_exactly(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_mofff import system
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03);reference=chunk_reference(s,(1,1,2,2));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True))
        def observe(frame,ref):return chunk_correlations(replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step),(1,1,2,2),ref)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);ref_path=Path(tmp)/'reference.json';ref_path.write_text(json.dumps(reference.to_dict()));loaded=ChunkReference.from_dict(json.loads(ref_path.read_text()));self.assertEqual([observe(frame,loaded) for frame in restart(path,steps=5,pressure=True)],[observe(frame,reference) for frame in frames[3:]])

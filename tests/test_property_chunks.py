"""Nonspatial chunk domains, exact IDs and documented limit/compression order."""

from dataclasses import replace
from itertools import repeat
from unittest import TestCase,skipUnless

from matterweave import State,Cell,BlockRegion,property_chunks,chunk_reduce
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    return State(range(4),(1.,)*4,((1.,1.,1.),(2.,1.,1.),(3.,1.,1.),(4.,1.,1.)),((0.,)*3,)*4,Cell((8.,)*3),types=(1,3,1,3))


class PropertyChunkPhysics(TestCase):
    def test_type_domain_includes_declared_empty_types_and_group_filter(self):
        s=fixture();r=property_chunks(s,type_count=5,ids=(0,2));self.assertEqual(r.labels,(1,2,3,4,5));self.assertEqual(r.assignments,(1,0,1,0));self.assertEqual(r.counts,(2,0,0,0,0));self.assertEqual(property_chunks(s).labels,(1,2,3));self.assertEqual(property_chunks(s,type_count=5,compress=True,ids=(0,2)).original_labels,(1,));self.assertEqual(property_chunks(s,type_count=5,ids=()).counts,(0,)*5)

    def test_numeric_truncation_zero_molecules_and_discard(self):
        s=fixture();r=property_chunks(s,(-1.9,.9,1.9,2.9));self.assertEqual(r.assignments,(0,0,1,2));self.assertEqual(r.style,'values');self.assertEqual(property_chunks(s,(-1.9,.9,1.9,2.9),compress=True).assignments,r.assignments);self.assertEqual(property_chunks(s,(-1.9,.9,1.9,2.9),discard='no').assignments,(2,2,1,2));r=property_chunks(s,(0,5,5,9),style='molecule',compress=True);self.assertEqual(r.original_labels,(5,9));self.assertEqual(r.assignments,(0,1,1,2));self.assertEqual(property_chunks(s,(0,5,5,9),style='molecule',compress=True,discard='no').assignments,(2,1,1,2))

    def test_limits_before_and_after_compression_have_distinct_meaning(self):
        s=fixture();values=(10,10,20,30);before=property_chunks(s,values,compress=True,limit=15,limit_order='before');self.assertEqual(before.original_labels,(10,));self.assertEqual(before.assignments,(1,1,0,0));kept=property_chunks(s,values,compress=True,limit=15,limit_order='before',discard='no');self.assertEqual(kept.original_labels,(10,15));self.assertEqual(kept.assignments,(1,1,2,2));after=property_chunks(s,values,compress=True,limit=2);self.assertEqual(after.original_labels,(10,20));self.assertEqual(after.assignments,(1,1,2,0));self.assertEqual(property_chunks(s,values,compress=True,limit=2,discard='no').assignments,(1,1,2,2))

    def test_exact_limits_empty_padding_and_consumer(self):
        s=fixture();r=property_chunks(s,(10,10,20,30),compress=True,limit=5,limit_mode='exact');self.assertEqual(r.original_labels,(10,20,30,None,None));self.assertEqual(r.counts,(2,1,1,0,0));self.assertEqual(chunk_reduce(s,r.assignments,s.masses,chunks=r.labels).values,(2.,1.,1.,0.,0.));self.assertEqual(property_chunks(s,(10,10,20,30),limit=5,limit_mode='exact').assignments,(0,)*4);self.assertEqual(property_chunks(s,(10,10,20,30),limit=5,limit_mode='exact',discard='no').assignments,(5,)*4);self.assertEqual(property_chunks(s,(10,)*4,ids=()).labels,(1,));self.assertEqual(property_chunks(s,(10,)*4,ids=(),compress=True).labels,());self.assertEqual(property_chunks(s,(10,)*4,ids=(),compress=True,limit=2,limit_mode='exact').original_labels,(None,None))

    def test_large_exact_labels_region_selection_and_permutation(self):
        s=fixture();first=2**60+1;second=2**60+2;values=(first,first,second,second);r=property_chunks(s,values,style='molecule',compress=True);self.assertEqual(r.original_labels,(first,second));self.assertEqual(r.assignments,(1,1,2,2));order=(2,0,3,1);other=property_chunks(permuted(s,order),tuple(values[i] for i in order),style='molecule',compress=True);self.assertEqual(other.assignments,tuple(r.assignments[i] for i in order));region=BlockRegion((0.,2.5,0.,2.,0.,2.));self.assertEqual(property_chunks(s,values,style='molecule',compress=True,region=region).original_labels,(first,))
        with self.assertRaises(ValueError):property_chunks(s,values,style='molecule')

    def test_invalid_values_limits_and_bounded_fields(self):
        s=fixture()
        for values,options in ((repeat(1),{}),((1,2),{}),((1,2,3,float('inf')),{}),(((1,),)*4,{}),((1,2,3,4),dict(style='type')),((1,2,3,4),dict(type_count=4)),((0,1.5,2,3),dict(style='molecule')),((True,1,2,3),dict(style='molecule')),((1,2,3,4),dict(limit=-1)),((1,2,3,4),dict(limit=True)),((1,2,3,4),dict(limit_order='bad')),((1,2,3,4),dict(limit_mode='bad')),((1,2,3,4),dict(discard='mixed')),((1,2,3,4),dict(max_atoms=1)),((1,2,3,4),dict(limit=20,limit_mode='exact',max_chunks=10))):
            with self.assertRaises(ValueError):property_chunks(s,values,**options)
        with self.assertRaises(ValueError):property_chunks(s,type_count=2)
        with self.assertRaises(ValueError):property_chunks(s,style='molecule')


@skipUnless(np is not None,'requires arrays extra')
class PropertyChunkContinuation(TestCase):
    def test_current_property_and_region_labels_after_exact_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,IsotropicNPT,MovingRegion
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_mofff import system
        s=replace(system(),cell=Cell((8.,9.,10.)));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=6,pressure=True,npt=IsotropicNPT(.1,.001,.3,1.)));region=MovingRegion(BlockRegion((2.,3.1,0.,8.,0.,8.)),displacement=('.125*s',0.,0.))
        def observe(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step);return property_chunks(current,tuple(abs(x)*3 for x,y,z in current.positions),compress=True,limit=2,discard='no',region=region)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);self.assertEqual([observe(frame) for frame in restart(path,steps=3,pressure=True)],[observe(frame) for frame in frames[3:]])

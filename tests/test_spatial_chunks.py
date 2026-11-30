"""Spatial chunk numbering, bounds, units, compression and changing-cell observations."""

from dataclasses import replace
from itertools import repeat
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,BlockRegion,spatial_chunks,chunk_reduce,
    chunk_kinetics)
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    return State(range(4),(1.,2.,3.,4.),((2.,2.,2.),(6.,2.,2.),(2.,6.,2.),(6.,6.,2.)),((.1,.2,.3),)*4,Cell((8.,)*3))


class SpatialChunkPhysics(TestCase):
    def test_closed_axis_order_and_bin_centers(self):
        s=fixture();r=spatial_chunks(s,(('x','lower',.5),('y','lower',.5)));self.assertEqual(r.assignments,(1,3,2,4));self.assertEqual(r.coordinates,((.25,.25),(.25,.75),(.75,.25),(.75,.75)));self.assertEqual(r.counts,(1,)*4);self.assertEqual(r.bin_counts,(2,2));other=spatial_chunks(s,(('y','lower',.5),('x','lower',.5)));self.assertEqual(other.assignments,(1,2,3,4));self.assertEqual(spatial_chunks(s,(('z','lower',.5),('y','lower',.5),('x','lower',.5))).assignments,(1,2,3,4))

    def test_numeric_bounds_effective_origins_and_discard(self):
        positions=tuple((x,1.,1.) for x in (-2.,0.,1.,2.,4.,6.,8.,10.));s=State(range(8),(1.,)*8,positions,((0.,)*3,)*8,Cell((8.,)*3,periodic=(False,)*3));bounds=dict(x=(1.,7.));r=spatial_chunks(s,(('x',0.,2.),),units='box',bounds=bounds);self.assertEqual(r.offsets,(0.,));self.assertEqual(r.bin_counts,(4,));self.assertEqual(r.assignments,(0,1,1,2,3,4,0,0));self.assertEqual(spatial_chunks(s,(('x','lower',2.),),units='box',bounds=bounds).coordinates,((2.,),(4.,),(6.,)))
        kept=spatial_chunks(s,(('x',0.,2.),),units='box',bounds=bounds,discard='no');self.assertEqual(kept.assignments,(1,1,1,2,3,4,4,4));default=spatial_chunks(s,(('x','lower',2.),),units='box');self.assertEqual(default.assignments,kept.assignments);dropped=spatial_chunks(s,(('x','lower',2.),),units='box',discard='yes');self.assertEqual(dropped.assignments,(0,1,1,2,3,4,0,0))

    def test_box_reduced_and_lattice_equivalence(self):
        s=fixture();reduced=spatial_chunks(s,(('x','center',.25),));boxed=spatial_chunks(s,(('x','center',2.),),units='box');lattice=spatial_chunks(s,(('x','center',1.),),units='lattice',lattice=(2.,3.,4.));self.assertEqual(reduced.assignments,boxed.assignments);self.assertEqual(lattice.assignments,boxed.assignments);self.assertEqual(lattice.coordinates,boxed.coordinates);self.assertEqual(lattice.widths,(2.,));self.assertEqual(boxed.coordinates,((1.,),(3.,),(5.,),(7.,)))

    def test_compressed_original_coordinates_groups_regions_and_consumers(self):
        s=fixture();spec=(('x','lower',.5),('y','lower',.5));r=spatial_chunks(s,spec,ids=(1,),compress=True);self.assertEqual(r.labels,(1,));self.assertEqual(r.original_labels,(3,));self.assertEqual(r.assignments,(0,1,0,0));self.assertEqual(r.coordinates,((.75,.25),));self.assertEqual(r.counts,(1,));self.assertEqual(chunk_reduce(s,r.assignments,s.masses,chunks=r.labels).values,(2.,));self.assertEqual(chunk_kinetics(s,r.assignments,chunks=r.labels).chunks[0].count,1)
        region=BlockRegion((0.,4.,0.,8.,0.,8.));r=spatial_chunks(s,spec,region=region,compress=True);self.assertEqual(r.original_labels,(1,2));self.assertEqual(r.ids,(0,2));empty=spatial_chunks(s,spec,ids=(),compress=True);self.assertEqual(empty.labels,());self.assertEqual(empty.assignments,(0,)*4)

    def test_tilted_unwrapped_images_and_owner_permutations(self):
        s=fixture();cell=Cell((8.,)*3,(1.,-.5,.25));fractions=tuple(s.cell.fractional(row) for row in s.positions);s=replace(s,cell=cell,positions=tuple(cell.cartesian(row) for row in fractions));spec=(('x','lower',.5),('y','upper',.5));r=spatial_chunks(s,spec);moved=replace(s,positions=tuple(cell.cartesian(tuple(v+d for v,d in zip(row,(3,-2,4)))) for row in fractions));self.assertEqual(spatial_chunks(moved,spec),r);order=(2,0,3,1);other=spatial_chunks(permuted(s,order),spec);self.assertEqual(other.assignments,tuple(r.assignments[i] for i in order));self.assertEqual(other.coordinates,r.coordinates)

    def test_invalid_dimensions_units_bounds_and_allocation_limits(self):
        s=fixture()
        for dimensions,options in (((),{}),(repeat(('x','lower',.5)),{}),((repeat('x'),),{}),((('x','lower',0.),),{}),((('x','bad',.5),),{}),((('x','lower',.5),('x','lower',.5)),{}),((('x','lower',.5),),dict(bounds={'y':(0.,1.)})),((('x','lower',.5),),dict(bounds={'x':(1.,0.)})),((('x','lower',.5),),dict(units='lattice')),((('x','lower',.5),),dict(units='bad')),((('x','lower',.5),),dict(lattice=(1.,)*3)),((('x','lower',.5),),dict(discard='bad')),((('x','lower',.5),),dict(compress=1)),((('x','lower',.5),),dict(max_atoms=1)),((('x','lower',1e-9),),dict(max_chunks=10))):
            with self.assertRaises(ValueError):spatial_chunks(s,dimensions,**options)
        with self.assertRaises(ValueError):spatial_chunks(replace(s,cell=None),(('x','lower',.5),))
        with self.assertRaises(ValueError):spatial_chunks(replace(s,cell=Cell((8.,)*3,(1.,0.,0.))),(('x','lower',.5),),units='box')


@skipUnless(np is not None,'requires arrays extra')
class SpatialChunkContinuation(TestCase):
    def test_bin_properties_and_kinetics_after_exact_npt_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,IsotropicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=6,pressure=True,npt=IsotropicNPT(.1,.001,.3,1.)))
        def observe(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));r=spatial_chunks(current,(('y','lower',2.),('x','center',2.)),units='box',compress=True);return r,chunk_kinetics(current,r.assignments,chunks=r.labels)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);self.assertEqual([observe(frame) for frame in restart(path,steps=3,pressure=True)],[observe(frame) for frame in frames[3:]])

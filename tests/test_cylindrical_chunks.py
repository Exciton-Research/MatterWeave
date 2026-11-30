"""Cylinder radial/axial ordering, unit conversion and explicit Cartesian images."""

from dataclasses import replace
from itertools import repeat
from unittest import TestCase,skipUnless

from matterweave import State,Cell,BlockRegion,cylindrical_chunks,chunk_reduce
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    return State(range(4),(1.,)*4,((1.,0.,2.),(1.,0.,6.),(3.,0.,2.),(3.,0.,6.)),((0.,)*3,)*4,Cell((8.,)*3))


class CylindricalChunkPhysics(TestCase):
    def test_closed_radial_outer_axial_inner_order_and_axis_permutation(self):
        s=fixture();r=cylindrical_chunks(s,('z','lower',.5),(0.,0.),(0.,.5),2);self.assertEqual(r.assignments,(1,2,3,4));self.assertEqual(r.coordinates,((1.,.25),(1.,.75),(3.,.25),(3.,.75)));self.assertEqual(r.counts,(1,)*4);self.assertEqual(r.radial_edges,(0.,2.,4.));self.assertEqual(r.axial_count,2)
        moved=replace(s,positions=tuple((z,x,y) for x,y,z in s.positions));other=cylindrical_chunks(moved,('x','lower',.5),(0.,0.),(0.,.5),2);self.assertEqual(other.assignments,r.assignments)

    def test_lattice_perpendicular_centers_and_first_perpendicular_radius(self):
        s=fixture();lattice=cylindrical_chunks(s,('z','lower',.5),(1.,1.),(.125,1.5),4,units='lattice',lattice=(2.,3.,4.));boxed=cylindrical_chunks(s,('z','lower',2.),(2.,3.),(.25,3.),4,units='box');self.assertEqual(lattice,boxed);self.assertEqual(lattice.center,(2.,3.,0.));self.assertEqual(lattice.axial_width,2.)

    def test_cartesian_radial_images_and_actual_primary_coordinates(self):
        s=State((0,1),(1.,)*2,((.1,1.,2.),(7.9,1.,2.)),((0.,)*3,)*2,Cell((8.,)*3));plain=cylindrical_chunks(s,('z','lower',4.),(0.,1.),(0.,4.),4,units='box');periodic=cylindrical_chunks(s,('z','lower',4.),(0.,1.),(0.,4.),4,units='box',radial_images='cartesian');self.assertEqual(plain.assignments,(1,7));self.assertEqual(periodic.assignments,(1,1))
        tilted=replace(s,positions=((10.,7.,2.),(1.,1.,2.)),cell=Cell((8.,)*3,(4.,0.,0.)));self.assertEqual(cylindrical_chunks(tilted,('z','lower',.5),(0.,0.),(0.,2.),4).assignments,(7,1));wrapped=cylindrical_chunks(tilted,('z','lower',.5),(0.,0.),(0.,.5),4,radial_images='cartesian');self.assertEqual(wrapped.assignments,(5,3))

    def test_discard_bounds_compression_group_region_and_consumer(self):
        s=fixture();r=cylindrical_chunks(s,('z','lower',.5),(0.,0.),(0.,.5),2,ids=(3,),compress=True);self.assertEqual(r.original_labels,(4,));self.assertEqual(r.coordinates,((3.,.75),));self.assertEqual(r.assignments,(0,0,0,1));self.assertEqual(chunk_reduce(s,r.assignments,s.masses,chunks=r.labels).values,(1.,));order=(3,0,2,1);other=cylindrical_chunks(permuted(s,order),('z','lower',.5),(0.,0.),(0.,.5),2,ids=(3,),compress=True);self.assertEqual(other.assignments,(1,0,0,0))
        region=BlockRegion((0.,4.,-1.,1.,0.,4.));self.assertEqual(cylindrical_chunks(s,('z','lower',.5),(0.,0.),(0.,.5),2,region=region).ids,(0,2));r=cylindrical_chunks(s,('z','lower',.5),(0.,0.),(.25,.5),2,discard='yes',bounds={'z':(.2,.6)});self.assertEqual(r.assignments,(0,0,2,0));self.assertEqual(cylindrical_chunks(s,('z','lower',.5),(0.,0.),(0.,.5),2,ids=(),compress=True).labels,())

    def test_planar_axial_conventions_and_unit_range(self):
        s=replace(fixture(),positions=tuple((x,y,0.) for x,y,z in fixture().positions),cell=Cell((8.,8.,1.)));r=cylindrical_chunks(s,('z','lower',.5),(0.,0.),(0.,.5),2,dimension=2);self.assertEqual(r.assignments,(2,2,4,4));self.assertEqual(r.axial_offset,0.);boxed=cylindrical_chunks(s,('z','lower',.5),(0.,0.),(0.,4.),2,units='box',dimension=2);self.assertEqual(boxed.assignments,r.assignments);self.assertEqual(boxed.axial_offset,-.5);self.assertEqual(boxed.coordinates,((1.,-.25),(1.,.25),(3.,-.25),(3.,.25)))
        for scale in (1e-200,1e200):
            s=State((0,1),(1.,)*2,((.5*scale,0.,2.),(1.5*scale,0.,2.)),((0.,)*3,)*2,Cell((4*scale,8.,8.),periodic=(False,)*3));self.assertEqual(cylindrical_chunks(s,('z','lower',4.),(0.,0.),(0.,2*scale),4,units='box').assignments,(3,7))
        s=State((0,),(1.,),((0.,0.,2.),),((0.,)*3,),Cell((1e308,8.,8.),periodic=(True,False,True)));self.assertEqual(cylindrical_chunks(s,('z','lower',4.),(1.7e308,0.),(0.,5e307),4,units='box',radial_images='cartesian').assignments,(5,))

    def test_invalid_inputs_and_grid_limits(self):
        s=fixture()
        for axial,center,radii,bins,options in ((repeat('z'),(0.,0.),(0.,1.),2,{}),(('bad',0.,1.),(0.,0.),(0.,1.),2,{}),(('z',0.,1.),repeat(0.),(0.,1.),2,{}),(('z',0.,1.),(0.,0.),repeat(1.),2,{}),(('z',0.,1.),(0.,0.),(1.,1.),2,{}),(('z',0.,1.),(0.,0.),(0.,1.),2,dict(radial_images='cell')),(('z',0.,1.),(0.,0.),(0.,1.),2,dict(max_chunks=1)),(('z',0.,.01),(0.,0.),(0.,1.),2,dict(max_chunks=10)),(('z',0.,1.),(0.,0.),(0.,1.),2,dict(max_atoms=1)),(('x',0.,1.),(0.,0.),(0.,1.),2,dict(dimension=2)),(('z',0.,1.),(0.,0.),(0.,1.),2,dict(dimension=2)),(('z',0.,1.),(0.,0.),(0.,1.),2,dict(radial_images='cartesian'))):
            with self.assertRaises(ValueError):cylindrical_chunks(s,axial,center,radii,bins,**options)


@skipUnless(np is not None,'requires arrays extra')
class CylindricalChunkContinuation(TestCase):
    def test_labels_after_exact_changing_cell_body_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,IsotropicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_mofff import system
        s=replace(system(),cell=Cell((8.,9.,10.)));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=6,pressure=True,npt=IsotropicNPT(.1,.001,.3,1.),semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))
        def observe(frame):return cylindrical_chunks(replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box)),('z','lower',.5),(.375,.375),(.03125,.375),4,compress=True,radial_images='cartesian')
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);self.assertEqual([observe(frame) for frame in restart(path,steps=3,pressure=True)],[observe(frame) for frame in frames[3:]])

"""Shell boundaries, source unit rules, stable distances and actual cell images."""

from dataclasses import replace
from itertools import repeat
from math import sqrt
from unittest import TestCase,skipUnless

from matterweave import State,Cell,BlockRegion,spherical_chunks,chunk_reduce
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    return State(range(6),(1.,)*6,tuple((x,0.,0.) for x in (0.,1.,2.,3.,4.,5.)),((0.,)*3,)*6)


class SphericalChunkPhysics(TestCase):
    def test_closed_radial_edges_upper_exclusion_and_clamping(self):
        s=fixture();r=spherical_chunks(s,(0.,)*3,(1.,5.),4,discard='yes');self.assertEqual(r.assignments,(0,1,2,3,4,0));self.assertEqual(r.radial_edges,(1.,2.,3.,4.,5.));self.assertEqual(r.coordinates,((1.5,),(2.5,),(3.5,),(4.5,)));self.assertEqual(r.counts,(1,)*4)
        for discard in ('no','mixed'):self.assertEqual(spherical_chunks(s,(0.,)*3,(1.,5.),4,discard=discard).assignments,(1,1,2,3,4,4))

    def test_reduced_and_anisotropic_lattice_radii_use_x(self):
        s=replace(fixture(),cell=Cell((8.,10.,12.)));boxed=spherical_chunks(s,(2.,3.,4.),(.5,3.),5);reduced=spherical_chunks(s,(.25,.3,1/3),(.0625,.375),5,units='reduced');lattice=spherical_chunks(s,(1.,1.,1.),(.25,1.5),5,units='lattice',lattice=(2.,3.,4.));self.assertEqual(boxed,reduced);self.assertEqual(lattice,boxed)

    def test_actual_tilted_cell_periodic_distance_and_center_images(self):
        cell=Cell((8.,)*3,(4.,0.,0.));s=State((0,1),(1.,)*2,((3.95,7.9,0.),(1.,1.,0.)),((0.,)*3,)*2,cell);r=spherical_chunks(s,(0.,)*3,(0.,4.),4,periodic=True);self.assertEqual(r.assignments,(1,2));moved=spherical_chunks(s,cell.cartesian((3,-2,4)),(0.,4.),4,periodic=True);self.assertEqual(moved.assignments,r.assignments);self.assertLess(sqrt(.05**2+.1**2),1.)

    def test_compression_groups_regions_consumers_and_permutation(self):
        s=fixture();r=spherical_chunks(s,(0.,)*3,(0.,6.),6,ids=(2,4),compress=True);self.assertEqual(r.original_labels,(3,5));self.assertEqual(r.assignments,(0,0,1,0,2,0));self.assertEqual(r.coordinates,((2.5,),(4.5,)));self.assertEqual(chunk_reduce(s,r.assignments,s.masses,chunks=r.labels).values,(1.,1.));order=(4,0,5,2,3,1);other=spherical_chunks(permuted(s,order),(0.,)*3,(0.,6.),6,ids=(2,4),compress=True);self.assertEqual(other.assignments,tuple(r.assignments[i] for i in order));region=BlockRegion((1.5,3.5,-1.,1.,-1.,1.));self.assertEqual(spherical_chunks(s,(0.,)*3,(0.,6.),6,region=region).ids,(2,3));self.assertEqual(spherical_chunks(s,(0.,)*3,(0.,6.),6,ids=(),compress=True).labels,())

    def test_unit_range_stable_norms_and_primary_coordinates(self):
        for scale in (1e-200,1.,1e200):
            s=State((0,1),(1.,)*2,((.5*scale,0.,0.),(1.5*scale,0.,0.)),((0.,)*3,)*2);self.assertEqual(spherical_chunks(s,(0.,)*3,(0.,2*scale),4).assignments,(2,4))
        s=replace(fixture(),cell=Cell((8.,)*3));moved=replace(s,positions=tuple((x+24.,y-16.,z+32.) for x,y,z in s.positions));self.assertEqual(spherical_chunks(moved,(0.,)*3,(0.,6.),6),spherical_chunks(s,(0.,)*3,(0.,6.),6));planar=spherical_chunks(s,(0.,)*3,(0.,3.),3,periodic=True,dimension=2);self.assertEqual(planar.assignments,(1,2,3,3,3,3))

    def test_invalid_options_bounds_and_bounded_inputs(self):
        s=fixture()
        for center,radii,bins,options in ((repeat(0.),(0.,1.),2,{}),((0.,)*3,repeat(1.),2,{}),((0.,)*3,(1.,1.),2,{}),((0.,)*3,(-1.,1.),2,{}),((0.,)*3,(0.,1.),0,{}),((0.,)*3,(0.,1.),2,dict(max_chunks=1)),((0.,)*3,(0.,1.),2,dict(max_atoms=1)),((0.,)*3,(0.,1.),2,dict(periodic=True)),((0.,)*3,(0.,1.),2,dict(units='reduced')),((0.,)*3,(0.,1.),2,dict(units='lattice')),((0.,)*3,(0.,1.),2,dict(discard='bad')),((0.,0.,1.),(0.,1.),2,dict(dimension=2)),((0.,)*3,(0.,1.),2,dict(compress=1))):
            with self.assertRaises(ValueError):spherical_chunks(s,center,radii,bins,**options)
        with self.assertRaises(ValueError):spherical_chunks(replace(s,cell=Cell((8.,)*3)),(0.,)*3,(0.,5.),2,periodic=True)


@skipUnless(np is not None,'requires arrays extra')
class SphericalChunkContinuation(TestCase):
    def test_shell_observations_after_exact_body_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,IsotropicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_mofff import system
        s=replace(system(),cell=Cell((8.,9.,10.)));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=6,pressure=True,npt=IsotropicNPT(.1,.001,.3,1.),semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4))
        def observe(frame):return spherical_chunks(replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box)),(.375,.375,.25),(.03125,.375),4,units='reduced',periodic=True,compress=True)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);self.assertEqual([observe(frame) for frame in restart(path,steps=3,pressure=True)],[observe(frame) for frame in frames[3:]])

"""Boolean volume algebra, exposed contacts and independently moving boundaries."""

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,UnionRegion,IntersectionRegion,region_contains,RegionWall,PlanarWall,
    SphereRegion,PlaneRegion,BlockRegion,CylinderRegion,ConeRegion,PrismRegion,EllipsoidRegion,OpenRegion,MovingRegion,evaluate)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.regions import region_spec,region_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def state(point):return State((17,),(1.,),(point,),((.01,.02,.03),))


def planes():
    return (MovingRegion(PlaneRegion(normal=(1.,0.,0.)),displacement=('v*(s+t)',0.,0.),
        angle='w*(s+t)',parameters=(('v',.002),('w',.001),('t',0.))),
        MovingRegion(PlaneRegion(normal=(0.,1.,0.)),displacement=(0.,'v*(s+t)',0.),
            parameters=(('v',-.003),('t',0.))))


def phase(region,t):
    if isinstance(region,MovingRegion):
        parameters=tuple((name,t if name=='t' else value) for name,value in region.parameters)
        return replace(region,region=phase(region.region,t),parameters=parameters)
    if isinstance(region,(UnionRegion,IntersectionRegion)):
        return replace(region,regions=tuple(phase(child,t) for child in region.regions))
    return region


class BooleanRegions(TestCase):
    def test_independent_exterior_union_and_intersection_box(self):
        region=UnionRegion((SphereRegion((4.,5.,5.),2.),SphereRegion((10.,5.,5.),2.)),side='out')
        p=RegionWall(region,PlanarWall(method='harmonic',epsilon=1.,cutoff=1.))
        actual=evaluate(state((6.2,5.,5.)),[p],virial=True)
        self.assertAlmostEqual(actual.energy,.64,delta=1e-15)
        self.assertAlmostEqual(actual.forces[0][0],1.6,delta=5e-16)
        self.assertEqual(actual.forces[0][1:],(0.,0.))
        a=BlockRegion((-2.,1.,-2.,2.,-2.,2.));b=BlockRegion((0.,2.,-1.,1.,-1.,1.))
        region=IntersectionRegion((a,b));s=state((.5,.2,.3))
        p=RegionWall(region,PlanarWall(method='harmonic',epsilon=.7,cutoff=1.4))
        exact=RegionWall(BlockRegion((0.,1.,-1.,1.,-1.,1.)),p.wall)
        actual,expected=evaluate(s,[p],virial=True),evaluate(s,[exact],virial=True)
        self.assertAlmostEqual(actual.energy,expected.energy,delta=1e-15)
        for x,y in zip(actual.forces[0],expected.forces[0]):self.assertAlmostEqual(x,y,delta=1e-15)
        for x,y in zip(actual.virial,expected.virial):self.assertAlmostEqual(x,y,delta=1e-15)

    def test_volume_algebra_de_morgan_and_hidden_child_boundaries(self):
        a=BlockRegion((-2.,1.,-2.,2.,-2.,2.));b=BlockRegion((0.,2.,-1.,1.,-1.,1.))
        union,intersect=UnionRegion((a,b)),IntersectionRegion((a,b))
        for point in product((-2.1,-1.,.5,1.5,2.1),repeat=3):
            av,bv=region_contains(a,point),region_contains(b,point)
            self.assertEqual(union.contains(point),av or bv)
            self.assertEqual(intersect.contains(point),av and bv)
            self.assertEqual(replace(union,side='out').contains(point),not(av or bv))
            self.assertEqual(replace(intersect,side='out').contains(point),not(av and bv))
        outside=replace(union,side='out')
        dual=IntersectionRegion((replace(a,side='out'),replace(b,side='out')))
        self.assertEqual(outside.contacts((2.1,.2,.3)),dual.contacts((2.1,.2,.3)))
        self.assertTrue(union.contacts((1.,.2,.3)))
        self.assertEqual(union.contacts(iter((1.,.2,.3))),union.contacts((1.,.2,.3)))
        with self.assertRaisesRegex(ValueError,'on or outside'):union.contacts((-2.,.2,.3))
        with self.assertRaisesRegex(ValueError,'on or outside'):union.contacts((2.1,.2,.3))
        # An inactive nested Boolean child may be outside the query point.
        nested=UnionRegion((intersect,SphereRegion((10.,0.,0.),1.)))
        self.assertEqual(nested.contacts((.5,.2,.3)),intersect.contacts((.5,.2,.3)))
        self.assertEqual(region_from_spec(json.loads(json.dumps(region_spec(nested)))),nested)

    def test_membership_all_primitives_boundaries_open_and_moving(self):
        definitions=((SphereRegion(radius=2.),(2.,0.,0.),(1.,0.,0.),(3.,0.,0.)),
            (PlaneRegion(normal=(1.,0.,0.)),(0.,1.,1.),(1.,1.,1.),(-1.,1.,1.)),
            (BlockRegion(),(1.,.2,.3),(.2,.2,.3),(2.,.2,.3)),
            (CylinderRegion(radius=2.,lower=-1.,upper=1.),(2.,0.,0.),(1.,0.,0.),(3.,0.,0.)),
            (ConeRegion(radii=(2.,1.),lower=-1.,upper=1.),(1.5,0.,0.),(.5,0.,0.),(3.,0.,0.)),
            (PrismRegion(tilts=(.2,.1,-.1)),(-1.,-1.,-1.),(0.,0.,0.),(3.,0.,0.)),
            (EllipsoidRegion(semiaxes=(2.,3.,4.)),(2.,0.,0.),(1.,0.,0.),(3.,0.,0.)))
        for region,boundary,inside,outside in definitions:
            self.assertTrue(region_contains(region,boundary))
            self.assertFalse(region_contains(replace(region,side='out'),boundary))
            self.assertTrue(region_contains(region,inside))
            self.assertFalse(region_contains(region,outside))
        opened=OpenRegion(BlockRegion((0.,2.,0.,2.,0.,2.)),(2,))
        self.assertTrue(region_contains(opened,(1.,1.,1.)))
        self.assertFalse(region_contains(opened,(2.2,1.,1.)))
        moved=MovingRegion(SphereRegion(radius=2.),displacement=('s',0.,0.))
        self.assertTrue(region_contains(moved,(6.,0.,0.),step=5))
        self.assertFalse(region_contains(moved,(2.,0.,0.),step=5))
        union=UnionRegion((opened,SphereRegion((3.,1.,1.),1.5)))
        s=state((2.2,1.2,1.3));law=PlanarWall(method='harmonic',epsilon=.4,cutoff=1.)
        self.assertAlmostEqual(evaluate(s,[RegionWall(union,law)]).energy,
            evaluate(s,[RegionWall(union.regions[1],law)]).energy)

    def test_cartesian_and_full_affine_work_on_fixed_contact_branches(self):
        definitions=((UnionRegion((SphereRegion((0.,0.,0.),2.),SphereRegion((5.,0.,0.),2.)),side='out'),(2.3,.2,.1)),
            (IntersectionRegion((BlockRegion((-2.,2.,-2.,2.,-2.,2.)),SphereRegion((.2,0.,0.),2.))),(.7,.6,.3)))
        h=1e-6
        for region,point in definitions:
            s=state(point);p=RegionWall(region,PlanarWall(method='harmonic',epsilon=.7,cutoff=1.5),virial_mode='position')
            actual=evaluate(s,[p],virial=True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            for axis in range(3):
                energies=[]
                for sign in (-1,1):
                    x=list(point);x[axis]+=sign*h;energies.append(evaluate(state(x),[p]).energy)
                self.assertAlmostEqual(actual.forces[0][axis],-(energies[1]-energies[0])/(2*h),delta=2e-9)
            for work,(a,b) in zip(actual.virial+actual.virial_lower,
                    ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                energies=[]
                for sign in (-1,1):
                    x=tuple(v+sign*h*point[a] if axis==b else v for axis,v in enumerate(point))
                    energies.append(evaluate(state(x),[p]).energy)
                self.assertAlmostEqual(work,-(energies[1]-energies[0])/(2*h),delta=2e-9)

    def test_independent_child_motion_work_and_zero_total_force(self):
        inside=IntersectionRegion(planes())
        region=MovingRegion(inside,displacement=(0.,0.,'v*(s+t)'),angle='w*(s+t)',
            parameters=(('v',.001),('w',-.002),('t',0.)))
        p=RegionWall(region,PlanarWall(method='harmonic',epsilon=.7,cutoff=3.))
        s=replace(state((2.,2.,1.)),step=7);h=1e-5
        ep=evaluate(s,[replace(p,region=phase(region,h))]).energy
        em=evaluate(s,[replace(p,region=phase(region,-h))]).energy
        self.assertAlmostEqual(p.driving_derivative(s),(ep-em)/(2*h),delta=5e-10)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        walls=IntersectionRegion((MovingRegion(PlaneRegion(normal=(1.,0.,0.)),displacement=('0.01*s',0.,0.)),
            MovingRegion(PlaneRegion(origin=(4.,0.,0.),normal=(-1.,0.,0.)),displacement=('-0.02*s',0.,0.))))
        p=RegionWall(walls,PlanarWall(method='harmonic',epsilon=1.,cutoff=3.));s=state((2.,1.,1.))
        self.assertEqual(evaluate(s,[p]).forces,((0.,0.,0.),))
        self.assertAlmostEqual(p.driving_derivative(s),.06,delta=1e-17)

    def test_invalid_children_and_exposed_surface_rejection(self):
        a,b=SphereRegion(),SphereRegion(center=(3.,0.,0.))
        for cls in (UnionRegion,IntersectionRegion):
            for children in ((),(a,),(a,a),(a,object())):
                with self.assertRaises(ValueError):cls(children)
            with self.assertRaises(ValueError):cls((a,b),side='bad')
        with self.assertRaisesRegex(ValueError,'on or outside'):
            IntersectionRegion((a,PlaneRegion(normal=(1.,0.,0.)))).contacts((0.,.2,.3))

    @skipUnless(np is not None,'requires arrays extra')
    def test_nested_moving_protocol_continuation_after_deleting_input(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        region=IntersectionRegion(planes())
        p=RegionWall(region,PlanarWall(method='harmonic',epsilon=.7,cutoff=3.),virial_mode='position')
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'run.json';checkpoint=root/'continued.npz'
            path.write_text(json.dumps(dict(version=1,positions=[[2,2,2]],velocities=[[.03,.02,.01]],masses=[1],box=[16,17,18],
                potentials=[potential_spec(p)],dt=.0001,stages=[dict(name='free',steps=4),dict(name='pressure',steps=6,
                    npt=dict(temperature=.1,pressure=.001,tdamp=.3,pdamp=1.))])))
            frames=list(run_protocol(read_run(path),pressure=True));save_checkpoint(checkpoint,frames[2]);path.unlink()
            actual=list(restart(checkpoint,steps=None,pressure=True))
            self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                self.assertEqual(a.extended_energy,b.extended_energy)


if __name__=='__main__':
    import unittest
    unittest.main()

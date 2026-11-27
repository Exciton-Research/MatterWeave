"""Closest-point oracles, convex projection and restart for more primitives."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import fsum,hypot,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (ConeRegion,CylinderRegion,PrismRegion,BlockRegion,EllipsoidRegion,SphereRegion,
                        RegionWall,ExpressionWall,State,Cell,evaluate)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


def precise_ellipsoid(axes,point):
    with localcontext() as context:
        context.prec = 80
        a = tuple(Decimal.from_float(v) for v in axes)
        p = tuple(Decimal.from_float(v) for v in point)
        b = tuple(v*v for v in a)
        inside = sum((x/r)**2 for x,r in zip(p,a)) < 1
        lo,hi = (-min(b),Decimal(0)) if inside else (Decimal(0),sum(abs(x)*r for x,r in zip(p,a)))
        for _ in range(300):
            mid = (lo+hi)/2
            value = sum((r*x/(s+mid))**2 for r,x,s in zip(a,p,b))-1
            if value > 0:
                lo = mid
            else:
                hi = mid
        lagrange = (lo+hi)/2
        q = tuple(s*x/(s+lagrange) for s,x in zip(b,p))
        delta = tuple(x-y for x,y in zip(p,q))
        distance = sum(v*v for v in delta).sqrt()
        return float(distance),tuple(float(v/distance) for v in delta)


class MoreRegionShapes(TestCase):
    def test_ellipsoid_decimal_projection_and_sphere_limit(self):
        for axes,point in product(((3.,2.,1.),(1.,3.,2.),(2.,2.,1.)),
                                  ((.2,.3,.4),(3.2,2.1,1.2),(-.2,.3,-.4))):
            side = 'in' if sum((x/a)**2 for x,a in zip(point,axes)) < 1 else 'out'
            actual = EllipsoidRegion(semiaxes=axes,side=side).contacts(point)[0]
            expected = precise_ellipsoid(axes,point)
            self.assertAlmostEqual(actual[0],expected[0],delta=3e-15)
            for a,b in zip(actual[1],expected[1]):
                self.assertAlmostEqual(a,b,delta=3e-15)
        for side,point in (('in',(.2,.3,.4)),('out',(3.2,2.1,1.2))):
            a = EllipsoidRegion(semiaxes=(3.,)*3,side=side).contacts(point)[0]
            b = SphereRegion(radius=3.,side=side).contacts(point)[0]
            self.assertAlmostEqual(a[0],b[0],places=14)
            for x,y in zip(a[1],b[1]):
                self.assertAlmostEqual(x,y,places=14)

    def test_interior_poles_nonunique_normals_and_near_axis_points(self):
        shape = EllipsoidRegion(semiaxes=(3.,2.,1.))
        distance,normal = shape.contacts((.5,0.,0.))[0]
        qx = 9*.5/8
        qz = sqrt(1.-qx*qx/9)
        self.assertAlmostEqual(distance,hypot(qx-.5,qz),places=14)
        self.assertIsNone(normal)
        for tiny in (1e-10,1e-30,1e-100,1e-200):
            d,n = shape.contacts((.5,0.,tiny))[0]
            self.assertAlmostEqual(d,distance-tiny*qz/distance,delta=3e-15)
            self.assertLess(n[2],-.99)
        self.assertIsNone(shape.contacts((0.,0.,0.))[0][1])
        self.assertEqual(shape.contacts((0.,0.,.5))[0],(.5,(0.,0.,-1.)))

    def test_prism_projection_optimality_and_untilted_limit(self):
        p = PrismRegion((1.,4.,2.,6.,3.,8.),(1.2,-.6,.8),side='out')
        vectors = p._cell.vectors
        for point in product((-1.,3.,7.),(0.,4.,9.),(1.,5.,11.)):
            delta = tuple(x-lo for x,lo in zip(point,p.bounds[::2]))
            frac = p._cell.fractional(delta)
            if all(0. <= a <= 1. for a in frac):
                continue
            d,n = p.contacts(point)[0]
            nearest = tuple(x-d*v for x,v in zip(delta,n))
            weights = p._cell.fractional(nearest)
            self.assertTrue(all(-3e-15 <= a <= 1.+3e-15 for a in weights))
            self.assertTrue(any(abs(a) < 3e-15 or abs(a-1.) < 3e-15 for a in weights))
            for w,edge in zip(weights,vectors):
                component = fsum(a*b for a,b in zip(n,edge))
                if 1e-12 < w < 1.-1e-12:
                    self.assertAlmostEqual(component,0.,delta=3e-14)
                elif w < .5:
                    self.assertLessEqual(component,3e-14)
                else:
                    self.assertGreaterEqual(component,-3e-14)
        for side,point in (('in',(2.,3.,4.)),('out',(5.,7.,9.))):
            a = replace(p,tilts=(0.,)*3,side=side).contacts(point)
            b = BlockRegion(p.bounds,side).contacts(point)
            for (da,na),(db,nb) in zip(a,b):
                self.assertAlmostEqual(da,db,places=14)
                for x,y in zip(na,nb):
                    self.assertAlmostEqual(x,y,places=14)

    def test_cone_cylinder_limit_caps_apex_and_validation(self):
        for axis,side in product('xyz',('in','out')):
            shape = ConeRegion(axis=axis,radii=(2.,2.),lower=-2.,upper=4.,side=side)
            cylinder = CylinderRegion(axis=axis,radius=2.,lower=-2.,upper=4.,side=side)
            point = [0.,0.,0.]
            i = 'xyz'.index(axis)
            point[i],point[(i+1)%3] = (0.,1.) if side == 'in' else (4.8,2.6)
            for (da,na),(db,nb) in zip(shape.contacts(point),cylinder.contacts(point)):
                self.assertAlmostEqual(da,db,places=14)
                for x,y in zip(na,nb):
                    self.assertAlmostEqual(x,y,places=14)
        shape = ConeRegion(radii=(2.,0.),lower=0.,upper=4.,side='out')
        self.assertEqual(shape.contacts((0.,0.,5.)),((1.,(0.,0.,1.)),))
        result = evaluate(State((0,),(1.,),((0.,0.,5.),),((0.,0.,0.),)),
            [RegionWall(shape,ExpressionWall('(r-rc)^2',cutoff=2.))])
        self.assertEqual((result.energy,result.forces),(1.,((0.,0.,2.),)))
        # A y-axis cone cap restores along y; its lateral wall is inactive.
        shape = ConeRegion(axis='y',center=(5.,5.,5.),radii=(3.,1.5),lower=2.,upper=8.)
        result = evaluate(State((0,),(1.,),((5.,2.6,5.),),((0.,0.,0.),)),
            [RegionWall(shape,ExpressionWall('.1*(r-rc)^2',cutoff=1.4))])
        self.assertAlmostEqual(result.forces[0][1],.16)
        self.assertEqual((result.forces[0][0],result.forces[0][2]),(0.,0.))
        for kwargs in (dict(radii=(0.,0.)),dict(lower=2.,upper=1.),dict(axis='bad')):
            with self.assertRaises(ValueError):
                ConeRegion(**kwargs)
        with self.assertRaises(ValueError):
            EllipsoidRegion(semiaxes=(1.,0.,2.))
        for shape in (ConeRegion(),PrismRegion(tilts=(1.,.2,-.3)),EllipsoidRegion(semiaxes=(3.,2.,1.))):
            p = RegionWall(shape)
            self.assertEqual(potential_from_spec(potential_spec(p)),p)


@skipUnless(np is not None,'requires arrays extra')
class ShapeRestart(TestCase):
    def test_exact_triclinic_restart_for_each_shape(self):
        from matterweave import TriclinicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        shapes = ((ConeRegion(center=(5.,5.,5.),radii=(2.,1.),lower=2.,upper=7.),(5.8,5.3,3.)),
                  (PrismRegion((3.,7.,3.,7.,3.,7.),(.4,.2,-.3)),(4.,5.,4.)),
                  (EllipsoidRegion((5.,5.,5.),(3.,2.5,2.)),(6.8,5.9,5.7)))
        for shape,point in shapes:
            p = RegionWall(shape,ExpressionWall('.1*(r-rc)^2'),virial_mode='position')
            frames = list(periodic_md([point],[(.1,.2,.3)],Cell((12.,)*3),potentials=[p],
                dt=.0001,steps=6,npt=TriclinicNPT(.2,.001,.2,1.),pressure=True))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for key in ('positions','velocities','forces','npt_rates'):
                        np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.extended_energy,b.extended_energy)

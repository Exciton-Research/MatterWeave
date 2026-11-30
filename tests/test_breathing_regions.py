#!/usr/bin/env python3
"""Radius geometry, deformation work and MDR contact-point velocities."""

from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (BreathingRegion,SphereRegion,CylinderRegion,MovingRegion,PlaneRegion,
    IntersectionRegion,UnionRegion,MDRContact,RegionWall,PlanarWall,State,Cell,evaluate,
    velocity_verlet,NoseHoover,Langevin,region_contains)
from matterweave.regions import region_spec,region_from_spec
from matterweave.region_boolean import contact_events

try:
    import numpy as np
except ImportError:
    np=None


def particle(point=(5.499,4.,4.),velocity=(.4,.1,.02),step=0):
    return State((0,),(1.,),(point,),(velocity,),Cell((12.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),),step=step)


class BreathingGeometry(TestCase):
    def test_radius_expression_membership_and_serialized_contract(self):
        r=BreathingRegion(SphereRegion((4.,)*3,2.),'R+a*s',parameters=(('R',2.),('a',.01)),start_step=3);self.assertEqual(r.sample(7),(2.04,.01));self.assertEqual(region_from_spec(region_spec(r)),r);self.assertTrue(region_contains(r,(6.01,4.,4.),step=7));self.assertFalse(region_contains(r,(6.01,4.,4.),step=0))
        for args in ((PlaneRegion(),2.),(SphereRegion(),0.),(SphereRegion(),'-1'),(SphereRegion(),'sqrt(-1)')):
            with self.assertRaises(ValueError):BreathingRegion(*args)
        with self.assertRaises(ValueError):r.sample(-1)
        with self.assertRaises(ValueError):BreathingRegion(SphereRegion(),'1-.1*s').sample(11)

    def test_analytic_work_for_inside_outside_caps_and_composed_motion(self):
        for base,point in ((SphereRegion((4.,)*3,2.),(5.7,4.,4.)),(SphereRegion((4.,)*3,2.,'out'),(6.3,4.,4.)),(CylinderRegion(center=(4.,)*3,radius=2.,lower=3.,upper=6.),(5.7,4.,3.2))):
            r=BreathingRegion(base,'2+.001*s');p=RegionWall(r,PlanarWall(method='harmonic',epsilon=3.,cutoff=1.));s=particle(point,step=7);h=1e-5;plus=replace(p,region=replace(base,radius=2.007+h*.001));minus=replace(p,region=replace(base,radius=2.007-h*.001));expected=(evaluate(s,[plus]).energy-evaluate(s,[minus]).energy)/(2*h);self.assertAlmostEqual(p.driving_derivative(s),expected,places=9)
            moving=MovingRegion(r,displacement=('.0001*s',0.,0.),origin=(4.,)*3,angle='.0002*s');self.assertTrue(contact_events(moving,point,step=7));self.assertEqual(region_from_spec(region_spec(moving)),moving)

    def test_boolean_complements_and_exposure_preserve_deformation_work(self):
        a=BreathingRegion(SphereRegion((4.,)*3,2.),'2+.001*s');b=SphereRegion((5.,4.,4.),2.);union=UnionRegion((a,b));point=(2.2,4.,4.);events=contact_events(union,point,step=7);self.assertEqual(len(events),1);self.assertEqual(events[0][2],(-.001,0.,0.));self.assertFalse(region_contains(replace(union,side='out'),point,step=7));self.assertTrue(contact_events(replace(union,side='out'),(1.,4.,4.),step=7))


class BreathingMDR(TestCase):
    def test_constant_radius_is_exactly_the_primitive_integration(self):
        for base,point,velocity in ((SphereRegion((4.,)*3,2.),(5.499,4.,4.),(.4,.1,.02)),(SphereRegion((4.,)*3,2.,'out'),(6.501,4.,4.),(-.4,.1,.02)),(CylinderRegion(axis='x',center=(4.,)*3,radius=2.,lower=3.,upper=6.),(3.501,5.499,4.),(-.2,.4,.1))):
            p=MDRContact(young=1000.,yield_stress=3.,region_walls=((base,None),),wall_dt=.0002);q=replace(p,region_walls=((BreathingRegion(base,2.),None),));s=particle(point,velocity);self.assertEqual(list(velocity_verlet(s,[p],.0002,80)),list(velocity_verlet(s,[q],.0002,80)))

    def test_raw_radius_difference_and_cap_velocity(self):
        for base in (SphereRegion((4.,)*3,2.),CylinderRegion(center=(4.,)*3,radius=2.,lower=3.,upper=6.)):
            r=BreathingRegion(base,'2-.00001*s');p=MDRContact(region_walls=((r,None),),wall_dt=.0002);s=particle((5.51,4.,3.49),(0.,)*3,step=7) if type(base) is CylinderRegion else particle((5.51,4.,4.),(0.,)*3,step=7);row=p._region_geometry(s,r)[0];speed=float((Fraction(r.sample(7)[0])-Fraction(r.sample(6)[0]))/Fraction(.0002));self.assertEqual(row[7],(-speed,0.,0.))
            if type(base) is CylinderRegion:self.assertEqual(p._region_geometry(s,r,face=1)[0][7],(0.,)*3)
        fast=BreathingRegion(SphereRegion((4.,)*3,2.),'3-s');p=MDRContact(region_walls=((fast,None),),wall_dt=1e-308);self.assertEqual(p._region_geometry(particle((5.51,4.,4.),(0.,)*3,step=1),fast)[0][7],(1e308,0.,0.))
        with self.assertRaisesRegex(ValueError,'wall_dt'):replace(p,wall_dt=None)

    def test_shape_velocity_rotates_and_uses_current_curvature(self):
        r=MovingRegion(BreathingRegion(SphereRegion((4.,)*3,2.),'2-.00001*s'),origin=(4.,)*3,angle='pi/2');p=MDRContact(region_walls=((r,None),),wall_dt=.0002);s=particle((4.,5.51,4.),(0.,)*3,step=7);row=p._region_geometry(s,r)[0];self.assertAlmostEqual(row[7][1],.05,places=10);self.assertAlmostEqual(row[5],.5/(1-.5/r.region.sample(7)[0]),places=15)
        r=MovingRegion(BreathingRegion(CylinderRegion(axis='x',center=(4.,)*3,radius=2.),'2-.00001*s'),origin=(4.,)*3,angle='pi/2');p=replace(p,region_walls=((r,None),));row=p._region_geometry(particle((5.51,4.,4.),(0.,)*3,step=7),r)[0];self.assertAlmostEqual(row[7][0],.05,places=10);self.assertAlmostEqual(row[7][1],0.,places=15);self.assertAlmostEqual(row[5],.5/(1-.5/(2*r.region.sample(7)[0])),places=15)


@skipUnless(np is not None,'requires arrays extra')
class BreathingFrames(TestCase):
    def test_active_boolean_nve_nvt_langevin_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        r=IntersectionRegion((BreathingRegion(SphereRegion((4.,)*3,2.),'2-.000002*s'),PlaneRegion((0.,3.,0.),(0.,1.,0.))));p=MDRContact(young=1000.,yield_stress=3.,region_walls=((r,None),),wall_dt=.0002);s=particle()
        with TemporaryDirectory() as tmp:
            for options in ({},dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,93,omega=True))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=.0002,steps=60,pressure=True,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[40]);after=list(restart(path,steps=20,pressure=True));self.assertEqual(len(after),len(frames[40:]))
                for a,b in zip(after,frames[40:]):
                    for field in ('positions','velocities','forces','radii','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.contact_history,b.contact_history);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

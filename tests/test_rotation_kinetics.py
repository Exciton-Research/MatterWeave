"""Collective rotational bias removal and source-compatible DOF."""

from dataclasses import replace
from math import fsum
from unittest import TestCase

from matterweave import State,rotation_kinetics,momentum_correction,kinetic_analysis
from tests.test_mofff import system


def rotating_fixture(scale=1.,thermal=0.):
    positions=tuple(tuple(scale*v for v in row) for row in ((1.,0.,0.),(-1.,0.,0.),(0.,1.,0.),(0.,-1.,0.),(0.,0.,1.),(0.,0.,-1.)));omega=(.1,-.2,.3);rows=[]
    for x,y,z in positions:rows.append((omega[1]*z-omega[2]*y+thermal*x/scale,omega[2]*x-omega[0]*z+thermal*y/scale,omega[0]*y-omega[1]*x+thermal*z/scale))
    return State(range(6),(1.,)*6,positions,tuple(rows))


class RotationKineticPhysics(TestCase):
    def test_closed_rigid_motion_and_radial_thermal_field(self):
        for amplitude in (0.,.02):
            s=rotating_fixture(thermal=amplitude);r=rotation_kinetics(s);self.assertAlmostEqual(r.energy,3*amplitude**2,delta=5e-18);self.assertEqual(r.kinetics.degrees_of_freedom,15.);self.assertAlmostEqual(r.temperature,6*amplitude**2/15,delta=1e-18)
            for a,b in zip(r.angular_velocity,(.1,-.2,.3)):self.assertAlmostEqual(a,b,delta=6e-17)
            self.assertEqual(r.rotation_rank,3)

    def test_boost_and_prefix_bias_invariance(self):
        s=rotating_fixture(thermal=.02);a=rotation_kinetics(s);boost=(2.,-3.,4.);boosted=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,boost)) for row in s.velocities));b=rotation_kinetics(boosted)
        self.assertAlmostEqual(a.energy,b.energy,delta=6e-17);self.assertEqual(b.center_velocity,boost);self.assertAlmostEqual(rotation_kinetics(boosted,bias=(boost,)*6).energy,a.energy,delta=6e-17)
        for original,stream,thermal in zip(s.velocities,a.streaming_velocities,a.thermal_velocities):
            for v,b,u in zip(original,stream,thermal):self.assertAlmostEqual(v,b+u,delta=6e-17)

    def test_projection_matches_momentum_correction_and_preserves_spin(self):
        s=replace(system(),radii=(.2,)*4,angular_velocities=((10.,20.,30.),)*4);r=rotation_kinetics(s);expected=kinetic_analysis(momentum_correction(s,angular=True).state);self.assertAlmostEqual(r.energy,expected.energy,delta=1e-18);self.assertEqual(r.thermal_velocities,expected.thermal_velocities)
        plain=replace(s,radii=None,angular_velocities=None);self.assertEqual(rotation_kinetics(plain),r)

    def test_rank_deficiency_and_length_units(self):
        s=State(range(4),(1.,)*4,tuple((x,0.,0.) for x in (-2.,-1.,1.,2.)),tuple((.02*x,.3*x,-.2*x) for x in (-2.,-1.,1.,2.)));r=rotation_kinetics(s);self.assertEqual(r.rotation_rank,2);self.assertAlmostEqual(r.energy,.002,delta=2e-18)
        for scale in (1e-100,1e100):
            scaled=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions));actual=rotation_kinetics(scaled);self.assertEqual(actual.rotation_rank,2);self.assertAlmostEqual(actual.energy,r.energy,delta=2e-18)
        one=State((0,),(1.,),((0.,)*3,),((1e200,0.,0.),));self.assertEqual(rotation_kinetics(one).energy,0.)

    def test_selection_planarity_and_explicit_dof(self):
        s=rotating_fixture(thermal=.02);r=rotation_kinetics(s,ids=iter((0,1,2,3)));self.assertEqual(r.kinetics.ids,(0,1,2,3));self.assertEqual(r.kinetics.degrees_of_freedom,9.);self.assertEqual(rotation_kinetics(s,ids=()).temperature,0.);self.assertEqual(rotation_kinetics(s,extra_dof=6).kinetics.degrees_of_freedom,12.)
        planar=State(range(4),(1.,)*4,s.positions[:4],s.velocities[:4]);self.assertEqual(rotation_kinetics(planar,dimension=2).kinetics.degrees_of_freedom,6.)
        with self.assertRaises(ValueError):rotation_kinetics(s,dimension=2)

    def test_invalid_options(self):
        s=system()
        for options in (dict(ids=(999,)),dict(max_atoms=1),dict(dimension=True),dict(eigen_tolerance=1.),dict(eigen_tolerance=-1.),dict(ids=(),eigen_tolerance=1.),dict(extra_dof=100),dict(bias=()),dict(boltzmann=0)):
            with self.assertRaises(ValueError):rotation_kinetics(s,**options)

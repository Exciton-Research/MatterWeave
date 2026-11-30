"""Intrinsic kinetic energy, frame conventions and finite-particle DOF."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import cos,fsum,sin
from unittest import TestCase

from matterweave import State,finite_kinetics
from matterweave.rotation import to_space
from tests.test_mofff import system


def body_oracle(s):
    """100-digit explicit quaternion matrix, inverse inertia and world products."""
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;energy=D(0);tensor=[D(0)]*6
        for mass,axes,q,momentum in zip(s.masses,s.semiaxes,s.quaternions,s.angular_momenta):
            if not any(axes):continue
            m=D(mass);a,b,c=map(D,axes);w,x,y,z=map(D,q);rotation=((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)),(2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)),(2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)));inertia=(m*(b*b+c*c)/5,m*(a*a+c*c)/5,m*(a*a+b*b)/5);L=tuple(map(D,momentum));body=tuple(sum(rotation[j][i]*L[j] for j in range(3)) for i in range(3));omega=tuple(sum(rotation[j][i]*body[i]/inertia[i] for i in range(3)) for j in range(3));energy+=sum(l*l/i for l,i in zip(body,inertia))/2
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):tensor[k]+=(L[a]*omega[b]+L[b]*omega[a])/2
        return float(energy),tuple(map(float,tensor))


class FiniteKineticPhysics(TestCase):
    def test_sphere_energy_tensor_and_rotational_degrees(self):
        s=replace(system(),radii=(.2,.3,.4,.5),angular_velocities=((.1,.2,.3),)*4);r=finite_kinetics(s);self.assertEqual(r.degrees_of_freedom,21.);self.assertAlmostEqual(r.energy,s.kinetic_energy,delta=8e-18);self.assertEqual(r.tensor,r.source_tensor);self.assertAlmostEqual(r.temperature,2*r.energy/21,delta=1e-18)
        spin=finite_kinetics(s,mode='rotate');self.assertEqual(spin.degrees_of_freedom,12.);self.assertEqual(spin.translational_energy,0.);self.assertAlmostEqual(spin.energy,s.rotational_kinetic_energy,delta=2e-18)

    def test_body_world_tensor_against_100_digit_oracle(self):
        s=replace(system(),masses=(1.,2.,3.,4.),semiaxes=((.2,.3,.4),)*4,quaternions=tuple((cos(a),0.,sin(a),0.) for a in (.1,.2,.3,.4)),angular_momenta=((.01,.02,.03),)*4);r=finite_kinetics(s,mode='rotate');energy,tensor=body_oracle(s);self.assertAlmostEqual(r.energy,energy,delta=8e-18)
        for a,b in zip(r.tensor,tensor):self.assertAlmostEqual(a,b,delta=2e-17)
        self.assertNotEqual(r.tensor,r.source_tensor);self.assertAlmostEqual(fsum(r.tensor[:3]),2*r.energy,delta=2e-17)

    def test_body_source_cross_moments_are_explicit(self):
        s=State((0,),(2.,),((0.,)*3,),((0.,)*3,),semiaxes=((1.,2.,3.),),angular_momenta=((.2,.3,.4),));r=finite_kinetics(s,mode='rotate');a,b,c=s.principal_moments_of_inertia[0];x,y,z=(l/i for l,i in zip(s.angular_momenta[0],(a,b,c)));expected=(a*x*x,b*y*y,c*z*z,a*x*y,b*x*z,c*y*z)
        for actual,value in zip(r.source_tensor,expected):self.assertAlmostEqual(actual,value,delta=2e-17)
        self.assertAlmostEqual(r.rotational_tensor[3],.5*(a+b)*x*y,delta=2e-17)

    def test_mixed_slots_group_bias_and_constraint_counts(self):
        s=replace(system(),semiaxes=((0.,)*3,((.2,.3,.4)),((.2,.3,.4)),((.2,.3,.4))),angular_momenta=((0.,)*3,(.01,.02,.03),(.01,.02,.03),(.01,.02,.03)));self.assertEqual(finite_kinetics(s).degrees_of_freedom,18.);self.assertEqual(finite_kinetics(s,mode='rotate',ids=(0,)).energy,0.);self.assertEqual(finite_kinetics(s,ids=()).degrees_of_freedom,0.)
        com=finite_kinetics(s,remove_com=True);boost=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,(2.,-3.,4.))) for row in s.velocities));self.assertAlmostEqual(com.energy,finite_kinetics(boost,remove_com=True).energy,delta=2e-16)
        partial=finite_kinetics(s,axes=(1,0,1));self.assertEqual(partial.degrees_of_freedom,14.);self.assertEqual(partial.translational_tensor[1],0.);constrained=replace(s,removed_dof=2);self.assertEqual(finite_kinetics(constrained).degrees_of_freedom,16.)
        with self.assertRaises(ValueError):finite_kinetics(constrained,ids=(1,2))
        self.assertEqual(finite_kinetics(constrained,ids=()).energy,0.)

    def test_planar_spheres_and_bodies(self):
        s=replace(system(),radii=(.2,)*4,angular_velocities=((100.,200.,.3),)*4);r=finite_kinetics(s,dimension=2);self.assertEqual(r.degrees_of_freedom,10.);self.assertEqual(r.tensor[2],.4*4*.2*.2*.3*.3);self.assertEqual(r.rotational_tensor[0],0.)
        s=replace(system(),semiaxes=((.2,.3,.4),)*4,angular_momenta=((0.,0.,.03),)*4);self.assertEqual(finite_kinetics(s,dimension=2,mode='rotate').degrees_of_freedom,4.)
        with self.assertRaises(ValueError):finite_kinetics(replace(s,angular_momenta=((.01,0.,.03),)*4),dimension=2)

    def test_extreme_spin_and_unused_translation(self):
        s=State((0,),(1e-200,),((0.,)*3,),((1e200,0.,0.),),radii=(1.,),angular_velocities=((1e100,0.,0.),));r=finite_kinetics(s,mode='rotate');self.assertAlmostEqual(r.energy,.2,delta=6e-17)
        s=State((0,),(1e-200,),((0.,)*3,),((0.,)*3,),semiaxes=((1.,1.,1.),),angular_momenta=((1e-100,0.,0.),));r=finite_kinetics(s,mode='rotate');self.assertAlmostEqual(r.energy,1.25,delta=5e-16)

    def test_invalid_options_and_limits(self):
        s=replace(system(),radii=(.2,)*4)
        for options in (dict(mode='bad'),dict(dimension=True),dict(max_atoms=1),dict(ids=(999,)),dict(extra_dof=30),dict(boltzmann=0),dict(mode='rotate',axes=(1,2,0)),dict(dimension=2,axes=(1,1,1))):
            with self.assertRaises(ValueError):finite_kinetics(s,**options)
        with self.assertRaises(ValueError):finite_kinetics(system())

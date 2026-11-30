"""Cundall force/torque signs, mechanical work and bounded scale fields."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import nextafter,ulp
from unittest import TestCase

from matterweave import State,CundallDamping,cundall_damping,UniformField,IntrinsicTorque,evaluate,velocity_verlet
from tests.test_sphere_rotational_drag import system
from tests.test_velocity_initialization import permuted


FORCES=((.1,-.2,.3),(-.4,.5,-.6),(.7,-.8,.9),(-1.,1.1,-1.2))
TORQUES=tuple(tuple(v*.01 for v in row) for row in FORCES)


def literal(s,forces,torques,gamma_l,gamma_a,scales,ids=None):
    with localcontext() as context:
        context.prec=100;D=Decimal;selected=set(s.ids if ids is None else ids);updated=[];ideal=D(0);actual=D(0)
        for gamma,old,velocities in ((gamma_l,forces,s.velocities),(gamma_a,torques,s.angular_velocities)):
            rows=[]
            for i,row in enumerate(old):
                values=[]
                for f,v in zip(row,velocities[i]):
                    sign=D(-1) if D(f)*D(v)<0 else D(1);new=float(D(f)*(1-D(gamma)*D(scales[i])*sign)) if s.ids[i] in selected else f;values.append(new)
                    if s.ids[i] in selected:ideal+=D(gamma)*D(scales[i])*abs(D(f)*D(v));actual+=(D(f)-D(new))*D(v)
                rows.append(tuple(values))
            updated.append(tuple(rows))
        return *updated,float(ideal),float(actual)


class DampedForces:
    """Explicit example: damp only these child terms before adding others."""
    dynamics_only=True
    velocity_dependent=True
    requires_spheres=True

    def __init__(self,policy,terms):self.policy=policy;self.terms=terms
    def evaluate(self,state):return self._evaluate(state,False)
    def evaluate_with_virial(self,state):return self._evaluate(state,True)
    def _evaluate(self,state,virial):
        base=evaluate(state,self.terms,virial=virial);response=self.policy.apply(state,base.forces,base.torques)
        return replace(base,forces=response.forces,torques=response.torques)


class CundallDampingPhysics(TestCase):
    def test_100_digit_force_torque_groups_types_signed_coefficients_and_power(self):
        s=system();scales=(.5,-2.,.5,-2.)
        for linear,angular,ids in product((-.2,0.,.8,1.,2.),(0.,.3),(None,s.ids[::2],())):
            policy=CundallDamping(linear,angular,particles=ids,type_scales=((1,.5),(2,-2.)));r=policy.apply(s,FORCES,TORQUES);f,t,p,a=literal(s,FORCES,TORQUES,linear,angular,scales,ids);self.assertEqual((r.forces,r.torques,r.damping_power,r.removed_power),(f,t,p,a));self.assertEqual(r.ids,tuple(pid for pid in s.ids if ids is None or pid in ids))

    def test_zero_velocity_uses_positive_sign_and_closed_work(self):
        s=State((0,),(2.,),((0.,)*3,),((1.,-2.,0.),),radii=(.5,),angular_velocities=((2.,0.,-1.),));r=cundall_damping(s,((4.,3.,-2.),),((1.,-2.,-3.),),gamma_linear=.5,gamma_angular=.25);self.assertEqual(r.forces,((2.,4.5,-1.),));self.assertEqual(r.torques,((.75,-1.5,-2.25),));self.assertEqual(r.damping_power,6.25);self.assertEqual(r.removed_power,6.25)
        zero=replace(s,velocities=((0.,)*3,),angular_velocities=((0.,)*3,));r=cundall_damping(zero,((4.,3.,-2.),),((1.,-2.,-3.),),gamma_linear=1.,gamma_angular=1.);self.assertEqual(r.forces,((0.,)*3,));self.assertEqual(r.torques,((0.,)*3,));self.assertEqual(r.removed_power,0.)

    def test_expression_scales_current_state_radius_parameters_and_active_group(self):
        s=replace(system(),step=4);policy=CundallDamping(.8,.2,particles=(0,2),scale='factor*radius^2*(1+.01*s)+.1*x',parameters=(('factor',2.),));r=policy.apply(s,FORCES,TORQUES);scales=tuple(2*radius**2*1.04+.1*(point[0]%s.cell.lengths[0]) for radius,point in zip(s.radii,s.positions));f,t,p,a=literal(s,FORCES,TORQUES,.8,.2,scales,(0,2))
        for rows,target in ((r.forces,f),(r.torques,t)):
            for row,other in zip(rows,target):
                for value,expected in zip(row,other):self.assertAlmostEqual(value,expected,delta=8*ulp(max(1.,abs(expected))))
        self.assertAlmostEqual(r.removed_power,a,delta=8*ulp(max(1.,abs(a))));self.assertEqual(CundallDamping(0.,0.,scale='1/(radius-radius)').apply(s,FORCES).forces,FORCES)

    def test_dimensional_products_sign_underflow_and_near_unit_cancellation(self):
        s=State((0,),(1.,),((0.,)*3,),((1e-200,0.,0.),),radii=(.5,),angular_velocities=((0.,)*3,));r=cundall_damping(s,((-1e-200,0.,0.),),gamma_linear=.5);self.assertEqual(r.forces[0][0],-1.5e-200)
        s=replace(s,velocities=((1e-10,0.,0.),));r=cundall_damping(s,((1e-300,0.,0.),),gamma_linear=1e308,scale=2.);self.assertAlmostEqual(r.forces[0][0]/(-2e8),1.,delta=3e-16);self.assertAlmostEqual(r.removed_power/.02,1.,delta=3e-16)
        s=replace(s,velocities=((1.,0.,0.),));r=cundall_damping(s,((1.,0.,0.),),gamma_linear=nextafter(1.,2.),scale=1.-2**-52);self.assertEqual(r.forces[0][0],2**-104)
        r=cundall_damping(replace(s,velocities=((1e-10,0.,0.),)),((1.7e308,0.,0.),),gamma_linear=2.);self.assertEqual(r.forces[0][0],-1.7e308)

    def test_ideal_and_actual_power_differ_for_unresolved_tiny_correction(self):
        s=State((0,),(1.,),((0.,)*3,),((1e200,0.,0.),),radii=(.5,),angular_velocities=((0.,)*3,));r=cundall_damping(s,((1e300,0.,0.),),gamma_linear=1e-300,scale=1e-100);self.assertEqual(r.forces,((1e300,0.,0.),));self.assertEqual(r.removed_power,0.);self.assertAlmostEqual(r.damping_power/1e100,1.,delta=3e-16)
        with self.assertRaises(ValueError):cundall_damping(replace(s,velocities=((1e308,0.,0.),)),((1e308,0.,0.),),gamma_linear=.5)

    def test_force_ordering_and_closed_constant_acceleration_and_spin(self):
        s=State((0,),(2.,),((0.,)*3,),((1.,0.,0.),),radii=(.5,),angular_velocities=((0.,0.,1.),));terms=(UniformField(force=(2.,0.,0.)),IntrinsicTorque((0.,0.,.2)));model=DampedForces(CundallDamping(.5,.25),terms);frames=list(velocity_verlet(s,(model,),.01,100));final=frames[-1][0];self.assertAlmostEqual(final.positions[0][0],1.25,delta=2e-14);self.assertAlmostEqual(final.velocities[0][0],1.5,delta=2e-14);self.assertAlmostEqual(final.angular_velocities[0][2],1.75,delta=2e-14)
        extra=UniformField(force=(2.,0.,0.));self.assertEqual(evaluate(s,(model,extra)).forces,((3.,0.,0.),));self.assertEqual(evaluate(s,(DampedForces(CundallDamping(.5,.25),(*terms,extra)),)).forces,((2.,0.,0.),))

    def test_permutation_equivariance_and_coordinate_basis_dependence(self):
        s=system();policy=CundallDamping(.3,.2,particles=(0,2));first=policy.apply(s,FORCES,TORQUES);order=(2,0,3,1);other=policy.apply(permuted(s,order),tuple(FORCES[i] for i in order),tuple(TORQUES[i] for i in order));self.assertEqual(other.forces,tuple(first.forces[i] for i in order));self.assertEqual(other.removed_power,first.removed_power)
        s=State((0,),(1.,),((0.,)*3,),((1.,1.,0.),),radii=(.5,),angular_velocities=((0.,)*3,));a=cundall_damping(s,((1.,-1.,0.),),gamma_linear=.5);rot=lambda row:((row[0]-row[1])/2**.5,(row[0]+row[1])/2**.5,row[2]);other=cundall_damping(replace(s,velocities=(rot(s.velocities[0]),)),(rot((1.,-1.,0.)),),gamma_linear=.5);self.assertNotEqual(other.forces[0],rot(a.forces[0]));self.assertGreater(a.damping_power,other.damping_power)

    def test_validation_shapes_bounds_and_bounded_input_iterators(self):
        s=system()
        for options in (dict(gamma_linear=True),dict(gamma_angular=float('nan')),dict(max_atoms=0),dict(max_operations=0),dict(particles=(0,0)),dict(type_scales=((1,.5),(1,2.))),dict(type_scales=((1,2.),),scale=1.),dict(scale='unknown'),dict(parameters=(('factor',True),))):
            with self.assertRaises(ValueError):CundallDamping(**options)
        for forces,torques in ((FORCES[:3],None),(FORCES+FORCES,None),(((1.,2.),)*4,None),(((True,0.,0.),)*4,None),(((float('inf'),0.,0.),)*4,None),(FORCES,TORQUES[:3])):
            with self.assertRaises(ValueError):cundall_damping(s,forces,torques)
        for current,policy in ((replace(s,radii=None,angular_velocities=None),CundallDamping()),(s,CundallDamping(particles=(99,))),(s,CundallDamping(max_atoms=3)),(s,CundallDamping(max_operations=23))):
            with self.assertRaises(ValueError):policy.apply(current,FORCES)
        seen=[]
        def rows():
            for i in range(100):seen.append(i);yield (0.,)*3
        with self.assertRaises(ValueError):cundall_damping(s,rows())
        self.assertEqual(len(seen),5)

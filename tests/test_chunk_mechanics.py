"""Chunk mechanical moments, finite spin conventions and partition bounds."""

from dataclasses import replace
from itertools import repeat
from math import cos,pi,sin,ulp
from unittest import TestCase

from matterweave import State,Cell,Evaluation,chunk_mechanics


def fixture():
    return State(range(4),(1.,)*4,((1.,0.,0.),(-1.,0.,0.),(0.,2.,0.),(0.,-2.,0.)),((0.,.3,0.),(0.,-.3,0.),(-.6,0.,0.),(.6,0.,0.)))


class ChunkMechanicalPhysics(TestCase):
    def test_closed_line_chunks_shape_inertia_rotation_and_couples(self):
        s=fixture();forces=((0.,0.,.1),(0.,0.,-.1),(0.,0.,.2),(0.,0.,-.2));r=chunk_mechanics(s,(1,1,2,2),forces);a,b=r.chunks;self.assertEqual(a.mass,2.);self.assertEqual(a.center,(0.,)*3);self.assertEqual(a.inertia,(0.,2.,2.,0.,0.,0.));self.assertEqual(b.inertia,(8.,0.,8.,0.,0.,0.));self.assertEqual(a.gyration.tensor,(1.,0.,0.,0.,0.,0.));self.assertEqual(b.gyration.radius,2.);self.assertEqual(a.angular_momentum,(0.,0.,.6));self.assertEqual(b.angular_momentum,(0.,0.,2.4));self.assertEqual(a.angular_velocity,(0.,0.,.3));self.assertEqual(a.torque,(0.,-.2,0.));self.assertEqual(b.torque,(.8,0.,0.));self.assertEqual(a.force,(0.,)*3)

    def test_intrinsic_inertia_spin_and_orbital_omega_defaults(self):
        s=State((0,),(2.,),((1.,2.,3.),),((0.,)*3,),radii=(.5,),angular_velocities=((.1,.2,.3),));r=chunk_mechanics(s,(1,)).chunks[0];self.assertEqual(r.inertia,(.2,.2,.2,0.,0.,0.));self.assertEqual(r.angular_momentum,(.2*.1,.2*.2,.2*.3));self.assertEqual(r.angular_velocity,(0.,)*3)
        intrinsic=chunk_mechanics(s,(1,),rotation_intrinsic=True).chunks[0]
        for a,b in zip(intrinsic.angular_velocity,s.angular_velocities[0]):self.assertAlmostEqual(a,b,delta=6e-17)
        self.assertEqual(chunk_mechanics(s,(1,),intrinsic=False).chunks[0].inertia,(0.,)*6)

    def test_oriented_body_and_mixed_point_selection(self):
        q=(cos(pi/4),0.,0.,sin(pi/4));s=State((17,41),(1.,1.),((0.,)*3,(1.,0.,0.)),((0.,)*3,)*2,semiaxes=((1.,2.,3.),(0.,)*3),quaternions=(q,(1.,0.,0.,0.)),angular_momenta=((.2,.3,.4),(0.,)*3));r=chunk_mechanics(s,(1,2),rotation_intrinsic=True);first,point=r.chunks
        for a,b in zip(first.inertia,(2.,2.6,1.,0.,0.,0.)):self.assertAlmostEqual(a,b,delta=2e-16)
        for a,b in zip(first.angular_velocity,(.2/2.,.3/2.6,.4)):self.assertAlmostEqual(a,b,delta=8e-17)
        self.assertEqual(point.inertia,(0.,)*6);self.assertEqual(point.rotation.rank,0);self.assertEqual(first.ids,(17,))

    def test_wrapped_centers_preserve_unwrapped_moment_origins(self):
        s=replace(fixture(),cell=Cell((8.,)*3,(1.,-.5,.25)),positions=tuple((x+9.,y,z) for x,y,z in fixture().positions));r=chunk_mechanics(s,(1,1,2,2),((.1,.2,.3),)*4,wrap_center=True)
        for record in r.chunks:self.assertEqual(record.center,(1.,0.,0.));self.assertEqual(record.gyration.center,(9.,0.,0.));self.assertEqual(record.force_moments.origin,(9.,0.,0.))
        self.assertEqual(r.chunks[0].inertia,chunk_mechanics(fixture(),(1,1,2,2)).chunks[0].inertia)

    def test_lab_force_power_and_intrinsic_torque_are_separate(self):
        s=replace(fixture(),radii=(.5,)*4,angular_velocities=((.1,.2,.3),)*4);force=((.1,.2,.3),)*4;torque=((.3,.2,.1),)*4;result=chunk_mechanics(s,(1,1,2,2),Evaluation(0.,force,torques=torque),torque_intrinsic=True);boost=(2.,3.,4.);boosted=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,boost)) for row in s.velocities));other=chunk_mechanics(boosted,(1,1,2,2),force,torques=torque,torque_intrinsic=True)
        for a,b in zip(result.chunks,other.chunks):
            self.assertEqual(a.torque,(.6,.4,.2));self.assertAlmostEqual(b.force_moments.power-a.force_moments.power,sum(v*f for v,f in zip(boost,a.force)),delta=9e-16)
            for x,y in zip(a.angular_velocity,b.angular_velocity):self.assertAlmostEqual(x,y,delta=2*ulp(max(abs(v) for row in boosted.velocities for v in row)))
        self.assertTrue(all(record.torque==(0.,)*3 for record in chunk_mechanics(s,(1,1,2,2),force,torques=torque).chunks))

    def test_empty_chunks_and_invalid_inputs(self):
        s=fixture();r=chunk_mechanics(s,(1,1,2,2),chunks=(1,2,3),ids=(0,));self.assertEqual(tuple(record.count for record in r.chunks),(1,0,0));self.assertEqual(r.chunks[2].gyration.radius,0.);self.assertIsNone(r.chunks[2].force);self.assertEqual(chunk_mechanics(s,(0,)*4).chunks,());empty=chunk_mechanics(s,(1,1,2,2),((0.,)*3,)*4,ids=());self.assertEqual(empty.chunks[0].torque,(0.,)*3)
        for options in (dict(torques=((0.,)*3,)*4),dict(intrinsic=1),dict(rotation_intrinsic=1),dict(eigen_tolerance=1.),dict(max_atoms=1),dict(chunks=repeat(1),max_chunks=2),dict(wrap_center=True)):
            with self.assertRaises(ValueError):chunk_mechanics(s,(1,1,2,2),**options)

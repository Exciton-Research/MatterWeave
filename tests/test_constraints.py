"""Geometric, dynamical, pressure and restart checks for native RATTLE."""

from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import Cell, NoseHoover, Rattle, State, kinetic_temperature, velocity_verlet

try:
    import numpy as np
except ImportError:
    np = None


class SerialConstraints(TestCase):
    def test_free_rotor_energy_and_degrees_of_freedom(self):
        state = State([7,9],[1.,1.],[[-.5,0.,0.],[.5,0.,0.]],[[0.,-.5,0.],[0.,.5,0.]],Cell([8.]*3))
        frames = list(velocity_verlet(state,[],.01,100,constraints=Rattle([(7,9,1.)]),virial=True))
        for frame,force in frames:
            self.assertAlmostEqual(sum(d*d for d in frame.displacement(0,1)),1.,delta=1e-12)
            self.assertAlmostEqual(frame.kinetic_energy,.25,delta=1e-12)
            self.assertAlmostEqual(kinetic_temperature(frame),.1,delta=1e-12)
            self.assertAlmostEqual(sum(force.virial[:3]),-.5,delta=1e-12)

    def test_invalid_or_dependent_constraints(self):
        for data in ([],[(0,0,1.)],[(0,1,0.)],[(0,1,1.),(1,0,1.)]):
            with self.assertRaises(ValueError):
                Rattle(data)
        state = State([0,1,2],[1.]*3,[[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]],[[0.,0.,0.]]*3)
        with self.assertRaisesRegex(ValueError,'dependent'):
            next(velocity_verlet(state,[],.01,1,constraints=Rattle([(0,1,1.),(1,2,1.),(0,2,2.)])))


@skipUnless(np is not None,'requires arrays extra')
class ArrayConstraints(TestCase):
    def triangle(self):
        x = np.array([[0.,0.,0.],[1.,0.,0.],[-.25,sqrt(1-.25**2),0.]])+2.
        mass = np.array([16.,1.,1.])
        center = (mass[:,None]*x).sum(axis=0)/mass.sum()
        v = np.cross(np.array([0.,0.,.2]),x-center)+np.array([.1,.2,0.])
        bonds = [(i,j,float(np.linalg.norm(x[i]-x[j]))) for i,j in ((0,1),(0,2),(1,2))]
        return x,v,mass,Rattle(bonds)

    def test_rigid_triangle_restart_and_reversal(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        x,v,mass,constraints = self.triangle()
        frames = list(periodic_md(x,v,(8.,)*3,masses=mass,constraints=constraints,dt=.002,steps=100,pressure=True))
        for frame in frames:
            for i,j,length in constraints.bonds:
                self.assertAlmostEqual(float(np.linalg.norm(frame.positions[i]-frame.positions[j])),length,delta=1e-11)
                self.assertAlmostEqual(float(np.dot(frame.positions[i]-frame.positions[j],frame.velocities[i]-frame.velocities[j])),0.,delta=1e-9)
            np.testing.assert_allclose((mass[:,None]*frame.velocities).sum(axis=0),(mass[:,None]*v).sum(axis=0),atol=1e-12)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'rigid.npz'
            save_checkpoint(path,frames[37])
            for actual,expected in zip(restart(path,steps=63,pressure=True),frames[37:]):
                np.testing.assert_array_equal(actual.positions,expected.positions)
                np.testing.assert_array_equal(actual.velocities,expected.velocities)
                np.testing.assert_array_equal(actual.constraint_forces,expected.constraint_forces)
                self.assertEqual(actual.pressure_tensor,expected.pressure_tensor)
        last = frames[-1]
        back = list(periodic_md(last.positions,-last.velocities,(8.,)*3,masses=mass,
                    constraints=constraints,dt=.002,steps=100))[-1]
        np.testing.assert_allclose(back.positions,x,atol=1e-9,rtol=0)
        np.testing.assert_allclose(back.velocities,-v,atol=1e-9,rtol=0)

    def test_nvt_uses_unconstrained_degrees_of_freedom(self):
        from matterweave.array_md import periodic_md
        x = [[-.5,0.,0.],[.5,0.,0.]]
        v = [[0.,-sqrt(2.5),0.],[0.,sqrt(2.5),0.]]
        frames = list(periodic_md(x,v,(8.,)*3,constraints=Rattle([(0,1,1.)]),
                      nvt=NoseHoover(1.,.2,tchain=1),steps=50))
        for frame in frames:
            self.assertAlmostEqual(kinetic_temperature(frame),1.,delta=1e-10)
            self.assertAlmostEqual(frame.extended_energy,2.5,delta=1e-10)

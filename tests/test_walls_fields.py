"""External fields, planar wall loads, rolling, history and restart."""

from dataclasses import replace
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,GranularContact,GranularPlane,State,UniformField,evaluate,velocity_verlet)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.runfile import _parse

try:
    import numpy as np
except ImportError:
    np = None


class ExternalFields(TestCase):
    def test_uniform_acceleration_and_force_are_exact(self):
        state = State([17,53],[1.,2.],[[1.,2.,3.],[2.,1.,4.]],[[.1,.2,.3],[-.1,0.,.2]])
        field = UniformField(acceleration=[.1,-.2,-1.],force=[.3,0.,-.2])
        result = evaluate(state,[field],virial=True)
        self.assertEqual(result.virial,(0.,)*6)
        self.assertEqual(result.forces,((.4,-.2,-1.2),(.5,-.4,-2.2)))
        last,_ = list(velocity_verlet(state,[field],.01,20))[-1]
        for i,(m,x,v,f) in enumerate(zip(state.masses,state.positions,state.velocities,result.forces)):
            for a in range(3):
                self.assertAlmostEqual(last.positions[i][a],x[a]+.2*v[a]+.5*.2**2*f[a]/m,places=13)
                self.assertAlmostEqual(last.velocities[i][a],v[a]+.2*f[a]/m,places=13)
        self.assertAlmostEqual(evaluate(last,[field]).energy+last.kinetic_energy,
                               result.energy+state.kinetic_energy,places=12)
        selected = replace(field,particles=[53],virial_mode='position')
        self.assertEqual(evaluate(state,[selected],virial=True).forces[0],(0.,0.,0.))
        self.assertNotEqual(evaluate(state,[selected],virial=True).virial,(0.,)*6)

    def test_field_validation_and_specification(self):
        for values in (dict(acceleration=[1,2]),dict(force=[True,0,0]),dict(virial_mode='bad'),dict(particles=[])):
            with self.assertRaises(ValueError):
                UniformField(**values)
        field = UniformField(acceleration=[0,0,-1.],particles=[17])
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(field)))),field)


def state():
    return State([17],[1.],[[2.,2.,.49]],[[.2,0.,0.]],Cell([8.]*3,periodic=[True,True,False]),radii=[.5])


class WallPhysics(TestCase):
    def test_hooke_hertz_and_upper_wall(self):
        sphere = state()
        for method in ('hooke','hertz'):
            wall = GranularPlane(normal_stiffness=100.,method=method)
            result = evaluate(sphere,[wall],virial=True)
            factor = sqrt(.01*.5) if method == 'hertz' else 1.
            self.assertAlmostEqual(result.forces[0][2],100*.01*factor,places=13)
            self.assertAlmostEqual(result.energy,100*.01**2*factor*(.4 if method == 'hertz' else .5),places=14)
            self.assertEqual(result.virial,(0.,)*6)
            energies = [evaluate(replace(sphere,positions=[[2.,2.,.49+s*1e-6]]),[wall]).energy for s in (-1,1)]
            self.assertAlmostEqual(result.forces[0][2],-(energies[1]-energies[0])/2e-6,delta=1e-9)
            top = replace(wall,side='upper',position=1.)
            reflected = replace(sphere,positions=[[2.,2.,.51]])
            self.assertAlmostEqual(evaluate(reflected,[top]).forces[0][2],-result.forces[0][2],places=13)

    def test_static_wall_and_gravity_balance(self):
        sphere = replace(state(),positions=[[2.,2.,.499]],velocities=[[0.,0.,0.]])
        terms = [GranularPlane(normal_stiffness=1000.,normal_damping=20.),UniformField(acceleration=[0.,0.,-1.])]
        for actual,_ in velocity_verlet(sphere,terms,.001,200):
            self.assertAlmostEqual(actual.positions[0][2],.499,places=14)
            self.assertAlmostEqual(actual.velocities[0][2],0.,places=14)

    def test_rolling_limit_and_wall_contact_history(self):
        sphere = replace(state(),positions=[[2.,2.,.499]])
        wall = GranularPlane(normal_stiffness=1000.,normal_damping=20.,tangential_damping=10.,
            tangential_stiffness=300.,friction=.4,history=True)
        field = UniformField(acceleration=[0.,0.,-1.])
        last,_ = list(velocity_verlet(sphere,[wall,field],.0002,5000))[-1]
        self.assertAlmostEqual(last.velocities[0][0],.2*5/7,delta=2e-6)
        self.assertAlmostEqual(last.angular_velocities[0][1],(.2*5/7)/.5,delta=4e-6)
        self.assertEqual(last.contact_history[0][:3],(0,17,17))
        reset = evaluate(replace(last,positions=[[2.,2.,2.]]),[wall,field])
        self.assertEqual(reset.contact_history,())

    def test_wall_shear_selection_and_invalid_periodicity(self):
        sphere = state()
        wall = GranularPlane(tangential_damping=2.,friction=1.,wall_velocity=[.5,0.,0.])
        self.assertGreater(evaluate(sphere,[wall]).forces[0][0],0.)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(wall)))),wall)
        with self.assertRaisesRegex(ValueError,'translations'):
            evaluate(replace(sphere,cell=Cell([8.]*3)),[wall])
        for params in (dict(axis='bad'),dict(side='both'),dict(wall_velocity=[0.,0.,1.])):
            with self.assertRaises(ValueError):
                replace(wall,**params)
        with self.assertRaisesRegex(ValueError,'unknown'):
            evaluate(sphere,[replace(wall,particles=[99])])


@skipUnless(np is not None,'requires arrays extra')
class Runs(TestCase):
    def test_loaded_wall_with_pair_contacts_and_exact_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        models = [GranularContact(normal_stiffness=1000.,history=True),
                  GranularPlane(normal_stiffness=1000.,history=True,normal_damping=20.,tangential_damping=10.,friction=.4),
                  UniformField(acceleration=[0.,0.,-1.])]
        run = _parse(json.loads(json.dumps(dict(version=1,positions=[[2.,2.,.499],[2.9,2.,.499]],
            velocities=[[.2,0.,0.],[-.1,0.,0.]],masses=[1.,1.],radii=[.5,.5],box=[8.]*3,
            periodic=[True,True,False],potentials=[potential_spec(p) for p in models]))))
        full = list(periodic_md(run.state.positions,run.state.velocities,run.state.cell,radii=run.state.radii,
            angular_velocities=run.state.angular_velocities,potentials=models,steps=20,dt=.0002,pressure=True))
        self.assertTrue(any(row[1] == row[2] for row in full[-1].contact_history))
        self.assertTrue(any(row[1] != row[2] for row in full[-1].contact_history))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'walls.npz'
            save_checkpoint(path,full[7])
            for a,b in zip(restart(path,steps=13,pressure=True),full[7:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.angular_velocities,b.angular_velocities)
                np.testing.assert_array_equal(a.torques,b.torques)
                self.assertEqual(a.contact_history,b.contact_history)

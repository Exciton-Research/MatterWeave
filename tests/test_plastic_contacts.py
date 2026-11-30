"""Plastic loading memory, recoverable work and exact continued contact state."""

from dataclasses import replace
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,State,evaluate,velocity_verlet,LinearPlasticContact,LinearPlasticPlane,
    NonlinearPlasticContact,NonlinearPlasticPlane,GranularSDS,GranularContact)
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np=None


def spheres(overlap):
    return State((7,19),(1.,2.),((2.,2.,2.),(3.-overlap,2.,2.)),((0.,)*3,)*2,radii=(.4,.6))


class PlasticContacts(TestCase):
    def test_linear_loading_unloading_adhesion_and_memory_reset(self):
        p=LinearPlasticContact(normal_stiffness=100.,unloading_stiffness=200.,plastic_range=0.,
            adhesive_stiffness=20.,cohesion_force=.3,tangential_stiffness=0.)
        history=()
        for delta,force in ((.02,1.7),(.1,9.7),(.08,5.7),(.04,-1.1),(.08,5.7),(.12,11.7)):
            state=replace(spheres(delta),contact_history=history)
            result=evaluate(state,[p],contact_dt=.001)
            self.assertAlmostEqual(result.forces[1][0],force,delta=2e-13)
            history=result.contact_history
            self.assertGreaterEqual(history[0][-1],delta-1e-15)
        separated=evaluate(replace(spheres(-.001),contact_history=history),[p])
        self.assertEqual(separated.contact_history,())
        recontact=evaluate(replace(spheres(.01),contact_history=separated.contact_history),[p],contact_dt=.001)
        self.assertAlmostEqual(recontact.forces[1][0],.7,delta=1e-13)
        self.assertAlmostEqual(recontact.contact_history[0][-1],.01,delta=1e-15)
        # Merely measuring a new contact does not advance maximum overlap.
        self.assertEqual(evaluate(spheres(.1),[p]).contact_history[0][-1],0.)

    def test_nonlinear_force_and_frozen_memory_work_derivatives(self):
        for p in (LinearPlasticContact(normal_stiffness=100.,unloading_stiffness=300.,plastic_range=.1,
                adhesive_stiffness=20.,cohesion_force=.3,tangential_stiffness=0.),
                NonlinearPlasticContact(young_modulus=1000.,plastic_fraction=.4,adhesive_stiffness=20.,
                cohesion_force=.3,tangential_stiffness=0.,loading_exponent=1.7,adhesive_exponent=1.2)):
            loaded=evaluate(spheres(.12),[p],contact_dt=.001)
            for delta in (.005,.03,.1):
                s=replace(spheres(delta),contact_history=loaded.contact_history)
                result=evaluate(s,[p],virial=True);h=1e-6
                ep=evaluate(replace(s,positions=(s.positions[0],(s.positions[1][0]+h,2.,2.))),[p]).energy
                em=evaluate(replace(s,positions=(s.positions[0],(s.positions[1][0]-h,2.,2.))),[p]).energy
                self.assertAlmostEqual(result.forces[1][0],-(ep-em)/(2*h),delta=5e-8)
                self.assertAlmostEqual(result.virial[0],(1-delta)*result.forces[1][0],delta=2e-13)
                self.assertEqual(result.contact_history,loaded.contact_history)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        p=NonlinearPlasticContact(young_modulus=1000.,plastic_fraction=.4)
        a,k1,k2,reference,kc,m,n=p._plastic_parameters(.08,.12,.24)
        self.assertAlmostEqual(a,sqrt(2*.4**(1/1.5)*.12*.24))
        self.assertAlmostEqual(k1,(4/3)*(1000/(2*(1-.3**2)))*sqrt(.24))
        self.assertAlmostEqual(reference,.4*.12**1.5)

    def test_independent_plastic_impact_restitution(self):
        state=replace(spheres(0.),velocities=((.4,0.,0.),(-.2,0.,0.)))
        p=LinearPlasticContact(normal_stiffness=100.,unloading_stiffness=200.,plastic_range=0.,
            adhesive_stiffness=0.,tangential_stiffness=0.)
        errors=[]
        for dt in (.0004,.0001):
            end=list(velocity_verlet(state,[p],dt,round(.7/dt)))[-1][0]
            actual=(end.velocities[1][0]-end.velocities[0][0])/.6
            errors.append(abs(actual-sqrt(.5)))
            self.assertFalse(end.contact_history)
        self.assertLess(errors[1],3e-4)
        self.assertLess(errors[1],errors[0]/2)

    def test_friction_direction_and_pair_order(self):
        p=LinearPlasticContact(normal_stiffness=100.,unloading_stiffness=200.,plastic_range=0.,
            adhesive_stiffness=20.,tangential_stiffness=50.,friction=.4,rolling=(10.,.1,.2),twisting='marshall')
        loaded=evaluate(spheres(.1),[p],contact_dt=.001)
        s=replace(spheres(.048),contact_history=loaded.contact_history,
            velocities=((0.,1.,0.),(0.,0.,0.)),angular_velocities=((.2,.3,.4),(-.1,.2,-.3)))
        result=evaluate(s,[p],virial=True,contact_dt=.001)
        self.assertLess(result.forces[0][1],0.)
        reorder=lambda x:tuple(reversed(x))
        flipped=replace(s,ids=reorder(s.ids),masses=reorder(s.masses),positions=reorder(s.positions),
            velocities=reorder(s.velocities),radii=reorder(s.radii),angular_velocities=reorder(s.angular_velocities))
        other=evaluate(flipped,[p],virial=True,contact_dt=.001)
        self.assertEqual(result.forces,reorder(other.forces))
        self.assertEqual(result.torques,reorder(other.torques))
        self.assertEqual(result.contact_history,other.contact_history)
        self.assertEqual(result.virial,other.virial)
        self.assertEqual(result.virial_lower,other.virial_lower)

    def test_plane_geometry_elastic_limits_and_validation(self):
        for p in (LinearPlasticPlane(normal_stiffness=100.,unloading_stiffness=200.,plastic_range=0.,particles=(19,)),
                NonlinearPlasticPlane(young_modulus=1000.,particles=(19,))):
            s=State((7,19),(1.,2.),((2.,2.,.3),(3.,2.,.5)),((0.,)*3,)*2,
                Cell((8.,)*3,periodic=(True,True,False)),radii=(.4,.6))
            result=evaluate(s,[p],virial=True,contact_dt=.001)
            self.assertEqual(result.forces[0],(0.,)*3)
            self.assertGreater(result.forces[1][2],0.)
            self.assertEqual(result.virial,(0.,)*6)
            self.assertEqual(result.contact_history[0][:3],(0,19,19))
            self.assertAlmostEqual(result.contact_history[0][-1],.1)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        linear=LinearPlasticContact(normal_stiffness=100.,unloading_stiffness=100.,adhesive_stiffness=0.,tangential_stiffness=0.)
        base=GranularSDS(normal_stiffness=100.,tangential_stiffness=0.)
        for delta in (.01,.1):
            self.assertEqual(evaluate(spheres(delta),[linear]).forces,evaluate(spheres(delta),[base]).forces)
            self.assertAlmostEqual(evaluate(spheres(delta),[linear]).energy,evaluate(spheres(delta),[base]).energy)
        models=[GranularContact(history=True),GranularSDS(),linear]
        mixed=evaluate(spheres(.01),models,contact_dt=.001)
        self.assertEqual({len(row) for row in mixed.contact_history},{6,10,11})
        remembered=replace(spheres(.01),contact_history=mixed.contact_history)
        self.assertEqual(evaluate(remembered,models).contact_history,mixed.contact_history)
        with self.assertRaisesRegex(ValueError,'original contact model'):
            evaluate(remembered,list(reversed(models)))
        for cls,opts in ((LinearPlasticContact,dict(unloading_stiffness=1.)),(LinearPlasticContact,dict(plastic_range=-1.)),
                (NonlinearPlasticContact,dict(plastic_fraction=1.)),(NonlinearPlasticContact,dict(loading_exponent=.5)),
                (NonlinearPlasticContact,dict(poisson_ratio=.5))):
            with self.assertRaises(ValueError):cls(**opts)
        for cls in (LinearPlasticContact,NonlinearPlasticContact):
            for opts in (dict(cohesion_force=-1.),dict(adhesive_stiffness=-1.),dict(limit_damping=True),dict(damping='tsuji')):
                with self.assertRaises(ValueError):cls(**opts)
            with self.assertRaisesRegex(ValueError,'nonnegative'):
                evaluate(replace(spheres(.1),contact_history=((0,7,19)+(0.,)*7+(-.1,),)),[cls()])

    @skipUnless(np is not None,'requires arrays extra')
    def test_embedded_protocol_continues_plastic_history(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for style in ('linear_plastic','nonlinear_plastic'):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);source=root/'run.json';checkpoint=root/'continued.npz'
                source.write_text(json.dumps(dict(version=1,positions=[[2,2,2],[2.999,2,2]],
                    velocities=[[.2,.1,0],[-.1,-.1,0]],radii=[.4,.6],masses=[1,2],box=[8,8,8],
                    potentials=[dict(style=style,friction=.3,rolling=[10,.1,.2],twisting='marshall')],
                    dt=.0001,stages=[dict(name='impact',steps=4),dict(name='bath',steps=6,
                        npt=dict(temperature=.1,pressure=.001,tdamp=.3,pdamp=1.))])))
                frames=list(run_protocol(read_run(source),pressure=True))
                self.assertTrue(frames[3].contact_history)
                self.assertGreater(frames[3].contact_history[0][-1],0.)
                save_checkpoint(checkpoint,frames[3]);source.unlink()
                actual=list(restart(checkpoint,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames)-3)
                for a,b in zip(actual,frames[3:]):
                    for name in ('positions','velocities','forces','angular_velocities','torques'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.contact_history,b.contact_history)
                    self.assertEqual(a.extended_energy,b.extended_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__=='__main__':
    import unittest
    unittest.main()

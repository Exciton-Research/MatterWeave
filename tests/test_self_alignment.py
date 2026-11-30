#!/usr/bin/env python3
"""Intrinsic active alignment: cross products, work, finite shapes and restart."""

from dataclasses import replace
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,SelfAlignment,SelfPropulsion,evaluate,velocity_verlet,MinimizationSettings,minimize

try:
    import numpy as np
except ImportError:
    np=None


def sphere():return State((0,1),(1.,2.),((1.,2.,3.),(3.,4.,5.)),((0.,2.,0.),(1.,0.,0.)),Cell((8.,)*3),types=(1,2),radii=(.5,.4),angular_velocities=((0.,0.,.3),(.2,.1,.3)))


def body():return State((0,1),(1.,2.),((1.,2.,3.),(3.,4.,5.)),((0.,2.,0.),(1.,0.,0.)),Cell((8.,)*3),types=(1,2),semiaxes=((.5,.5,.5),(.4,.5,.6)),angular_momenta=((0.,0.,.03),(.02,.01,.03)))


class ActiveAlignment(TestCase):
    def test_fixed_dipole_cross_product_force_virial_and_power(self):
        s=sphere();model=SelfAlignment(.5,mode='dipole',dipoles=((1,2.,0.,0.),(2,0.,3.,0.)));result=evaluate(s,[model],virial=True);self.assertEqual(result.forces,((0.,)*3,)*2);self.assertEqual(result.torques,((0.,0.,2.),(0.,0.,-1.5)));self.assertEqual(result.energy,0.);self.assertEqual(result.virial,(0.,)*6);self.assertEqual(model.total_torque(s),(0.,0.,.5));self.assertAlmostEqual(model.mechanical_power(s),.15)
        self.assertEqual(evaluate(s,[replace(model,magnitude=-.5)]).torques,((0.,0.,-2.),(0.,0.,1.5)))

    def test_quaternion_axis_normalization_and_body_dipoles(self):
        s=body();model=SelfAlignment(.5,direction=(2.,0.,0.));self.assertEqual(evaluate(s,[model]).torques,((0.,0.,1.),(0.,)*3));q=(sqrt(.5),0.,0.,sqrt(.5));current=replace(s,quaternions=(q,(1.,0.,0.,0.)));torque=evaluate(current,[model]).torques[0];self.assertLess(abs(torque[2]),1e-15)
        dipole=SelfAlignment(.5,mode='dipole',dipoles=((1,2.,0.,0.),(2,0.,3.,0.)),dipole_frame='body');self.assertAlmostEqual(evaluate(current,[dipole]).torques[0][2],0.,places=14)
        self.assertAlmostEqual(model.mechanical_power(s),.3)

    def test_large_products_and_exact_parallel_cancellation(self):
        s=replace(sphere(),velocities=((0.,1e308,0.),(1e308,1e308,0.)));model=SelfAlignment(1e-308,mode='dipole',dipoles=((1,1e308,0.,0.),(2,1e308,1e308,0.)));torques=evaluate(s,[model]).torques;self.assertGreater(torques[0][2],9e307);self.assertEqual(torques[1],(0.,)*3)
        s=replace(body(),velocities=((0.,1.,0.),(0.,)*3));torques=evaluate(s,[SelfAlignment(1.,direction=(1e308,1e308,0.))]).torques;self.assertAlmostEqual(torques[0][2],1/sqrt(2.));self.assertEqual(torques[1],(0.,)*3)

    def test_zero_velocity_parallel_orientation_and_selected_spin(self):
        s=replace(sphere(),velocities=((0.,)*3,(1.,0.,0.)));model=SelfAlignment(.5,mode='dipole',dipoles=((1,2.,0.,0.),),particles=(0,));self.assertEqual(evaluate(s,[model]).torques,((0.,)*3,)*2);self.assertEqual(model.mechanical_power(s),0.)
        model=SelfAlignment(.5,mode='dipole',dipoles=((1,2.,0.,0.),(2,3.,0.,0.)));self.assertEqual(evaluate(s,[model]).torques,((0.,)*3,)*2)

    def test_mixed_geometry_and_ordered_torque_composition(self):
        from matterweave import TorqueOverride,IntrinsicTorque
        s=replace(body(),semiaxes=((0.,)*3,(.4,.5,.6)),angular_momenta=((0.,)*3,(.02,.01,.03)));model=SelfAlignment(.5,particles=(1,),direction=(0.,1.,0.));result=evaluate(s,[IntrinsicTorque((.1,.2,.3),particles=(1,)),model]);self.assertEqual(result.torques,((0.,)*3,(.1,.2,-.2)))
        result=evaluate(s,[model,TorqueOverride((0.,None,None),particles=(1,))]);self.assertEqual(result.torques,((0.,)*3,(0.,0.,-.5)))
        with self.assertRaises(ValueError):evaluate(s,[replace(model,particles=None)])

    def test_validation_json_regions_and_minimization_rejection(self):
        import json
        from matterweave import BlockRegion,MovingRegion
        from matterweave.native import potential_spec,potential_from_spec
        from matterweave.runfile import read_run
        for options in (dict(magnitude=True),dict(magnitude=1.,mode='velocity'),dict(magnitude=1.,direction=(0.,)*3),dict(magnitude=1.,mode='dipole'),dict(magnitude=1.,particles=(0,0)),dict(magnitude=1.,step_offset=-1)):
            with self.assertRaises(ValueError):SelfAlignment(**options)
        s=body();region=MovingRegion(BlockRegion((0.,2.,0.,8.,0.,8.)),displacement=('.2*s',0.,0.));model=SelfAlignment(.5,region=region);self.assertEqual(potential_from_spec(potential_spec(model)),model);self.assertEqual(evaluate(replace(s,step=20),[model]).torques,((0.,)*3,)*2)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,semiaxes=s.semiaxes,potentials=[potential_spec(model)])));self.assertEqual(read_run(path).potentials[0],model)
        with self.assertRaises(ValueError):minimize(s,[model],MinimizationSettings())
        with self.assertRaises(ValueError):evaluate(replace(s,radii=None,semiaxes=None,quaternions=None,angular_momenta=None),[SelfAlignment(1.,mode='dipole',dipoles=((1,1.,0.,0.),(2,1.,0.,0.)))])

    def test_closed_constant_world_torque_sphere_motion(self):
        s=sphere();model=SelfAlignment(.5,mode='dipole',dipoles=((1,2.,0.,0.),(2,0.,3.,0.)));dt=.001;n=12;current=list(velocity_verlet(s,[model],dt,n))[-1][0];torques=evaluate(s,[model]).torques
        self.assertEqual(current.velocities,s.velocities)
        for i in range(2):
            for actual,old,torque in zip(current.angular_velocities[i],s.angular_velocities[i],torques[i]):self.assertAlmostEqual(actual,old+dt*n*torque/s.moments_of_inertia[i],places=13)
        self.assertEqual(s.positions,((1.,2.,3.),(3.,4.,5.)))


@skipUnless(np is not None,'requires arrays extra')
class ActiveAlignmentArrays(TestCase):
    def test_sphere_body_mixed_scalar_array_and_checkpoint(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_projected_minimization import system
        for shape in ('sphere','body','mixed'):
            reference,s,spring=system(shape);ids=s.ids if shape=='sphere' else tuple(pid for pid,axes in zip(s.ids,s.semiaxes) if any(axes));model=SelfAlignment(.01,mode='dipole' if shape=='sphere' else 'quat',particles=ids,**(dict(dipoles=((1,1.,.2,.3),(2,.1,1.,-.2))) if shape=='sphere' else {}));models=[spring,model,SelfPropulsion(.01)];scalar=list(velocity_verlet(s,models,.0001,6,virial=True));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=models,dt=.0001,steps=6,pressure=True))
            for (state,result),frame in zip(scalar,frames):np.testing.assert_allclose(state.positions,frame.positions,rtol=0,atol=2e-14);np.testing.assert_allclose(result.torques,frame.torques,rtol=0,atol=2e-14)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=3,pressure=True))
                for a,b in zip(tail,frames[3:]):
                    for key in ('positions','velocities','forces','torques','angular_velocities','quaternions','angular_momenta'):
                        if getattr(a,key) is not None:np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)

    def test_finite_body_distance_constraint_baths(self):
        from matterweave import Rattle,NoseHoover,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        constraint=Rattle(((0,1,1.),));model=SelfAlignment(.01)
        for options in ({},dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,31))):
            frames=list(periodic_md(((2.,2.,2.),(3.,2.,2.)),((.01,.02,.03),)*2,Cell((8.,)*3),masses=(1.,2.),semiaxes=((.4,.5,.6),)*2,angular_momenta=((0.,0.,.01),)*2,potentials=[model],constraints=constraint,dt=.0005,steps=6,pressure=True,**options))
            for frame in frames:self.assertAlmostEqual(float(np.linalg.norm(frame.positions[1]-frame.positions[0])),1.,places=11)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=3,pressure=True))
                for a,b in zip(tail,frames[3:]):
                    for key in ('positions','velocities','torques','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_input_absolute_region_body_protocol(self):
        import json
        from matterweave import MovingRegion,BlockRegion
        from matterweave.native import potential_spec
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=body();region=MovingRegion(BlockRegion((0.,2.5,0.,8.,0.,8.)),displacement=('.2*s',0.,0.));model=SelfAlignment(.1,region=region)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,semiaxes=s.semiaxes,angular_momenta=s.angular_momenta,potentials=[potential_spec(model)],dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True))
            for frame in frames:np.testing.assert_allclose(evaluate(State(s.ids,s.masses,frame.positions,frame.velocities,s.cell,step=frame.step,types=s.types,semiaxes=s.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta),[model]).torques,frame.torques,rtol=0,atol=2e-15)
            checkpoint=Path(tmp)/'phase.npz';save_checkpoint(checkpoint,frames[7]);tail=list(restart(checkpoint,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[7:]))
            for a,b in zip(tail,frames[7:]):
                for key in ('positions','velocities','forces','torques','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

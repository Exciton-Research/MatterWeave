#!/usr/bin/env python3
"""Body-frame mobility, quaternion Euler motion, random phase and restart."""

from dataclasses import FrozenInstanceError,replace
import json
from math import atan,cos,hypot,sin,sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import BrownianBodyIntegrator,BrownianIntegrator,Cell,State,UniformField,IntrinsicTorque,evaluate
from matterweave.brownian import brownian_from_spec,brownian_from_phase

try:
    import numpy as np
except ImportError:
    np=None


def system(mixed=False):
    return State((0,1),(1.,2.),((1.,2.,3.),(3.,2.,3.)),((.1,.2,.3),)*2,Cell((8.,)*3),types=(1,2),semiaxes=((.4,.5,.6),(0.,0.,0.) if mixed else (.3,.3,.3)),angular_momenta=((.01,.02,.03),(0.,)*3 if mixed else (.02,.01,.03)))


class BrownianBodySettings(TestCase):
    def test_settings_round_trip_scalar_friction_and_frozen_inputs(self):
        model=BrownianBodyIntegrator(.1,.7,(.3,.5,.7),71);self.assertEqual(model.friction,(.7,)*3);self.assertEqual(model.rotational_temperature,.1);self.assertEqual(brownian_from_spec(model.to_dict()),model);self.assertEqual(brownian_from_phase(model.name,json.loads(model._initial_json)),model)
        with self.assertRaises(FrozenInstanceError):model.rotational_temperature=.2
        phase=json.loads(model._initial_json);phase['algorithm']='matterweave.brownian-v1'
        with self.assertRaises(ValueError):brownian_from_phase('matterweave.brownian-v1',phase)

    def test_invalid_parameters_and_body_state(self):
        for options in (dict(friction=0.),dict(rotational_friction=(1.,0.,1.)),dict(rotational_temperature=-1.),dict(rotation_axes=(1,True,True)),dict(distribution='bad'),dict(particles=(0,0)),dict(seed=True)):
            parameters=dict(temperature=.1,friction=.7,rotational_friction=1.,seed=71);parameters.update(options)
            with self.assertRaises(ValueError):BrownianBodyIntegrator(**parameters)
        model=BrownianBodyIntegrator(.1,.7,1.,71)
        with self.assertRaises(ValueError):model.validate_state(State((0,),(1.,),((1.,2.,3.),),((0.,)*3,)))
        self.assertEqual(replace(model,seed=72).seed,72)

    def test_standalone_body_step_and_seed_rebinding(self):
        state=system();model=BrownianBodyIntegrator(.1,.7,1.,71);current,phase=model.advance(state,evaluate(state,[UniformField(force=(.01,.02,.03))]),.001,model._initial_json);self.assertEqual(current.angular_momenta,state.angular_momenta);self.assertEqual(current.step,1)
        later=BrownianBodyIntegrator(.2,.3,.4,71,distribution='gaussian');continued=json.loads(later.continue_state(phase));self.assertEqual(continued['rng'],json.loads(phase)['rng']);self.assertEqual(continued['parameters'],later.to_dict());other=BrownianBodyIntegrator(.2,.3,.4,72);self.assertEqual(other.continue_state(phase),other._initial_json)


@skipUnless(np is not None,'requires arrays extra')
class BrownianBodies(TestCase):
    def frames(self,control,state=None,**options):
        from matterweave.array_md import periodic_md
        state=system() if state is None else state;parameters=dict(masses=state.masses,types=state.types,charges=state.charges,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=[UniformField(force=(.03,.02,.01)),IntrinsicTorque((0.,0.,.02))],integrator=control,dt=.001,steps=7,pressure=True);parameters.update(options);return list(periodic_md(state.positions,state.velocities,state.cell,**parameters))

    def test_rotated_tensor_mobility_ignores_mass_and_auxiliary_momentum(self):
        q=(sqrt(.5),0.,0.,sqrt(.5));state=replace(system(),quaternions=(q,q));control=BrownianBodyIntegrator(1.,(2.,4.,6.),1.,71,distribution='none');frames=self.frames(control,state,potentials=[UniformField(force=(2.,0.,0.))]);final=frames[-1]
        for velocity in final.velocities:self.assertAlmostEqual(velocity[0],.5,places=14);self.assertAlmostEqual(velocity[1],0.,places=14);self.assertEqual(velocity[2],0.)
        np.testing.assert_array_equal(final.quaternions,state.quaternions);np.testing.assert_array_equal(final.angular_momenta,state.angular_momenta);self.assertIsNone(final.extended_energy)

    def test_closed_normalized_euler_constant_axis_rotation(self):
        state=replace(system(),angular_momenta=((0.,)*3,)*2);dt=.01;steps=7;control=BrownianBodyIntegrator(1.,1.,.8,71,distribution='none');final=self.frames(control,state,potentials=[IntrinsicTorque((0.,0.,.2))],dt=dt,steps=steps)[-1];angle=steps*2*atan(dt*.2/(2*.8));wanted=(cos(angle/2),0.,0.,sin(angle/2))
        for q in final.quaternions:np.testing.assert_allclose(q,wanted,rtol=0,atol=2e-15)
        np.testing.assert_array_equal(final.velocities,((0.,)*3,)*2);np.testing.assert_array_equal(final.angular_momenta,state.angular_momenta)

    def test_independent_first_noise_step_rotation_precedes_translation(self):
        state=State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((8.,)*3),semiaxes=((.5,)*3,));dt=.001
        for distribution in ('uniform','gaussian'):
            control=BrownianBodyIntegrator(.1,(.3,.5,.7),(.4,.6,.8),71,distribution=distribution);frame=self.frames(control,state,potentials=[],steps=1,dt=dt)[-1];rng=Random(71);draw=lambda:rng.random()-.5 if distribution=='uniform' else rng.gauss(0.,1.);factor=24 if distribution=='uniform' else 2;angles=[sqrt(factor*.1*dt/gamma)*draw() for gamma in (.4,.6,.8)];velocity=[sqrt(factor*.1/(dt*gamma))*draw() for gamma in (.3,.5,.7)];raw=(1.,*(.5*x for x in angles));norm=hypot(*raw);q=tuple(x/norm for x in raw);np.testing.assert_allclose(frame.quaternions[0],q,rtol=0,atol=3e-16);np.testing.assert_allclose(frame.velocities[0],velocity,rtol=3e-15,atol=0);np.testing.assert_allclose(frame.positions[0],np.asarray(velocity)*dt,rtol=3e-15,atol=0)

    def test_automatic_full_body_random_continuation_every_distribution(self):
        from matterweave.checkpoint import save_checkpoint,restart
        for distribution in ('none','uniform','gaussian'):
            control=BrownianBodyIntegrator(.1,(.3,.5,.7),(.4,.6,.8),71,distribution=distribution);frames=self.frames(control)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=True))
                for a,b in zip(tail,frames[3:]):
                    for field in ('positions','velocities','forces','torques','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                with self.assertRaises(ValueError):list(restart(path,steps=1,integrator=BrownianIntegrator(.1,.7,71)))

    def test_partial_group_auxiliary_energy_restart_keeps_scalar_arithmetic(self):
        from tests.test_heat_exchange import fixture
        from matterweave import SelfPropulsion,SelfAlignment
        from matterweave.checkpoint import save_checkpoint,restart
        state=fixture();axes=((.2,.3,.4),(.3,.4,.2),(.4,.2,.3),(.3,.3,.3));state=replace(state,types=(1,2,3,4),semiaxes=axes,quaternions=tuple((cos(.1*(i+1)),0.,0.,sin(.1*(i+1))) for i in range(4)),angular_momenta=((.01,.02,.03),)*4);control=BrownianBodyIntegrator(1.,(.3,.5,.7),(.4,.6,.8),271828,distribution='none',particles=(0,2));models=[UniformField(force=(.03,-.02,.01)),SelfPropulsion(.01,mode='quat',particles=(0,1,2,3),direction=(1.,2.,-3.),virial_mode='none'),SelfAlignment(.02,particles=(0,1,2,3),direction=(1.,2.,-3.))];frames=self.frames(control,state,potentials=models,steps=8)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[4]);tail=list(restart(path,steps=4,pressure=True))
            for a,b in zip(tail,frames[4:]):self.assertEqual(a.kinetic_energy,b.kinetic_energy);self.assertEqual(a.rotational_kinetic_energy,b.rotational_kinetic_energy);self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.integrator_state,b.integrator_state)

    def test_mixed_point_world_mobility_and_frozen_components(self):
        state=system(True);control=BrownianBodyIntegrator(.1,(2.,4.,6.),1.,71,distribution='none',axes=(True,False,True),rotation_axes=(False,False,False));frames=self.frames(control,state,potentials=[UniformField(force=(2.,4.,6.))]);final=frames[-1];np.testing.assert_array_equal(final.quaternions,state.quaternions);np.testing.assert_allclose(final.velocities,((1.,0.,1.),)*2,rtol=0,atol=0);self.assertTrue(np.all(final.positions[:,1]==frames[0].positions[:,1]));self.assertEqual(json.loads(final.integrator_state)['rng'],json.loads(frames[0].integrator_state)['rng'])

    def test_quaternion_range_and_inactive_noise(self):
        state=replace(system(),angular_momenta=((0.,)*3,)*2);control=BrownianBodyIntegrator(1.,1.,1.,71,distribution='none');frame=self.frames(control,state,potentials=[IntrinsicTorque((0.,0.,1e200))],dt=1.,steps=1)[-1]
        for q in frame.quaternions:self.assertAlmostEqual(hypot(*q),1.);self.assertEqual(q[0],2e-200);self.assertEqual(q[3],1.)
        tiny=float.fromhex('0x0.0000000000001p-1022');control=BrownianBodyIntegrator(1e308,tiny,tiny,71,axes=(False,)*3,rotation_axes=(False,)*3);frames=self.frames(control,state,potentials=[],dt=tiny,steps=1);np.testing.assert_array_equal(frames[0].positions,frames[1].positions);np.testing.assert_array_equal(frames[0].quaternions,frames[1].quaternions);self.assertEqual(json.loads(frames[0].integrator_state)['rng'],json.loads(frames[1].integrator_state)['rng'])

    def test_charge_phase_and_coordinate_control_continue_exactly(self):
        from matterweave import ChargeDynamics,ChargeEquilibration,Recenter
        from matterweave.checkpoint import save_checkpoint,restart
        state=replace(system(),charges=(.2,-.2),charge_velocities=(.1,-.1));charge=ChargeDynamics(ChargeEquilibration(((1,0.,3.),(2,0.,3.)),cutoff=3.),mass=.3);control=BrownianBodyIntegrator(.01,.7,1.,71,distribution='gaussian');frames=self.frames(control,state,potentials=[charge,Recenter((2.,None,None))],charge_velocities=state.charge_velocities)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=True))
            for a,b in zip(tail,frames[3:]):
                for field in ('positions','velocities','forces','torques','quaternions','angular_momenta','charges','charge_velocities'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)

    def test_deleted_input_protocol_keeps_anisotropic_random_phase(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        state=system(True);first=BrownianBodyIntegrator(.05,(.3,.5,.7),(.4,.6,.8),71);second=BrownianBodyIntegrator(.1,(.5,.7,1.),(.3,.4,.5),71,distribution='gaussian')
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,box=state.cell.lengths,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'phase.npz';save_checkpoint(saved,frames[7]);tail=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[7:]));a=self.frames(first,state,potentials=[],steps=5);continuing=replace(state,positions=a[-1].positions,velocities=a[-1].velocities,quaternions=a[-1].quaternions);b=self.frames(second,continuing,potentials=[],dt=.002,steps=7,_integrator_state=second.continue_state(a[-1].integrator_state));self.assertEqual(len(a+b),len(frames))
            for expected,actual in zip(a+b,frames):np.testing.assert_array_equal(expected.positions,actual.positions);np.testing.assert_array_equal(expected.quaternions,actual.quaternions);self.assertEqual(expected.integrator_state,actual.integrator_state)
            for expected,actual in zip(frames[7:],tail):np.testing.assert_array_equal(expected.positions,actual.positions);np.testing.assert_array_equal(expected.quaternions,actual.quaternions);self.assertEqual(expected.integrator_state,actual.integrator_state)

    def test_exclusive_controls_invalid_geometry_and_zero_step_owners(self):
        from matterweave import NoseHoover,Langevin,Rattle
        control=BrownianBodyIntegrator(.1,.7,1.,71)
        for options in (dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,31)),dict(constraints=Rattle([(0,1,2.)])),dict(radii=(.4,.5)),dict(_chain_state='{}')):
            with self.assertRaises(ValueError):self.frames(control,**options)
        with self.assertRaises(ValueError):self.frames(BrownianBodyIntegrator(.1,.7,1.,71,particles=(2,)),steps=0)

    def test_cli_body_integrator_selects_numpy_and_resumes_without_callbacks(self):
        import contextlib,io,sys
        from unittest.mock import patch
        from matterweave.__main__ import main
        from matterweave.checkpoint import restart
        state=system(True);control=BrownianBodyIntegrator(.01,.7,1.,71)
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/'input.json';saved=Path(tmp)/'phase.npz';source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,box=state.cell.lengths,potentials=[],integrator=control.to_dict(),dt=.001,steps=3)))
            with patch.object(sys,'argv',['matterweave','--input',str(source),'--checkpoint',str(saved)]),contextlib.redirect_stdout(io.StringIO()):main()
            self.assertEqual(list(restart(saved,steps=2))[-1].step,5)

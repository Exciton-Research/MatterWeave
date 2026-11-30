#!/usr/bin/env python3
"""FFL half-step laws, flip invariants, heat and complete random restart."""

from dataclasses import FrozenInstanceError,replace
from fractions import Fraction
import json
from math import exp,fsum,hypot,sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import FastForwardLangevinIntegrator,BrownianIntegrator,fast_forward_heat,Cell,UniformField
from matterweave.registered_integrators import builtin_from_spec,builtin_from_phase,RegisteredIntegrator

try:
    import numpy as np
except ImportError:
    np=None


class FastForwardSettings(TestCase):
    def test_parameters_factories_frozen_inputs_and_replacement(self):
        model=FastForwardLangevinIntegrator(.1,.03,71);self.assertIsInstance(model,RegisteredIntegrator);self.assertEqual(builtin_from_spec(model.to_dict()),model);self.assertEqual(builtin_from_phase(model.name,json.loads(model._initial_json)),model);self.assertEqual(replace(model,flip='soft').flip,'soft');self.assertIsInstance(BrownianIntegrator(.1,.7,71),RegisteredIntegrator)
        with self.assertRaises(FrozenInstanceError):model.seed=72
        for options in (dict(temperature=-1.),dict(damping_time=0.),dict(seed=True),dict(flip='bad'),dict(particles=(0,0)),dict(step_offset=-1),dict(final_temperature=.2)):
            args=dict(temperature=.1,damping_time=.03,seed=71);args.update(options)
            with self.assertRaises(ValueError):FastForwardLangevinIntegrator(**args)

    def test_phase_rejects_midpoint_heat_and_configuration_corruption(self):
        model=FastForwardLangevinIntegrator(.1,.03,71)
        for key,value in (('half',1),('half',True),('heat',float('inf')),('algorithm','matterweave.brownian-v1'),('steps',-1)):
            state=json.loads(model._initial_json);state[key]=value
            with self.assertRaises(ValueError):builtin_from_phase(model.name,state)
        with self.assertRaises(ValueError):fast_forward_heat(object())

    def test_phase_seed_carry_and_reset(self):
        first=FastForwardLangevinIntegrator(.1,.03,71);other=FastForwardLangevinIntegrator(.2,.04,71,flip='hard',step_offset=8);state=json.loads(first._initial_json);state['heat']=.25;state['steps']=3;encoded=json.dumps(state);continued=json.loads(other.continue_state(encoded));self.assertEqual(continued['rng'],state['rng']);self.assertEqual(continued['heat'],.25);self.assertEqual(continued['steps'],3);self.assertEqual(continued['parameters'],other.to_dict());reseed=replace(other,seed=72);self.assertEqual(reseed.continue_state(encoded),reseed._initial_json)


@skipUnless(np is not None,'requires arrays extra')
class FastForwardMotion(TestCase):
    def frames(self,model,**kwargs):
        from matterweave.array_md import periodic_md
        options=dict(masses=(1.,2.),integrator=model,steps=7,dt=.001,pressure=True);options.update(kwargs);positions=options.pop('positions',((1.,2.,3.),(3.,2.,1.)));velocities=options.pop('velocities',((.1,-.2,.3),(-.2,.1,.4)));return list(periodic_md(positions,velocities,Cell((8.,)*3),**options))

    def test_literal_ou_verlet_ou_and_all_flip_modes(self):
        old=np.asarray(((.1,-.2,.3),(-.2,.1,.4)));positions=np.asarray(((1.,2.,3.),(3.,2.,1.)));dt=.05;tau=.01;temperature=.3;c=exp(-dt/(2*tau))
        for mode in ('no_flip','hard','soft','rescale'):
            frames=self.frames(FastForwardLangevinIntegrator(temperature,tau,71,flip=mode),steps=1,dt=dt);rng=Random(71);velocity=old.copy();position=positions.copy()
            for half in range(2):
                for i,mass in enumerate((1.,2.)):
                    candidate=c*velocity[i]+sqrt((1-c*c)*temperature/mass)*np.asarray([rng.gauss(0.,1.) for _ in range(3)]);before=velocity[i].copy()
                    if mode=='hard':candidate=np.asarray([abs(value) if previous>0 else -abs(value) if previous<0 else value for previous,value in zip(before,candidate)])
                    elif mode=='soft' and np.dot(before,candidate)<0:candidate=candidate-2*np.dot(before,candidate)*before/np.dot(before,before)
                    elif mode=='rescale':candidate=before*np.linalg.norm(candidate)/np.linalg.norm(before)
                    velocity[i]=candidate
                if not half:position+=dt*velocity
            np.testing.assert_allclose(frames[-1].positions,position,rtol=0,atol=4e-15);np.testing.assert_allclose(frames[-1].velocities,velocity,rtol=0,atol=4e-15);self.assertAlmostEqual(fast_forward_heat(frames[-1]),frames[0].kinetic_energy-frames[-1].kinetic_energy,places=14);self.assertEqual(json.loads(frames[-1].integrator_state)['steps'],1)

    def test_closed_free_cooling_position_and_heat(self):
        tau=.03;dt=.001;steps=12;c=exp(-dt/tau);half=exp(-dt/(2*tau));initial=np.asarray(((.1,-.2,.3),(-.2,.1,.4)));position=np.asarray(((1.,2.,3.),(3.,2.,1.)))
        for mode in ('no_flip','hard','soft','rescale'):
            frames=self.frames(FastForwardLangevinIntegrator(0.,tau,71,flip=mode),steps=steps,dt=dt)
            for index,frame in enumerate(frames):np.testing.assert_allclose(frame.velocities,initial*c**index,rtol=0,atol=3e-15);np.testing.assert_allclose(frame.positions,position+dt*half*(1-c**index)/(1-c)*initial,rtol=0,atol=4e-15);self.assertAlmostEqual(frame.kinetic_energy+fast_forward_heat(frame),frames[0].kinetic_energy,places=14)

    def test_zero_direction_rescale_heats_or_remains_finite_at_zero_target(self):
        for temperature in (0.,.2):
            frames=self.frames(FastForwardLangevinIntegrator(temperature,.03,71),velocities=((0.,)*3,)*2);self.assertTrue(np.isfinite(frames[-1].positions).all());self.assertTrue(np.isfinite(frames[-1].velocities).all());self.assertEqual(frames[-1].kinetic_energy==0.,temperature==0.)

    def test_group_selects_inertial_and_bath_steps(self):
        frames=self.frames(FastForwardLangevinIntegrator(.1,.03,71,particles=(0,)),potentials=[UniformField(force=(.01,.02,.03))]);np.testing.assert_array_equal(frames[-1].positions[1],frames[0].positions[1]);np.testing.assert_array_equal(frames[-1].velocities[1],frames[0].velocities[1]);self.assertFalse(np.array_equal(frames[-1].positions[0],frames[0].positions[0]))

    def test_empty_group_skips_unused_noise_and_bad_target(self):
        model=FastForwardLangevinIntegrator('1/0',1e-308,71,particles=());frames=self.frames(model,dt=1e308,steps=1);np.testing.assert_array_equal(frames[0].positions,frames[1].positions);np.testing.assert_array_equal(frames[0].velocities,frames[1].velocities);self.assertEqual(fast_forward_heat(frames[-1]),0.)

    def test_huge_velocity_rescale_has_finite_direction_and_heat(self):
        model=FastForwardLangevinIntegrator(0.,1.,71);frames=self.frames(model,masses=(1e-300,)*2,positions=((0.,)*3,)*2,velocities=((1e300,1e300,0.),)*2,dt=200.,steps=1);self.assertTrue(np.isfinite(frames[-1].velocities).all());np.testing.assert_allclose(frames[-1].velocities[:,:2]/(exp(-200)*1e300),1.,rtol=4e-15,atol=0);self.assertTrue(np.isfinite(fast_forward_heat(frames[-1])))

    def test_complete_random_heat_force_checkpoint_every_mode_and_pressure_setting(self):
        from matterweave import SelfPropulsion
        from matterweave.checkpoint import save_checkpoint,restart
        for mode in ('no_flip','hard','soft','rescale'):
            for pressure in (False,True):
                model=FastForwardLangevinIntegrator(.1,.03,71,flip=mode);frames=self.frames(model,potentials=[SelfPropulsion(.01,mode='velocity')],pressure=pressure)
                with TemporaryDirectory() as tmp:
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=pressure))
                    for a,b in zip(tail,frames[3:]):
                        for field in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.kinetic_energy,b.kinetic_energy)
                    with self.assertRaises(ValueError):list(restart(path,steps=1,integrator=BrownianIntegrator(.1,.7,71)))

    def test_deleted_protocol_uses_absolute_target_and_retains_random_heat(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        first=FastForwardLangevinIntegrator('.1+.002*s',.03,71,flip='hard');second=replace(first,flip='soft');positions=((1.,2.,3.),(3.,2.,1.));velocities=((.1,-.2,.3),(-.2,.1,.4))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=positions,velocities=velocities,masses=(1.,2.),box=(8.,)*3,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));a=self.frames(first,steps=5);b=self.frames(replace(second,step_offset=5),positions=a[-1].positions,velocities=a[-1].velocities,dt=.002,steps=7,_integrator_state=replace(second,step_offset=5).continue_state(a[-1].integrator_state))
            for expected,actual in zip(a+b,frames):np.testing.assert_array_equal(expected.positions,actual.positions);np.testing.assert_array_equal(expected.velocities,actual.velocities);self.assertEqual(expected.integrator_state,actual.integrator_state)
            for index in (3,6,7):
                saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[index]);tail=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[index:]))
                for expected,actual in zip(frames[index:],tail):np.testing.assert_array_equal(expected.positions,actual.positions);np.testing.assert_array_equal(expected.velocities,actual.velocities);self.assertEqual(expected.integrator_state,actual.integrator_state)

    def test_geometry_ensemble_and_zero_step_row_guards(self):
        from matterweave import NoseHoover,Langevin,Rattle
        model=FastForwardLangevinIntegrator(.1,.03,71)
        for options in (dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,31)),dict(constraints=Rattle([(0,1,2.)])),dict(radii=(.4,.5)),dict(semiaxes=((.3,)*3,)*2)):
            with self.assertRaises(ValueError):self.frames(model,**options)
        with self.assertRaises(ValueError):self.frames(replace(model,particles=(2,)),steps=0)

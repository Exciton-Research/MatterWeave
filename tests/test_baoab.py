#!/usr/bin/env python3
"""BAOAB split, projected noise, physical heat and exact continuation."""

from dataclasses import FrozenInstanceError,replace
import json
from math import exp,sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import BAOABIntegrator,baoab_heat,Cell,UniformField
from matterweave.registered_integrators import builtin_from_spec,builtin_from_phase

try:
    import numpy as np
except ImportError:
    np=None


class BAOABSettings(TestCase):
    def test_frozen_parameters_factories_and_replacement(self):
        from matterweave import __all__
        self.assertIn('BAOABIntegrator',__all__);self.assertIn('baoab_heat',__all__)
        model=BAOABIntegrator(.1,.03,71,zero=True);self.assertEqual(builtin_from_spec(model.to_dict()),model);self.assertEqual(builtin_from_phase(model.name,json.loads(model._initial_json)),model);self.assertFalse(replace(model,zero=False).zero)
        with self.assertRaises(FrozenInstanceError):model.seed=72
        for options in (dict(temperature=-1.),dict(damping_time=0.),dict(seed=True),dict(zero=1),dict(particles=(0,0)),dict(step_offset=-1),dict(final_temperature=.2)):
            args=dict(temperature=.1,damping_time=.03,seed=71);args.update(options)
            with self.assertRaises(ValueError):BAOABIntegrator(**args)

    def test_complete_phase_validation_and_heat_guard(self):
        model=BAOABIntegrator(.1,.03,71)
        for key,value in (('half',1),('half',True),('heat',float('inf')),('algorithm','bad'),('steps',-1)):
            state=json.loads(model._initial_json);state[key]=value
            with self.assertRaises(ValueError):builtin_from_phase(model.name,state)
        with self.assertRaises(ValueError):baoab_heat(object())

    def test_same_seed_carries_stream_and_heat_changed_seed_resets(self):
        first=BAOABIntegrator(.1,.03,71);second=replace(first,zero=True,temperature=.2);state=json.loads(first._initial_json);state['heat']=.25;state['steps']=3;result=json.loads(second.continue_state(json.dumps(state)));self.assertEqual(result['rng'],state['rng']);self.assertEqual(result['heat'],.25);self.assertEqual(result['steps'],3);self.assertEqual(result['parameters'],second.to_dict());third=replace(second,seed=72);self.assertEqual(third.continue_state(json.dumps(state)),third._initial_json)


@skipUnless(np is not None,'requires arrays extra')
class BAOABMotion(TestCase):
    def frames(self,model,**kwargs):
        from matterweave.array_md import periodic_md
        options=dict(masses=(1.,2.,3.),integrator=model,steps=7,dt=.001,pressure=True);options.update(kwargs);positions=options.pop('positions',((1.,2.,3.),(3.,2.,1.),(2.,3.,1.)));velocities=options.pop('velocities',((.1,-.2,.3),(-.2,.1,.4),(.1,.2,-.3)));return list(periodic_md(positions,velocities,Cell((8.,)*3),**options))

    def test_literal_split_and_mass_weighted_noise_projection(self):
        dt=.05;tau=.03;temperature=.3;force=np.asarray((.03,-.02,.01));masses=np.asarray((1.,2.,3.));initial=np.asarray(((.1,-.2,.3),(-.2,.1,.4),(.1,.2,-.3)));position=np.asarray(((1.,2.,3.),(3.,2.,1.),(2.,3.,1.)))
        for zero in (False,True):
            frames=self.frames(BAOABIntegrator(temperature,tau,71,zero=zero),steps=1,dt=dt,potentials=[UniformField(force=force)]);rng=Random(71);before=initial+dt*force/(2*masses[:,None]);noise=np.asarray([[sqrt((1-exp(-2*dt/tau))*temperature/m)*rng.gauss(0.,1.) for axis in range(3)] for m in masses]);correction=np.sum(masses[:,None]*noise,axis=0)/sum(masses) if zero else 0.;after=exp(-dt/tau)*before+noise-correction;wanted_position=position+dt*(before+after)/2;wanted_velocity=after+dt*force/(2*masses[:,None]);np.testing.assert_allclose(frames[-1].positions,wanted_position,rtol=0,atol=4e-15);np.testing.assert_allclose(frames[-1].velocities,wanted_velocity,rtol=0,atol=3e-15);self.assertAlmostEqual(baoab_heat(frames[-1]),float(np.sum(masses[:,None]*(before*before-after*after))/2),places=14)

    def test_closed_free_cooling_and_physical_heat(self):
        dt=.001;tau=.03;c=exp(-dt/tau);frames=self.frames(BAOABIntegrator(0.,tau,71),steps=12,dt=dt)
        for n,frame in enumerate(frames):np.testing.assert_allclose(frame.velocities,frames[0].velocities*c**n,rtol=0,atol=3e-15);np.testing.assert_allclose(frame.positions,frames[0].positions+dt*(1+c)*(1-c**n)/(2*(1-c))*frames[0].velocities,rtol=0,atol=5e-15);self.assertAlmostEqual(frame.kinetic_energy+baoab_heat(frame),frames[0].kinetic_energy,places=14)

    def test_zero_noise_projection_preserves_damped_group_momentum(self):
        frames=self.frames(BAOABIntegrator(.3,.03,71,zero=True),steps=9,dt=.01);masses=np.asarray((1.,2.,3.))[:,None];initial=np.sum(masses*frames[0].velocities,axis=0)
        for n,frame in enumerate(frames):np.testing.assert_allclose(np.sum(masses*frame.velocities,axis=0),exp(-n*.01/.03)*initial,rtol=0,atol=2e-15);self.assertAlmostEqual(frame.kinetic_energy+baoab_heat(frame),frames[0].kinetic_energy,places=14)

    def test_single_zero_noise_owner_cannot_be_heated_and_retains_draws(self):
        frames=self.frames(BAOABIntegrator(1e308,.03,71,zero=True,particles=(0,)),masses=(1e-308,2.,3.),steps=1);np.testing.assert_allclose(frames[-1].velocities[0],frames[0].velocities[0]*exp(-.001/.03),rtol=0,atol=1e-16);rng=Random(71)
        for _ in range(3):rng.gauss(0.,1.)
        self.assertEqual(json.loads(frames[-1].integrator_state)['rng'],json.loads(json.dumps(rng.getstate())))

    def test_destination_step_target_and_gaussian_cache(self):
        ramp=BAOABIntegrator(.1,.03,71,final_temperature=.3,ramp_steps=10);a=self.frames(ramp,steps=1);b=self.frames(BAOABIntegrator(.12,.03,71),steps=1);np.testing.assert_allclose(a[-1].positions,b[-1].positions,rtol=0,atol=1e-15);np.testing.assert_allclose(a[-1].velocities,b[-1].velocities,rtol=0,atol=2e-16);self.assertIsNotNone(json.loads(a[-1].integrator_state)['rng'][2])

    def test_group_empty_target_and_zero_step_validation(self):
        frames=self.frames(BAOABIntegrator(.1,.03,71,particles=(0,)));np.testing.assert_array_equal(frames[-1].positions[1:],frames[0].positions[1:]);np.testing.assert_array_equal(frames[-1].velocities[1:],frames[0].velocities[1:]);model=BAOABIntegrator('1/0',1e-308,71,particles=());frames=self.frames(model,steps=1,dt=1e308);np.testing.assert_array_equal(frames[-1].positions,frames[0].positions);self.assertEqual(json.loads(frames[-1].integrator_state)['rng'],json.loads(model._initial_json)['rng']);self.assertEqual(baoab_heat(frames[-1]),0.)
        with self.assertRaises(ValueError):self.frames(BAOABIntegrator(.1,.03,71,particles=(3,)),steps=0)

    def test_small_dimensionless_step_keeps_dimensional_noise(self):
        frames=self.frames(BAOABIntegrator(1e200,1e200,71),velocities=((0.,)*3,)*3,steps=1,dt=1e-200);self.assertGreater(frames[-1].kinetic_energy,0.);self.assertLess(baoab_heat(frames[-1]),0.)

    def test_random_heat_and_force_cache_restart_every_projection(self):
        from matterweave import SelfPropulsion
        from matterweave.checkpoint import save_checkpoint,restart
        for zero in (False,True):
            frames=self.frames(BAOABIntegrator(.1,.03,71,zero=zero),potentials=[SelfPropulsion(.01,mode='velocity')])
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=True))
                for a,b in zip(tail,frames[3:]):
                    for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.kinetic_energy,b.kinetic_energy)

    def test_deleted_protocol_target_clock_and_random_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        first=BAOABIntegrator('.1+.002*s',.03,71);second=replace(first,zero=True)
        with TemporaryDirectory() as tmp:
            initial=self.frames(first,steps=0)[0];path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=initial.positions.tolist(),velocities=initial.velocities.tolist(),masses=(1.,2.,3.),box=(8.,)*3,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));a=self.frames(first,steps=5);translated=replace(second,step_offset=5);b=self.frames(translated,positions=a[-1].positions,velocities=a[-1].velocities,dt=.002,steps=7,_integrator_state=translated.continue_state(a[-1].integrator_state))
            for expected,actual in zip(a+b,frames):np.testing.assert_array_equal(expected.positions,actual.positions);np.testing.assert_array_equal(expected.velocities,actual.velocities);self.assertEqual(expected.integrator_state,actual.integrator_state)
            for index in (3,5,6,8):
                saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[index]);tail=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[index:]))
                for expected,actual in zip(frames[index:],tail):np.testing.assert_array_equal(expected.positions,actual.positions);np.testing.assert_array_equal(expected.velocities,actual.velocities);self.assertEqual(expected.integrator_state,actual.integrator_state)

    def test_geometry_ensemble_and_constraint_guards(self):
        from matterweave import NoseHoover,Langevin,Rattle
        for options in (dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,31)),dict(constraints=Rattle([(0,1,2.)])),dict(radii=(.4,.5,.6)),dict(semiaxes=((.3,)*3,)*3)):
            with self.assertRaises(ValueError):self.frames(BAOABIntegrator(.1,.03,71),**options)

#!/usr/bin/env python3
"""Prony-memory splitting, auxiliary-force noise, clocks and complete restart."""

from dataclasses import replace
import json
from math import exp,sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import PronyLangevinIntegrator,prony_auxiliary,prony_force,Cell,UniformField
from matterweave.registered_integrators import builtin_from_spec,builtin_from_phase

try:
    import numpy as np
except ImportError:
    np=None


class PronySettings(TestCase):
    def test_parameters_factories_replacement_and_immutable_terms(self):
        from matterweave import __all__
        for name in ('PronyLangevinIntegrator','prony_auxiliary','prony_force'):self.assertIn(name,__all__)
        terms=[[.5,.3],[1.,.7]];model=PronyLangevinIntegrator(.1,terms,71);terms[0][0]=999.;self.assertEqual(model.terms[0],(.5,.3));self.assertEqual(model.distribution,'uniform');self.assertEqual(builtin_from_spec(model.to_dict()),model);self.assertEqual(builtin_from_phase(model.name,json.loads(model._initial_json)),model);self.assertTrue(replace(model,zero=True).zero)
        for options in (dict(terms=()),dict(terms=((-1.,1.),)),dict(terms=((1.,0.),)),dict(terms=((True,1.),)),dict(terms=((1.,1.,1.),)),dict(frozen=1),dict(zero='yes'),dict(distribution='none'),dict(seed=True),dict(max_terms=17),dict(step_offset=-1)):
            args=dict(temperature=.1,terms=((.5,.3),),seed=71);args.update(options)
            with self.assertRaises(ValueError):PronyLangevinIntegrator(**args)

    def test_corrupt_phase_and_uninitialized_diagnostic_guards(self):
        model=PronyLangevinIntegrator(.1,((.5,.3),),71)
        for key,value in (('half',1),('half',True),('steps',-1),('owners',True),('auxiliary',[]),('rng',[])):
            state=json.loads(model._initial_json);state[key]=value
            with self.assertRaises(ValueError):builtin_from_phase(model.name,state)
        for diagnostic in (prony_auxiliary,prony_force):
            with self.assertRaises(ValueError):diagnostic(object())

    def test_seed_carry_reset_and_term_count_guard(self):
        model=PronyLangevinIntegrator(.1,((.5,.3),),71);other=replace(model,temperature=.2,distribution='gaussian');continued=json.loads(other.continue_state(model._initial_json));self.assertEqual(continued['rng'],json.loads(model._initial_json)['rng']);self.assertEqual(continued['parameters'],other.to_dict());reset=replace(other,seed=72);self.assertEqual(reset.continue_state(model._initial_json),reset._initial_json)
        with self.assertRaises(ValueError):replace(model,terms=((.5,.3),(1.,.7))).continue_state(model._initial_json)


@skipUnless(np is not None,'requires arrays extra')
class PronyMotion(TestCase):
    def frames(self,model,**kwargs):
        from matterweave.array_md import periodic_md
        options=dict(masses=(1.,2.,3.),integrator=model,steps=7,dt=.001,pressure=True);options.update(kwargs);positions=options.pop('positions',((1.,2.,3.),(3.,2.,1.),(2.,3.,1.)));velocities=options.pop('velocities',((.1,-.2,.3),(-.2,.1,.4),(.1,.2,-.3)));return list(periodic_md(positions,velocities,Cell((8.,)*3),**options))

    def test_literal_auxiliary_update_and_shared_global_noise_projection(self):
        dt=.01;temperature=.2;terms=((.5,.3),(1.,.7));mass=np.asarray((1.,2.,3.))[:,None];initial=np.asarray([[[.01,.02,.03],[-.02,.01,.04]]]*3);force=np.asarray((.03,-.02,.01))
        for distribution in ('uniform','gaussian'):
            for zero in (False,True):
                frames=self.frames(PronyLangevinIntegrator(temperature,terms,71,initial_auxiliary=initial,distribution=distribution,zero=zero),dt=dt,steps=1,potentials=[UniformField(force=force)]);rng=Random(71);half=frames[0].velocities+dt*(force+np.sum(initial,axis=1))/(2*mass);position=frames[0].positions+dt*half;noise=np.empty_like(initial);wanted=initial.copy()
                for i in range(3):
                    for k,(c,tau) in enumerate(terms):
                        theta=exp(-dt/tau);amplitude=sqrt((24 if distribution=='uniform' else 2)*temperature*c/dt)*(1-theta);noise[i,k]=[amplitude*(rng.random()-.5 if distribution=='uniform' else rng.gauss(0.,1.)) for axis in range(3)];wanted[i,k]=theta*initial[i,k]-(1-theta)*c*half[i]
                wanted+=noise-(np.mean(noise,axis=(0,1)) if zero else 0.);velocity=half+dt*(force+np.sum(wanted,axis=1))/(2*mass);np.testing.assert_allclose(frames[-1].positions,position,rtol=0,atol=2e-15);np.testing.assert_allclose(frames[-1].velocities,velocity,rtol=0,atol=2e-15);np.testing.assert_allclose(prony_auxiliary(frames[-1]),wanted,rtol=0,atol=3e-15);np.testing.assert_allclose(prony_force(frames[-1]),np.sum(wanted,axis=1),rtol=0,atol=3e-15);np.testing.assert_array_equal(frames[-1].forces,np.asarray((force,)*3));self.assertFalse(prony_auxiliary(frames[-1]).flags.writeable)

    def test_frozen_initialization_still_consumes_source_uniform_draws(self):
        model=PronyLangevinIntegrator(0.,((.5,.3),(1.,.7)),71,frozen=True);frame=self.frames(model,steps=0)[0];np.testing.assert_array_equal(prony_auxiliary(frame),0.);rng=Random(71)
        for _ in range(18):rng.random()
        self.assertEqual(json.loads(frame.integrator_state)['rng'],json.loads(json.dumps(rng.getstate())))

    def test_initial_auxiliary_variance_formula_and_gaussian_cache_checkpoint(self):
        from matterweave.checkpoint import save_checkpoint,restart
        model=PronyLangevinIntegrator(.2,((.5,.3),),71,distribution='gaussian');frames=self.frames(model);rng=Random(71);wanted=np.asarray([[[sqrt(.2*.5/.3)*rng.gauss(0.,1.) for axis in range(3)]] for i in range(3)]);np.testing.assert_allclose(prony_auxiliary(frames[0]),wanted,rtol=0,atol=3e-16);self.assertIsNotNone(json.loads(frames[0].integrator_state)['rng'][2])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'initial.npz';save_checkpoint(path,frames[0]);tail=list(restart(path,steps=7,pressure=True))
            for a,b in zip(tail,frames):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.integrator_state,b.integrator_state)

    def test_zero_weights_give_verlet_and_zero_auxiliaries(self):
        from matterweave.array_md import periodic_md
        model=PronyLangevinIntegrator('1/0',((0.,.3),),71);frames=self.frames(model,potentials=[UniformField(force=(.03,-.02,.01))]);ordinary=list(periodic_md(frames[0].positions,frames[0].velocities,Cell((8.,)*3),masses=(1.,2.,3.),potentials=[UniformField(force=(.03,-.02,.01))],steps=7,dt=.001,pressure=True))
        for a,b in zip(frames,ordinary):np.testing.assert_allclose(a.positions,b.positions,rtol=0,atol=3e-15);np.testing.assert_allclose(a.velocities,b.velocities,rtol=0,atol=3e-15);np.testing.assert_array_equal(prony_auxiliary(a),0.)

    def test_single_zero_noise_and_empty_groups_skip_unused_target(self):
        model=PronyLangevinIntegrator('1/0',((.5,.3),),71,frozen=True,zero=True,particles=(0,));frames=self.frames(model);self.assertTrue(np.isfinite(frames[-1].velocities).all());empty=self.frames(replace(model,particles=()),dt=1e308,steps=1);np.testing.assert_array_equal(empty[-1].positions,empty[0].positions);np.testing.assert_array_equal(prony_auxiliary(empty[-1]),0.)

    def test_one_step_zero_projected_noise_removes_total_random_momentum(self):
        model=PronyLangevinIntegrator(.2,((.5,.3),(1.,.7)),71,frozen=True,zero=True);frames=self.frames(model,velocities=((0.,)*3,)*3,steps=1);np.testing.assert_allclose(np.sum(np.asarray((1.,2.,3.))[:,None]*frames[-1].velocities,axis=0),0.,rtol=0,atol=2e-18)

    def test_lagged_target_clock_and_explicit_initial_auxiliary_is_copied(self):
        initial=np.zeros((3,1,3));model=PronyLangevinIntegrator(.1,((.5,.3),),71,initial_auxiliary=initial,final_temperature=.3,ramp_steps=10);initial[:]=999.;a=self.frames(model,steps=1);b=self.frames(replace(model,final_temperature=None,ramp_steps=None),steps=1);np.testing.assert_array_equal(a[-1].velocities,b[-1].velocities);np.testing.assert_array_equal(prony_auxiliary(a[0]),0.)

    def test_dimensional_noise_survives_small_step_and_large_parameters(self):
        frames=self.frames(PronyLangevinIntegrator(1e200,((1e200,1e200),),71,frozen=True),positions=((0.,)*3,)*3,velocities=((0.,)*3,)*3,dt=1e-200,steps=1);self.assertTrue(np.any(prony_auxiliary(frames[-1])));self.assertTrue(np.any(frames[-1].velocities));self.assertTrue(np.isfinite(prony_auxiliary(frames[-1])).all())

    def test_group_auxiliary_owner_resources_and_configuration_guards(self):
        model=PronyLangevinIntegrator(.1,((.5,.3),),71,particles=(0,));frames=self.frames(model);np.testing.assert_array_equal(frames[-1].positions[1:],frames[0].positions[1:]);np.testing.assert_array_equal(frames[-1].velocities[1:],frames[0].velocities[1:]);np.testing.assert_array_equal(prony_auxiliary(frames[-1])[1:],0.)
        for control in (replace(model,particles=(3,)),replace(model,max_atoms=2),replace(model,max_auxiliary_values=8),replace(model,initial_auxiliary=(((0.,)*3,),))):
            with self.assertRaises(ValueError):self.frames(control,steps=0)
        with self.assertRaises(ValueError):replace(model,frozen=True,initial_auxiliary=(((0.,)*3,),)*3)

    def test_complete_auxiliary_force_cache_and_random_phase_continuation(self):
        from matterweave import SelfPropulsion
        from matterweave.checkpoint import save_checkpoint,restart
        for distribution in ('uniform','gaussian'):
            model=PronyLangevinIntegrator(.1,((.5,.3),),71,distribution=distribution);frames=self.frames(model,potentials=[SelfPropulsion(.01,mode='velocity')])
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=5,pressure=True))
                for a,b in zip(tail,frames[2:]):
                    for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
            with self.assertRaises(ValueError):self.frames(model,masses=(1.,2.),positions=((1.,2.,3.),(3.,2.,1.)),velocities=((.1,.2,.3),)*2,steps=0,_integrator_state=frames[2].integrator_state)

    def test_deleted_protocol_retains_auxiliary_state_and_absolute_target(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        model=PronyLangevinIntegrator('.1+.002*s',((.5,.3),),71,frozen=True)
        with TemporaryDirectory() as tmp:
            first=self.frames(model,steps=0)[0];path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=first.positions.tolist(),velocities=first.velocities.tolist(),masses=(1.,2.,3.),box=(8.,)*3,potentials=[],integrator=model.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=replace(model,terms=((.7,.4),),zero=True).to_dict())])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));self.assertEqual(json.loads(frames[-1].integrator_state)['steps'],12)
            for index in (3,5,6,8):
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[index]);tail=list(restart(path,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[index:]))
                for a,b in zip(tail,frames[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.integrator_state,b.integrator_state)

    def test_geometry_ensemble_and_constraint_guards(self):
        from matterweave import NoseHoover,Langevin,Rattle
        model=PronyLangevinIntegrator(.1,((.5,.3),),71)
        for options in (dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,31)),dict(constraints=Rattle([(0,1,2.)])),dict(radii=(.4,.5,.6)),dict(semiaxes=((.3,)*3,)*3)):
            with self.assertRaises(ValueError):self.frames(model,**options)

#!/usr/bin/env python3
"""GLE coefficients, auxiliary state, cadence and full random continuation."""

from dataclasses import replace
import json
from math import cos,exp,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import GeneralizedLangevinIntegrator,gle_auxiliary,gle_heat,read_gle_matrix,Cell,UniformField
from matterweave.registered_integrators import builtin_from_spec,builtin_from_phase

try:
    import numpy as np
except ImportError:
    np=None


class GLEMatrixFiles(TestCase):
    def test_matrix_text_comments_and_finite_square_values(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'matrix.A';path.write_text('# drift\n1 -2e0 # first\n2 1\n');self.assertEqual(read_gle_matrix(path),((1.,-2.),(2.,1.)))
            for text in ('','1 2 3','nan 0 0 1','1 bad 0 1'):
                path.write_text(text)
                with self.assertRaises(ValueError):read_gle_matrix(path)

    def test_matrix_file_bounds(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'matrix.A';path.write_text('1 0\n0 1\n')
            for options in (dict(max_dimension=1),dict(max_bytes=3),dict(max_dimension=True)):
                with self.assertRaises(ValueError):read_gle_matrix(path,**options)


@skipUnless(np is not None,'requires arrays extra')
class GeneralizedLangevinMotion(TestCase):
    def frames(self,control,**kwargs):
        from matterweave.array_md import periodic_md
        options=dict(masses=(2.,),integrator=control,dt=.001,steps=7,pressure=True);options.update(kwargs);positions=options.pop('positions',((1.,2.,3.),));velocities=options.pop('velocities',((.1,.2,.3),));return list(periodic_md(positions,velocities,Cell((8.,)*3),**options))

    def test_matrix_and_settings_validation_round_trip(self):
        model=GeneralizedLangevinIntegrator(((1.,-2.),(2.,1.)),.1,71);self.assertEqual(builtin_from_spec(model.to_dict()),model);self.assertEqual(builtin_from_phase(model.name,json.loads(model._initial_json)),model);self.assertEqual(replace(model,every=3).every,3)
        for options in (dict(drift=((0.,1.),(0.,0.))),dict(drift=((True,0.),(0.,1.))),dict(drift=((1.,2.),)),dict(drift=((float('inf'),0.),(0.,1.))),dict(covariance=((1.,2.),(2.,1.))),dict(covariance=((1.,.2),(.1,1.))),dict(covariance=((1.,),)),dict(every=0),dict(seed=True),dict(max_dimension=17),dict(covariance=((1.,0.),(0.,1.)),final_temperature=.2,ramp_steps=3)):
            args=dict(drift=((1.,-2.),(2.,1.)),temperature=.1,seed=71);args.update(options)
            with self.assertRaises(ValueError):GeneralizedLangevinIntegrator(**args)

    def test_closed_damped_rotor_in_auxiliary_momentum_space(self):
        model=GeneralizedLangevinIntegrator(((1.,-2.),(2.,1.)),0.,71);dt=.01;frames=self.frames(model,dt=dt,steps=12);old=np.asarray((.1,.2,.3));position=np.asarray((1.,2.,3.))
        for n,frame in enumerate(frames):
            time=n*dt;np.testing.assert_allclose(frame.velocities[0],exp(-time)*cos(2*time)*old,rtol=0,atol=3e-15);np.testing.assert_allclose(gle_auxiliary(frame)[0,:,0],-sqrt(2.)*exp(-time)*sin(2*time)*old,rtol=0,atol=3e-15);wanted=position+dt*sum(exp(-(j-.5)*dt)*cos(2*(j-.5)*dt) for j in range(1,n+1))*old;np.testing.assert_allclose(frame.positions[0],wanted,rtol=0,atol=4e-15);self.assertAlmostEqual(frame.kinetic_energy+gle_heat(frame),frames[0].kinetic_energy,places=14)

    def test_explicit_auxiliary_transfers_energy_at_zero_temperature(self):
        initial=np.asarray([[[.2],[.3],[.4]]]);control=GeneralizedLangevinIntegrator(((1.,-2.),(2.,1.)),0.,71,initial_auxiliary=initial);initial[:]=99.;frames=self.frames(control,velocities=((0.,)*3,),dt=.01,steps=1);wanted=exp(-.01)*sin(.02)*np.asarray((.2,.3,.4))/sqrt(2.);np.testing.assert_allclose(frames[-1].velocities[0],wanted,rtol=0,atol=3e-16);self.assertLess(gle_heat(frames[-1]),0.);self.assertFalse(gle_auxiliary(frames[0]).flags.writeable)

    def test_initial_auxiliary_and_cached_gaussian_are_checkpointed_before_step_one(self):
        from matterweave.checkpoint import save_checkpoint,restart
        control=GeneralizedLangevinIntegrator(((1.,-.4),(.4,2.)),.1,71);frames=self.frames(control);phase=json.loads(frames[0].integrator_state);self.assertEqual(phase['owners'],1);self.assertIsNotNone(phase['rng'][2]);self.assertTrue(np.any(gle_auxiliary(frames[0])))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'initial.npz';save_checkpoint(path,frames[0]);tail=list(restart(path,steps=7,pressure=True))
            for a,b in zip(tail,frames):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.integrator_state,b.integrator_state)

    def test_full_auxiliary_noise_heat_and_velocity_force_continuation(self):
        from matterweave import ViscousDrag
        from matterweave.checkpoint import save_checkpoint,restart
        for every in (1,3):
            control=GeneralizedLangevinIntegrator(((1.,-.4),(.4,2.)),.1,71,every=every);frames=self.frames(control,potentials=[ViscousDrag(.02)],steps=10)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[4]);tail=list(restart(path,steps=6,pressure=True))
                for a,b in zip(tail,frames[4:]):
                    for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.kinetic_energy,b.kinetic_energy)

    def test_stride_counts_and_old_velocity_decay(self):
        control=GeneralizedLangevinIntegrator(((2.,),),0.,71,every=3);frames=self.frames(control,steps=9,dt=.01)
        for n,frame in enumerate(frames):
            count=(n+2)//3;np.testing.assert_allclose(frame.velocities,np.asarray(((.1,.2,.3),))*exp(-2*.03*count),rtol=0,atol=3e-15);self.assertEqual(json.loads(frame.integrator_state)['remaining'],(-n)%3);self.assertEqual(gle_auxiliary(frame).shape,(1,3,0))

    def test_zero_drift_is_exact_inertial_motion_with_frozen_auxiliary(self):
        control=GeneralizedLangevinIntegrator(((0.,0.),(0.,0.)),.1,71);frames=self.frames(control,steps=5)
        for frame in frames:np.testing.assert_array_equal(frame.velocities,frames[0].velocities);np.testing.assert_array_equal(gle_auxiliary(frame),gle_auxiliary(frames[0]));self.assertEqual(gle_heat(frame),0.)

    def test_small_step_diagonal_noise_does_not_cancel(self):
        control=GeneralizedLangevinIntegrator(((1.,0.),(0.,2.)),1.,71);frames=self.frames(control,velocities=((0.,)*3,),dt=1e-20,steps=1);self.assertGreater(frames[-1].kinetic_energy,0.);self.assertLess(gle_heat(frames[-1]),0.)

    def test_fixed_nonequilibrium_covariance_ignores_scalar_target(self):
        covariance=((.1,0.),(0.,.9));first=GeneralizedLangevinIntegrator(((2.,.4),(.4,3.)),0.,71,covariance=covariance);a=self.frames(first);b=self.frames(replace(first,temperature=999.))
        for x,y in zip(a,b):np.testing.assert_array_equal(x.positions,y.positions);np.testing.assert_array_equal(x.velocities,y.velocities);np.testing.assert_array_equal(gle_auxiliary(x),gle_auxiliary(y));self.assertEqual(gle_heat(x),gle_heat(y))

    def test_cadence_group_and_unused_target(self):
        model=GeneralizedLangevinIntegrator(((1.,-.4),(.4,2.)),.1,71,particles=(0,));frames=self.frames(model,masses=(1.,2.),positions=((1.,2.,3.),(3.,2.,1.)),velocities=((.1,.2,.3),(-.1,.2,.3)));np.testing.assert_array_equal(frames[-1].positions[1],frames[0].positions[1]);np.testing.assert_array_equal(frames[-1].velocities[1],frames[0].velocities[1]);np.testing.assert_array_equal(gle_auxiliary(frames[-1])[1],0.)
        empty=self.frames(replace(model,temperature='1/0',particles=()),steps=1);self.assertEqual(json.loads(empty[0].integrator_state)['rng'],json.loads(empty[-1].integrator_state)['rng']);np.testing.assert_array_equal(empty[0].positions,empty[-1].positions)

    def test_phase_owner_count_corruption_and_dimension_changes(self):
        model=GeneralizedLangevinIntegrator(((1.,-.4),(.4,2.)),.1,71);frame=self.frames(model,steps=1)[-1]
        for key,value in (('half',1),('remaining',1),('auxiliary',None),('owners',2)):
            phase=json.loads(frame.integrator_state);phase[key]=value
            with self.assertRaises(ValueError):builtin_from_phase(model.name,phase)
        with self.assertRaises(ValueError):self.frames(model,masses=(1.,2.),positions=((1.,2.,3.),(3.,2.,1.)),velocities=((.1,.2,.3),)*2,_integrator_state=frame.integrator_state,steps=0)
        with self.assertRaises(ValueError):GeneralizedLangevinIntegrator(((1.,),),.1,71).continue_state(frame.integrator_state)
        reset=GeneralizedLangevinIntegrator(((1.,),),.1,72);self.assertEqual(reset.continue_state(frame.integrator_state),reset._initial_json)

    def test_deleted_protocol_retains_auxiliary_cadence_and_absolute_targets(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        control=GeneralizedLangevinIntegrator(((1.,-.4),(.4,2.)),'.1+.002*s',71,every=3)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=((1.,2.,3.),),velocities=((.1,.2,.3),),masses=(2.,),box=(8.,)*3,potentials=[],integrator=control.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));a=self.frames(control,steps=5);second=replace(control,step_offset=5);b=self.frames(second,positions=a[-1].positions,velocities=a[-1].velocities,steps=7,dt=.002,_integrator_state=second.continue_state(a[-1].integrator_state))
            for expected,actual in zip(a+b,frames):np.testing.assert_array_equal(expected.positions,actual.positions);np.testing.assert_array_equal(expected.velocities,actual.velocities);self.assertEqual(expected.integrator_state,actual.integrator_state)
            for index in (3,5,6,8):
                saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[index]);tail=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[index:]))
                for expected,actual in zip(frames[index:],tail):np.testing.assert_array_equal(expected.positions,actual.positions);np.testing.assert_array_equal(expected.velocities,actual.velocities);self.assertEqual(expected.integrator_state,actual.integrator_state)

    def test_geometry_controls_and_memory_limits(self):
        from matterweave import NoseHoover,Rattle
        model=GeneralizedLangevinIntegrator(((1.,-.4),(.4,2.)),.1,71)
        for options in (dict(nvt=NoseHoover(.1,.3)),dict(radii=(.3,)),dict(constraints=Rattle(((0,1,1.),)))):
            with self.assertRaises(ValueError):self.frames(model,**options)
        with self.assertRaises(ValueError):self.frames(replace(model,max_auxiliary_values=2),steps=0)
        with self.assertRaises(ValueError):self.frames(replace(model,particles=(1,)),steps=0)

#!/usr/bin/env python3
"""GJ coefficient families, full/half velocities and exact latent continuation."""

from dataclasses import replace
import json
from math import exp,log,sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import GJFIntegrator,gjf_timestep,gjf_onsite,Cell,UniformField
from matterweave.registered_integrators import builtin_from_spec,builtin_from_phase

try:
    import numpy as np
except ImportError:
    np=None


def coefficients(method,dt,tau):
    r=dt/tau
    if method==1:a=(1-r/2)/(1+r/2)
    elif method==2:a=exp(-r)
    elif method==3:a=1-r
    elif method==4:a=(sqrt(1+4*r)-1)/(2*r)
    elif method==5:a=1/(1+r)
    elif method==6:a=1/(1+r/2)**2
    elif method==7:a=.7
    else:a=sqrt(1+r*r)-r
    return a,(1+a)/2,(1-a)/r


class GJFSettings(TestCase):
    def test_all_methods_parameter_factories_and_guards(self):
        from matterweave import __all__
        for name in ('GJFIntegrator','gjf_timestep','gjf_onsite'):self.assertIn(name,__all__)
        for method in range(1,9):
            model=GJFIntegrator(.1,.03,71,method=method,c2=.7 if method==7 else None);self.assertEqual(builtin_from_spec(model.to_dict()),model);self.assertEqual(builtin_from_phase(model.name,json.loads(model._initial_json)),model);self.assertEqual(replace(model,velocity='vfull').velocity,'vfull')
        for options in (dict(method=True),dict(method=0),dict(method=9),dict(method=7),dict(c2=.7),dict(method=7,c2=1.),dict(method=7,c2=0.),dict(velocity='half'),dict(seed=True),dict(particles=(0,0))):
            args=dict(temperature=.1,damping_time=.03,seed=71);args.update(options)
            with self.assertRaises(ValueError):GJFIntegrator(**args)
        self.assertAlmostEqual(gjf_timestep(.03,.7),.03*(1+.7)/(1-.7)*log(.7)**2/2,places=17)
        with self.assertRaises(ValueError):gjf_timestep(0.,.7)

    def test_phase_corruption_and_diagnostic_guard(self):
        model=GJFIntegrator(.1,.03,71)
        for key,value in (('half',1),('half',True),('steps',-1),('onsite',[]),('owners',True),('uses_onsite',1),('uses_onsite',True),('midpoint',[])):
            state=json.loads(model._initial_json);state[key]=value
            with self.assertRaises(ValueError):builtin_from_phase(model.name,state)
        with self.assertRaises(ValueError):gjf_onsite(object())

    def test_seed_reset_preserves_method_selection(self):
        first=GJFIntegrator(.1,.03,71);second=replace(first,seed=72,method=5);self.assertEqual(second.continue_state(first._initial_json),second._initial_json)


@skipUnless(np is not None,'requires arrays extra')
class GJFMotion(TestCase):
    def frames(self,model,**kwargs):
        from matterweave.array_md import periodic_md
        options=dict(masses=(1.,2.,3.),integrator=model,steps=7,dt=.001,pressure=True);options.update(kwargs);positions=options.pop('positions',((1.,2.,3.),(3.,2.,1.),(2.,3.,1.)));velocities=options.pop('velocities',((.1,-.2,.3),(-.2,.1,.4),(.1,.2,-.3)));return list(periodic_md(positions,velocities,Cell((8.,)*3),**options))

    def test_literal_split_every_method_and_both_velocity_choices(self):
        tau=.03;temperature=.2;mass=np.asarray((1.,2.,3.))[:,None];force=np.asarray((.03,-.02,.01));position=np.asarray(((1.,2.,3.),(3.,2.,1.),(2.,3.,1.)));velocity=np.asarray(((.1,-.2,.3),(-.2,.1,.4),(.1,.2,-.3)))
        for method in range(1,9):
            dt=gjf_timestep(tau,.7) if method==7 else .004;a,b,c=coefficients(method,dt,tau);q=sqrt(c/b);rng=Random(71);draw=np.asarray([[rng.gauss(0.,1.) for _ in range(3)] for i in range(3)]);kick=velocity+q*dt*force/(2*mass);middle=sqrt(b)*kick+np.sqrt(c*dt*temperature/(2*tau*mass))*draw;after=a/sqrt(b)*middle+np.sqrt(c*dt*temperature/(2*tau*mass*b))*draw;wanted_x=position+q*dt*(kick+after)/2;wanted_full=after+q*dt*force/(2*mass)
            for choice in ('vhalf','vfull'):
                frames=self.frames(GJFIntegrator(temperature,tau,71,method=method,c2=.7 if method==7 else None,velocity=choice),steps=1,dt=dt,potentials=[UniformField(force=force)]);np.testing.assert_allclose(frames[-1].positions,wanted_x,rtol=0,atol=5e-15);np.testing.assert_allclose(frames[-1].velocities,middle if choice=='vhalf' else wanted_full,rtol=0,atol=2e-15);np.testing.assert_allclose(gjf_onsite(frames[-1]),wanted_full,rtol=0,atol=2e-15);self.assertFalse(gjf_onsite(frames[-1]).flags.writeable)

    def test_half_output_carries_separate_onsite_velocity(self):
        a=self.frames(GJFIntegrator(.2,.03,71,velocity='vfull'));b=self.frames(GJFIntegrator(.2,.03,71,velocity='vhalf'))
        for full,half in zip(a,b):np.testing.assert_array_equal(full.positions,half.positions);np.testing.assert_array_equal(gjf_onsite(half),full.velocities)
        self.assertFalse(np.array_equal(a[-1].velocities,b[-1].velocities))

    def test_closed_cold_full_and_half_velocity_and_coordinates(self):
        model=GJFIntegrator(0.,.03,71);frames=self.frames(model,dt=.004,steps=12);a,b,c=coefficients(1,.004,.03);q=sqrt(c/b)
        for n,frame in enumerate(frames):
            np.testing.assert_allclose(gjf_onsite(frame),frames[0].velocities*a**n,rtol=0,atol=1e-15);np.testing.assert_allclose(frame.positions,frames[0].positions+.004*q*(1+a)*(1-a**n)/(2*(1-a))*frames[0].velocities,rtol=0,atol=6e-15)
            if n:np.testing.assert_allclose(frame.velocities,frames[0].velocities*sqrt(b)*a**(n-1),rtol=0,atol=1e-15)

    def test_tiny_step_coefficients_retain_inertial_motion(self):
        for method in (1,2,3,4,5,6,8):
            frames=self.frames(GJFIntegrator(0.,1.,71,method=method,velocity='vfull'),positions=((0.,)*3,)*3,dt=1e-20,steps=1);np.testing.assert_allclose(frames[-1].positions,frames[0].velocities*1e-20,rtol=2e-15,atol=0);np.testing.assert_array_equal(frames[-1].velocities,frames[0].velocities)

    def test_method_seven_timestep_and_method_three_domain_guards(self):
        with self.assertRaises(ValueError):self.frames(GJFIntegrator(.1,.03,71,method=7,c2=.7),steps=1)
        with self.assertRaises(ValueError):self.frames(GJFIntegrator(.1,.03,71,method=3),dt=.06,steps=1)

    def test_destination_step_temperature(self):
        model=GJFIntegrator(.1,.03,71,final_temperature=.3,ramp_steps=10);a=self.frames(model,steps=1);b=self.frames(GJFIntegrator(.12,.03,71),steps=1);np.testing.assert_allclose(a[-1].velocities,b[-1].velocities,rtol=0,atol=1e-16)

    def test_group_empty_target_owner_guards_and_odd_gaussian_cache(self):
        model=GJFIntegrator(.1,.03,71,particles=(0,));frames=self.frames(model);np.testing.assert_array_equal(frames[-1].positions[1:],frames[0].positions[1:]);np.testing.assert_array_equal(frames[-1].velocities[1:],frames[0].velocities[1:]);self.assertIsNotNone(json.loads(frames[-1].integrator_state)['rng'][2]);empty=self.frames(replace(model,temperature='1/0',particles=()),dt=1e308,steps=1);np.testing.assert_array_equal(empty[-1].positions,empty[0].positions)
        with self.assertRaises(ValueError):self.frames(replace(model,particles=(3,)),steps=0)

    def test_exact_checkpoint_keeps_internal_velocity_force_cache_and_generator(self):
        from matterweave import SelfPropulsion
        from matterweave.checkpoint import save_checkpoint,restart
        for choice in ('vhalf','vfull'):
            frames=self.frames(GJFIntegrator(.1,.03,71,velocity=choice),potentials=[SelfPropulsion(.01,mode='velocity')])
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=True))
                for a,b in zip(tail,frames[3:]):
                    for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                corrupt=json.loads(frames[3].integrator_state);corrupt['owners']=2
                with self.assertRaises(ValueError):builtin_from_phase(frames[-1].settings.integrator_name,corrupt)
                with self.assertRaises(ValueError):self.frames(GJFIntegrator(.1,.03,71,velocity=choice),positions=((1.,2.,3.),(3.,2.,1.)),velocities=((.1,.2,.3),)*2,masses=(1.,2.),steps=0,_integrator_state=frames[3].integrator_state)

    def test_deleted_protocol_carries_velocity_convention_across_boundary(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for before,after in (('vhalf','vfull'),('vfull','vhalf')):
            model=GJFIntegrator('.1+.002*s',.03,71,velocity=before)
            with TemporaryDirectory() as tmp:
                initial=self.frames(model,steps=0)[0];path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=initial.positions.tolist(),velocities=initial.velocities.tolist(),masses=(1.,2.,3.),box=(8.,)*3,potentials=[],integrator=model.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=replace(model,velocity=after,method=5).to_dict())])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True))
                for index in (3,5,6,8):
                    saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[index]);tail=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[index:]))
                    for expected,actual in zip(frames[index:],tail):np.testing.assert_array_equal(expected.positions,actual.positions);np.testing.assert_array_equal(expected.velocities,actual.velocities);self.assertEqual(expected.integrator_state,actual.integrator_state)
                self.assertEqual(json.loads(frames[-1].integrator_state)['steps'],12)

    def test_geometry_and_second_bath_guards(self):
        from matterweave import NoseHoover,Langevin,Rattle
        for options in (dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,31)),dict(constraints=Rattle([(0,1,2.)])),dict(radii=(.4,.5,.6)),dict(semiaxes=((.3,)*3,)*3)):
            with self.assertRaises(ValueError):self.frames(GJFIntegrator(.1,.03,71),**options)

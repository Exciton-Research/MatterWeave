#!/usr/bin/env python3
"""Gaussian isokinetic flow, captured energy and deterministic continuation."""

from dataclasses import replace
from fractions import Fraction
import json
from math import cosh,sinh,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import IsokineticIntegrator,isokinetic_target,Cell,UniformField
from matterweave.registered_integrators import builtin_from_spec,builtin_from_phase

try:
    import numpy as np
except ImportError:
    np=None


class IsokineticSettings(TestCase):
    def test_parameters_factories_and_global_group_scope(self):
        from matterweave import __all__
        self.assertIn('IsokineticIntegrator',__all__);self.assertIn('isokinetic_target',__all__);model=IsokineticIntegrator();self.assertEqual(builtin_from_spec(model.to_dict()),model);self.assertEqual(builtin_from_phase(model.name,json.loads(model._initial_json)),model);self.assertEqual(replace(model,max_atoms=12).max_atoms,12)
        for options in (dict(max_atoms=0),dict(max_atoms=True)):
            with self.assertRaises(ValueError):IsokineticIntegrator(**options)
        with self.assertRaises(ValueError):builtin_from_spec(dict(style='isokinetic',particles=(0,)))

    def test_phase_validation_and_uninitialized_target_guard(self):
        model=IsokineticIntegrator()
        for key,value in (('half',1),('half',True),('steps',-1),('owners',True),('target',[1,0]),('target',[1,1]),('target',[True,1]),('target',[-1,1])):
            state=json.loads(model._initial_json);state[key]=value
            with self.assertRaises(ValueError):builtin_from_phase(model.name,state)
        with self.assertRaises(ValueError):isokinetic_target(object())


@skipUnless(np is not None,'requires arrays extra')
class IsokineticMotion(TestCase):
    def frames(self,control=None,**kwargs):
        from matterweave.array_md import periodic_md
        options=dict(masses=(1.,2.,3.),integrator=control or IsokineticIntegrator(),steps=7,dt=.001,pressure=True);options.update(kwargs);positions=options.pop('positions',((1.,2.,3.),(3.,2.,1.),(2.,3.,1.)));velocities=options.pop('velocities',((.1,-.2,.3),(-.2,.1,.4),(.1,.2,-.3)));return list(periodic_md(positions,velocities,Cell((8.,)*3),**options))

    def test_coupled_literal_minary_flow_and_global_kinetic_shell(self):
        dt=.02;force=np.asarray((.03,-.02,.01));mass=np.asarray((1.,2.,3.))[:,None];frames=self.frames(potentials=[UniformField(force=force)],steps=1,dt=dt);v=frames[0].velocities.copy();x=frames[0].positions.copy();target=float(np.sum(mass*v*v)/2)
        for half in range(2):
            a=float(np.sum(force*v))/(2*target);b=float(np.sum(np.ones_like(v)*force*force/mass))/(2*target);rate=sqrt(b);s=a/b*(cosh(dt*rate/2)-1)+sinh(dt*rate/2)/rate;den=a/rate*sinh(dt*rate/2)+cosh(dt*rate/2);v=(v+force/mass*s)/den
            if not half:x+=dt*v
        np.testing.assert_allclose(frames[-1].positions,x,rtol=0,atol=3e-15);np.testing.assert_allclose(frames[-1].velocities,v,rtol=0,atol=2e-15);self.assertAlmostEqual(frames[-1].kinetic_energy,target,places=14)

    def test_free_motion_and_force_parallel_to_global_velocity(self):
        for force in ((0.,)*3,(.1,.2,.3),(-.1,-.2,-.3)):
            frames=self.frames(masses=(2.,),positions=((1.,2.,3.),),velocities=((.1,.2,.3),),dt=.01,steps=12,potentials=[UniformField(force=force)])
            for n,frame in enumerate(frames):np.testing.assert_array_equal(frame.velocities,frames[0].velocities);np.testing.assert_allclose(frame.positions,frames[0].positions+n*.01*frames[0].velocities,rtol=0,atol=6e-15)

    def test_force_free_spring_start_remains_finite_and_ke_constant(self):
        from matterweave import ParticleSprings,State
        reference=State((0,1,2),(1.,2.,3.),((1.,2.,3.),(3.,2.,1.),(2.,3.,1.)),((0.,)*3,)*3);frames=self.frames(potentials=[ParticleSprings.from_state(reference,stiffness=.7)],steps=24,dt=.01)
        for frame in frames:self.assertTrue(np.isfinite(frame.positions).all());self.assertAlmostEqual(frame.kinetic_energy,isokinetic_target(frame),places=14)

    def test_force_flow_turns_toward_field_and_conserves_kinetic_energy(self):
        frames=self.frames(masses=(2.,),positions=((1.,2.,3.),),velocities=((.3,0.,0.),),dt=.1,steps=12,potentials=[UniformField(force=(0.,.3,0.))]);self.assertGreater(frames[-1].velocities[0,1],0.);self.assertLess(frames[-1].velocities[0,0],.3)
        for frame in frames:self.assertAlmostEqual(frame.kinetic_energy,.09,places=14)

    def test_exact_initial_energy_ratio_and_checkpoint_at_step_zero(self):
        from matterweave.checkpoint import save_checkpoint,restart
        frames=self.frames();phase=json.loads(frames[0].integrator_state);target=sum((Fraction(m)*sum((Fraction(float(v))**2 for v in row),Fraction(0))/2 for m,row in zip((1.,2.,3.),frames[0].velocities)),Fraction(0));self.assertEqual(Fraction(*phase['target']),target)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'initial.npz';save_checkpoint(path,frames[0]);tail=list(restart(path,steps=7,pressure=True))
            for a,b in zip(tail,frames):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.integrator_state,b.integrator_state)

    def test_force_and_velocity_products_survive_large_and_small_scales(self):
        large=self.frames(masses=(1e-300,),positions=((0.,)*3,),velocities=((1e300,0.,0.),),dt=1e-300,steps=1,potentials=[UniformField(force=(0.,1.,0.))]);self.assertAlmostEqual(large[-1].positions[0,0],1.);self.assertAlmostEqual(large[-1].velocities[0,1],1.);self.assertTrue(np.isfinite(large[-1].velocities).all());tiny=self.frames(masses=(1.,),positions=((0.,)*3,),velocities=((.3,0.,0.),),dt=.01,steps=1,potentials=[UniformField(force=(0.,1e-200,0.))]);self.assertGreater(tiny[-1].velocities[0,1],0.);self.assertAlmostEqual(tiny[-1].velocities[0,1]/1e-202,1.,places=14)

    def test_reject_zero_initial_energy_and_external_change_of_shell(self):
        with self.assertRaises(ValueError):self.frames(velocities=((0.,)*3,)*3,steps=0)
        from matterweave import HeatDrive
        with self.assertRaises(ValueError):self.frames(potentials=[HeatDrive(.01)],steps=3)

    def test_bounded_large_forcing_interval(self):
        with self.assertRaises(ValueError):self.frames(masses=(1.,),positions=((0.,)*3,),velocities=((.3,0.,0.),),dt=1000.,steps=1,potentials=[UniformField(force=(0.,1.,0.))])

    def test_complete_checkpoint_preserves_shell_and_velocity_dependent_force_phase(self):
        from matterweave import SelfPropulsion
        from matterweave.checkpoint import save_checkpoint,restart
        frames=self.frames(potentials=[SelfPropulsion(.01,mode='velocity')])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=True))
            for a,b in zip(tail,frames[3:]):
                for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.kinetic_energy,b.kinetic_energy)
        with self.assertRaises(ValueError):self.frames(masses=(1.,2.),positions=((1.,2.,3.),(3.,2.,1.)),velocities=((.1,.2,.3),)*2,steps=0,_integrator_state=frames[3].integrator_state)

    def test_deleted_protocol_carries_original_shell_across_timestep_change(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        model=IsokineticIntegrator()
        with TemporaryDirectory() as tmp:
            initial=self.frames(steps=0)[0];path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=initial.positions.tolist(),velocities=initial.velocities.tolist(),masses=(1.,2.,3.),box=(8.,)*3,potentials=[],integrator=model.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));target=json.loads(frames[0].integrator_state)['target']
            for frame in frames:self.assertEqual(json.loads(frame.integrator_state)['target'],target)
            for index in (3,5,6,8):
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[index]);tail=list(restart(path,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[index:]))
                for a,b in zip(tail,frames[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.integrator_state,b.integrator_state)

    def test_geometry_ensemble_and_resource_guards(self):
        from matterweave import NoseHoover,Langevin,Rattle
        for options in (dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,31)),dict(constraints=Rattle([(0,1,2.)])),dict(radii=(.4,.5,.6)),dict(semiaxes=((.3,)*3,)*3)):
            with self.assertRaises(ValueError):self.frames(**options)
        with self.assertRaises(ValueError):self.frames(IsokineticIntegrator(max_atoms=2),steps=0)

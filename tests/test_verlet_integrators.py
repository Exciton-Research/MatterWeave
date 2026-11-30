#!/usr/bin/env python3
"""Force-free drift, limited Verlet, event counts and deterministic restart."""

from dataclasses import replace
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ForceFreeIntegrator,DisplacementLimitedIntegrator,displacement_limit_events,Cell,UniformField
from matterweave.registered_integrators import builtin_from_spec,builtin_from_phase

try:
    import numpy as np
except ImportError:
    np=None


class VerletSettings(TestCase):
    def test_parameters_factories_replacement_and_frozen_selections(self):
        from matterweave import __all__
        for name in ('ForceFreeIntegrator','DisplacementLimitedIntegrator','displacement_limit_events'):self.assertIn(name,__all__)
        for factory in (ForceFreeIntegrator,lambda **kw:DisplacementLimitedIntegrator(.1,**kw)):
            rows=[0,2];model=factory(particles=rows);rows[0]=1;self.assertEqual(model.particles,(0,2));self.assertEqual(builtin_from_spec(model.to_dict()),model);self.assertEqual(builtin_from_phase(model.name,json.loads(model._initial_json)),model);self.assertEqual(replace(model,max_atoms=3).max_atoms,3)
        self.assertEqual(replace(DisplacementLimitedIntegrator(.1),max_displacement=.2).max_displacement,.2)
        for value in (-1.,True,float('inf')):
            with self.assertRaises(ValueError):DisplacementLimitedIntegrator(value)
        for options in (dict(particles=(0,0)),dict(max_atoms=0)):
            with self.assertRaises(ValueError):ForceFreeIntegrator(**options)

    def test_phase_validation_and_event_diagnostic_guard(self):
        for model in (ForceFreeIntegrator(),DisplacementLimitedIntegrator(.1)):
            for key,value in (('half',1),('half',True),('steps',-1),('events',1),('owners',True),('events',True)):
                state=json.loads(model._initial_json);state[key]=value
                with self.assertRaises(ValueError):builtin_from_phase(model.name,state)
        with self.assertRaises(ValueError):displacement_limit_events(object())


@skipUnless(np is not None,'requires arrays extra')
class VerletMotion(TestCase):
    def frames(self,model,**kwargs):
        from matterweave.array_md import periodic_md
        options=dict(masses=(1.,2.,3.),integrator=model,steps=7,dt=.001,pressure=True);options.update(kwargs);positions=options.pop('positions',((1.,2.,3.),(3.,2.,1.),(2.,3.,1.)));velocities=options.pop('velocities',((.1,-.2,.3),(-.2,.1,.4),(.1,.2,-.3)));return list(periodic_md(positions,velocities,Cell((8.,)*3),**options))

    def test_force_free_motion_retains_actual_force_energy_and_velocity(self):
        frames=self.frames(ForceFreeIntegrator(),potentials=[UniformField(force=(1.,2.,3.))],steps=12,dt=.01)
        for n,frame in enumerate(frames):np.testing.assert_array_equal(frame.velocities,frames[0].velocities);np.testing.assert_allclose(frame.positions,frames[0].positions+n*.01*frame.velocities,rtol=0,atol=5e-15);np.testing.assert_array_equal(frame.forces,np.asarray(((1.,2.,3.),)*3));self.assertIsNone(frame.extended_energy)
        self.assertNotEqual(frames[-1].potential_energy,frames[0].potential_energy)
        with self.assertRaises(ValueError):displacement_limit_events(frames[-1])

    def test_force_free_has_no_force_over_mass_intermediate(self):
        frames=self.frames(ForceFreeIntegrator(),masses=(1e-300,),positions=((0.,)*3,),velocities=((1e300,0.,0.),),dt=1e-300,steps=1,potentials=[UniformField(force=(0.,1e300,0.))]);self.assertEqual(frames[-1].positions[0,0],1.);np.testing.assert_array_equal(frames[-1].velocities,frames[0].velocities)

    def test_limited_literal_two_kicks_and_drift(self):
        dt=.01;maximum=.002;force=np.asarray((10.,-20.,30.));masses=np.asarray((1.,2.,3.))[:,None];frames=self.frames(DisplacementLimitedIntegrator(maximum),potentials=[UniformField(force=force)],steps=1,dt=dt);velocity=frames[0].velocities.copy();position=frames[0].positions.copy();events=0
        for half in range(2):
            velocity+=dt*force/(2*masses)
            for i in range(3):
                speed=sqrt(float(np.dot(velocity[i],velocity[i])))
                if speed>maximum/dt:velocity[i]*=maximum/(dt*speed);events+=1
            if not half:position+=dt*velocity
        np.testing.assert_allclose(frames[-1].velocities,velocity,rtol=0,atol=3e-16);np.testing.assert_allclose(frames[-1].positions,position,rtol=0,atol=1e-15);self.assertEqual(displacement_limit_events(frames[-1]),events)

    def test_unused_limit_matches_standard_verlet_physical_motion(self):
        from matterweave.array_md import periodic_md
        force=UniformField(force=(.03,-.02,.01));frames=self.frames(DisplacementLimitedIntegrator(10.),potentials=[force]);ordinary=list(periodic_md(frames[0].positions,frames[0].velocities,Cell((8.,)*3),masses=(1.,2.,3.),potentials=[force],dt=.001,steps=7,pressure=True))
        for a,b in zip(frames,ordinary):np.testing.assert_allclose(a.positions,b.positions,rtol=0,atol=4e-15);np.testing.assert_allclose(a.velocities,b.velocities,rtol=0,atol=2e-15);self.assertEqual(displacement_limit_events(a),0)

    def test_each_saturated_force_kick_counts_and_bounds_displacement(self):
        frames=self.frames(DisplacementLimitedIntegrator(.5),masses=(1.,),positions=((0.,)*3,),velocities=((0.,)*3,),dt=.1,steps=8,potentials=[UniformField(force=(1000.,0.,0.))])
        for n,frame in enumerate(frames):self.assertEqual(displacement_limit_events(frame),2*n);self.assertAlmostEqual(frame.positions[0,0],.5*n,places=14)
        self.assertEqual(frames[-1].velocities[0,0],5.)

    def test_zero_limit_stops_motion_and_counts_nonzero_kicks(self):
        frames=self.frames(DisplacementLimitedIntegrator(0.),potentials=[UniformField(force=(1.,2.,3.))])
        for n,frame in enumerate(frames):np.testing.assert_array_equal(frame.positions,frames[0].positions);self.assertEqual(displacement_limit_events(frame),6*n)
        np.testing.assert_array_equal(frames[-1].velocities,0.)

    def test_large_kick_clips_before_overflow_and_keeps_physical_force(self):
        frames=self.frames(DisplacementLimitedIntegrator(.1),masses=(1e-308,),positions=((0.,)*3,),velocities=((0.,)*3,),dt=1.,steps=1,potentials=[UniformField(force=(1e308,0.,0.))]);self.assertEqual(frames[-1].velocities[0,0],.1);self.assertEqual(frames[-1].positions[0,0],.1);self.assertEqual(displacement_limit_events(frames[-1]),2);self.assertEqual(frames[-1].forces[0,0],1e308)

    def test_group_and_empty_selection_apply_to_all_integration_substeps(self):
        for model in (ForceFreeIntegrator(particles=(0,)),DisplacementLimitedIntegrator(.0001,particles=(0,))):
            frames=self.frames(model,potentials=[UniformField(force=(1.,2.,3.))]);np.testing.assert_array_equal(frames[-1].positions[1:],frames[0].positions[1:]);np.testing.assert_array_equal(frames[-1].velocities[1:],frames[0].velocities[1:]);empty=self.frames(replace(model,particles=()),steps=1,dt=1e308);np.testing.assert_array_equal(empty[-1].positions,empty[0].positions);np.testing.assert_array_equal(empty[-1].velocities,empty[0].velocities)
            with self.assertRaises(ValueError):self.frames(replace(model,particles=(3,)),steps=0)

    def test_complete_checkpoint_event_count_force_cache_and_owner_guard(self):
        from matterweave import SelfPropulsion
        from matterweave.checkpoint import save_checkpoint,restart
        for model in (ForceFreeIntegrator(),DisplacementLimitedIntegrator(.0001)):
            frames=self.frames(model,potentials=[SelfPropulsion(.01,mode='velocity')])
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=True))
                for a,b in zip(tail,frames[3:]):
                    for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.kinetic_energy,b.kinetic_energy)
            with self.assertRaises(ValueError):self.frames(model,masses=(1.,2.),positions=((1.,2.,3.),(3.,2.,1.)),velocities=((.1,.2,.3),)*2,steps=0,_integrator_state=frames[3].integrator_state)

    def test_deleted_protocol_carries_event_history_across_limit_and_dt_change(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        model=DisplacementLimitedIntegrator(.0001)
        with TemporaryDirectory() as tmp:
            initial=self.frames(model,steps=0)[0];path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=initial.positions.tolist(),velocities=initial.velocities.tolist(),masses=(1.,2.,3.),box=(8.,)*3,potentials=[dict(style='uniform_field',force=(1.,2.,3.))],integrator=model.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=replace(model,max_displacement=.0002).to_dict())])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));self.assertEqual(json.loads(frames[-1].integrator_state)['steps'],12);self.assertGreater(displacement_limit_events(frames[-1]),displacement_limit_events(frames[5]))
            for index in (3,5,6,8):
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[index]);tail=list(restart(path,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[index:]))
                for a,b in zip(tail,frames[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.integrator_state,b.integrator_state)

    def test_geometry_ensemble_and_constraint_guards(self):
        from matterweave import NoseHoover,Langevin,Rattle
        for model in (ForceFreeIntegrator(),DisplacementLimitedIntegrator(.1)):
            for options in (dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,31)),dict(constraints=Rattle([(0,1,2.)])),dict(radii=(.4,.5,.6)),dict(semiaxes=((.3,)*3,)*3)):
                with self.assertRaises(ValueError):self.frames(model,**options)

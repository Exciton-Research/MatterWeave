#!/usr/bin/env python3
"""Force-biased MC proposals, mass scaling, geometric projections and restart."""

from dataclasses import replace
import json
from math import expm1,sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import TFMCIntegrator,tfmc_attempts,Cell,UniformField
from matterweave.registered_integrators import builtin_from_spec,builtin_from_phase

try:
    import numpy as np
except ImportError:
    np=None


class TFMCSettings(TestCase):
    def test_parameters_factories_replacement_and_guards(self):
        from matterweave import __all__
        self.assertIn('TFMCIntegrator',__all__);self.assertIn('tfmc_attempts',__all__);model=TFMCIntegrator(.1,.2,71);self.assertEqual(builtin_from_spec(model.to_dict()),model);self.assertEqual(builtin_from_phase(model.name,json.loads(model._initial_json)),model);self.assertEqual(replace(model,delta=.2).delta,.2)
        for options in (dict(delta=0.),dict(temperature=0.),dict(seed=True),dict(com_axes=(1,0,0)),dict(remove_rotation=1),dict(eigen_tolerance=1.),dict(max_trials=0),dict(particles=(0,0))):
            args=dict(delta=.1,temperature=.2,seed=71);args.update(options)
            with self.assertRaises(ValueError):TFMCIntegrator(**args)

    def test_phase_validation_and_proposal_diagnostic_guard(self):
        model=TFMCIntegrator(.1,.2,71)
        for key,value in (('half',1),('half',True),('steps',-1),('attempts',1),('attempts',True),('owners',True),('rng',[])):
            state=json.loads(model._initial_json);state[key]=value
            with self.assertRaises(ValueError):builtin_from_phase(model.name,state)
        with self.assertRaises(ValueError):tfmc_attempts(object())

    def test_retained_seed_carries_stream_changed_seed_resets(self):
        model=TFMCIntegrator(.1,.2,71);other=replace(model,delta=.2,com_axes=(True,True,True));state=json.loads(model._initial_json);continued=json.loads(other.continue_state(json.dumps(state)));self.assertEqual(continued['rng'],state['rng']);self.assertEqual(continued['parameters'],other.to_dict());reset=replace(other,seed=72);self.assertEqual(reset.continue_state(json.dumps(state)),reset._initial_json)


@skipUnless(np is not None,'requires arrays extra')
class TFMCMotion(TestCase):
    def frames(self,model=None,**kwargs):
        from matterweave.array_md import periodic_md
        options=dict(masses=(1.,2.,3.),integrator=model or TFMCIntegrator(.1,.2,71),steps=7,dt=.001,pressure=True);options.update(kwargs);positions=options.pop('positions',((1.,2.,3.),(3.,2.,1.),(2.,3.,1.)));velocities=options.pop('velocities',((.1,-.2,.3),(-.2,.1,.4),(.1,.2,-.3)));return list(periodic_md(positions,velocities,Cell((8.,)*3),**options))

    def test_literal_rejection_density_and_fourth_root_mass_scaling(self):
        masses=(1.,16.,81.);force=np.asarray((.03,-.02,.01));model=TFMCIntegrator(.1,.2,71);frames=self.frames(model,masses=masses,potentials=[UniformField(force=force)],steps=1);rng=Random(71);wanted=frames[0].positions.copy();attempts=0
        for i,mass in enumerate(masses):
            bound=.1*(1/mass)**.25
            for axis in range(3):
                gamma=force[axis]*bound/(2*.2)
                while True:
                    xi=2*rng.random()-1;u=rng.random();attempts+=1
                    probability=expm1(2*gamma*(1+xi))/expm1(2*gamma) if xi<0 else expm1(-2*gamma*(1-xi))/expm1(-2*gamma)
                    if probability>=u:break
                wanted[i,axis]+=bound*xi
        np.testing.assert_allclose(frames[-1].positions,wanted,rtol=0,atol=1e-15);self.assertEqual(tfmc_attempts(frames[-1]),attempts);np.testing.assert_array_equal(frames[-1].velocities,frames[0].velocities);np.testing.assert_array_equal(frames[-1].forces,np.asarray((force,)*3));self.assertIsNone(frames[-1].extended_energy)

    def test_zero_force_has_triangular_not_uniform_displacement(self):
        model=TFMCIntegrator(.1,.2,71);frames=self.frames(model,steps=1);rng=Random(71);wanted=frames[0].positions.copy();attempts=0
        for i,mass in enumerate((1.,2.,3.)):
            bound=.1*(1/mass)**.25
            for axis in range(3):
                while True:
                    xi=2*rng.random()-1;u=rng.random();attempts+=1
                    if 1-abs(xi)>=u:break
                wanted[i,axis]+=bound*xi
        np.testing.assert_allclose(frames[-1].positions,wanted,rtol=0,atol=1e-15);self.assertEqual(tfmc_attempts(frames[-1]),attempts)

    def test_timestep_and_stored_velocities_do_not_set_mc_motion(self):
        a=self.frames(dt=.001);b=self.frames(dt=.2,velocities=((0.,)*3,)*3)
        for x,y in zip(a,b):np.testing.assert_array_equal(x.positions,y.positions);self.assertEqual(x.integrator_state,y.integrator_state)
        self.assertNotEqual(a[-1].kinetic_energy,b[-1].kinetic_energy)

    def test_selected_mass_minimum_and_empty_group(self):
        model=TFMCIntegrator(.1,.2,71,particles=(1,2));frames=self.frames(model,masses=(1.,16.,81.),steps=1);equivalent=self.frames(TFMCIntegrator(.1,.2,71),masses=(16.,81.),positions=frames[0].positions[1:],velocities=frames[0].velocities[1:],steps=1);np.testing.assert_array_equal(frames[-1].positions[1:],equivalent[-1].positions);np.testing.assert_array_equal(frames[-1].positions[0],frames[0].positions[0]);empty=self.frames(replace(model,particles=()),steps=1,dt=1e308);np.testing.assert_array_equal(empty[-1].positions,empty[0].positions);self.assertEqual(tfmc_attempts(empty[-1]),0)
        with self.assertRaises(ValueError):self.frames(replace(model,particles=(3,)),steps=0)

    def test_com_correction_is_mass_weighted_and_axis_selected(self):
        model=TFMCIntegrator(.1,.2,71,com_axes=(True,False,True));frames=self.frames(model,steps=1);before=np.sum(np.asarray((1.,2.,3.))[:,None]*frames[0].positions,axis=0)/6;after=np.sum(np.asarray((1.,2.,3.))[:,None]*frames[-1].positions,axis=0)/6;np.testing.assert_allclose(after[[0,2]],before[[0,2]],rtol=0,atol=1e-15);ordinary=self.frames(replace(model,com_axes=(False,False,False)),steps=1);np.testing.assert_array_equal(frames[-1].positions[:,1],ordinary[-1].positions[:,1]);self.assertEqual(tfmc_attempts(frames[-1]),tfmc_attempts(ordinary[-1]))

    def test_rotation_uses_post_move_inertia_and_original_displacements(self):
        model=TFMCIntegrator(.1,.2,71);raw=self.frames(model,steps=1);rotated=self.frames(replace(model,remove_rotation=True),steps=1);mass=np.asarray((1.,2.,3.));trial=raw[-1].positions;center=np.sum(mass[:,None]*trial,axis=0)/sum(mass);arms=trial-center;displacement=trial-raw[0].positions;momentum=np.sum(mass[:,None]*np.cross(arms,displacement),axis=0);inertia=sum(m*(np.dot(r,r)*np.eye(3)-np.outer(r,r)) for m,r in zip(mass,arms));omega=np.linalg.solve(inertia,momentum);wanted=trial-np.cross(omega,arms);np.testing.assert_allclose(rotated[-1].positions,wanted,rtol=0,atol=3e-15)
        single=self.frames(TFMCIntegrator(.1,.2,71,remove_rotation=True,com_axes=(True,True,True)),masses=(1.,),positions=((1.,2.,3.),),velocities=((0.,)*3,),steps=2);np.testing.assert_allclose(single[-1].positions,single[0].positions,rtol=0,atol=1e-15)

    def test_extreme_force_bias_stays_finite_and_tiny_bias_has_zero_limit(self):
        positive=self.frames(TFMCIntegrator(.1,1e-308,71),positions=((0.,)*3,)*3,velocities=((0.,)*3,)*3,potentials=[UniformField(force=(1e308,)*3)],steps=1);self.assertTrue(np.all(positive[-1].positions>0.));self.assertTrue(np.isfinite(positive[-1].positions).all());tiny=self.frames(potentials=[UniformField(force=(1e-300,)*3)],steps=1);zero=self.frames(steps=1);np.testing.assert_array_equal(tiny[-1].positions,zero[-1].positions)

    def test_fourth_root_avoids_underflow_of_mass_ratio(self):
        frames=self.frames(TFMCIntegrator(.1,.2,71),masses=(1e-300,1e300),positions=((0.,)*3,)*2,velocities=((0.,)*3,)*2,steps=1);self.assertTrue(np.any(frames[-1].positions[1]));self.assertLess(float(np.max(abs(frames[-1].positions[1]))),1e-150)

    def test_proposal_limit_raises_before_returning_partial_move(self):
        with self.assertRaises(ValueError):self.frames(TFMCIntegrator(.1,.2,71,max_trials=1),steps=1)

    def test_complete_rng_attempt_force_cache_checkpoint_and_owner_guard(self):
        from matterweave import SelfPropulsion
        from matterweave.checkpoint import save_checkpoint,restart
        frames=self.frames(TFMCIntegrator(.1,.2,71),potentials=[SelfPropulsion(.01,mode='velocity')])
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=True))
            for a,b in zip(tail,frames[3:]):
                for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
        with self.assertRaises(ValueError):self.frames(masses=(1.,2.),positions=((1.,2.,3.),(3.,2.,1.)),velocities=((.1,.2,.3),)*2,steps=0,_integrator_state=frames[3].integrator_state)

    def test_deleted_protocol_carries_rng_across_step_size_and_projection_change(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        model=TFMCIntegrator(.1,.2,71)
        with TemporaryDirectory() as tmp:
            first=self.frames(model,steps=0)[0];path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=first.positions.tolist(),velocities=first.velocities.tolist(),masses=(1.,2.,3.),box=(8.,)*3,potentials=[],integrator=model.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.2,integrator=replace(model,delta=.05,com_axes=(True,True,True)).to_dict())])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));self.assertEqual(json.loads(frames[-1].integrator_state)['steps'],12)
            for index in (3,5,6,8):
                path=Path(tmp)/'state.npz';save_checkpoint(path,frames[index]);tail=list(restart(path,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[index:]))
                for a,b in zip(tail,frames[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.integrator_state,b.integrator_state)

    def test_md_geometry_and_charge_dynamics_guards(self):
        from matterweave import NoseHoover,Langevin,Rattle,ChargeDynamics,ChargeEquilibration
        model=TFMCIntegrator(.1,.2,71)
        for options in (dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,31)),dict(constraints=Rattle([(0,1,2.)])),dict(radii=(.4,.5,.6)),dict(semiaxes=((.3,)*3,)*3)):
            with self.assertRaises(ValueError):self.frames(model,**options)
        with self.assertRaises(ValueError):self.frames(model,potentials=[ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=3.),mass=.3)],charges=(0.,)*3,charge_velocities=(0.,)*3)

#!/usr/bin/env python3
"""Point Brownian drift, portable noise, embedded runs and continuation."""

from dataclasses import FrozenInstanceError,replace
import json
from math import sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import BrownianIntegrator,CustomIntegrator,UniformField,Cell,SelfPropulsion
from matterweave.brownian import brownian_from_spec,brownian_from_phase

try:
    import numpy as np
except ImportError:
    np=None


class BrownianSettings(TestCase):
    def test_valid_settings_portable_phase_and_frozen_inputs(self):
        model=BrownianIntegrator(.1,.3,71,distribution='gaussian',particles=(3,1));self.assertIsInstance(model,CustomIntegrator);self.assertEqual(model.particles,(1,3));self.assertEqual(brownian_from_spec(model.to_dict()),model);self.assertEqual(brownian_from_phase(model.name,json.loads(model._initial_json)),model)
        with self.assertRaises(FrozenInstanceError):model.friction=.4
        self.assertEqual(replace(model,seed=72).seed,72)
        self.assertIsNone(brownian_from_phase('unregistered-custom-name',{}))

    def test_invalid_parameters_and_random_phase(self):
        for args,options in (((-1.,1.,1),{}),((.1,0.,1),{}),((.1,1.,True),{}),((.1,1.,1),dict(distribution='bad')),((.1,1.,1),dict(axes=(1,True,False))),((.1,1.,1),dict(particles=(1,1))),((.1,1.,1),dict(max_atoms=0))):
            with self.assertRaises(ValueError):BrownianIntegrator(*args,**options)
        model=BrownianIntegrator(.1,.3,71);original=json.loads(model._initial_json)
        for change in (dict(algorithm='bad'),dict(steps=-1),dict(parameters=dict(model.to_dict(),friction=0.)),dict(rng=[3,[0],None]),dict(rng=[3,original['rng'][1],float('nan')])):
            with self.assertRaises(ValueError):brownian_from_phase(model.name,dict(original,**change))
        with self.assertRaises(ValueError):brownian_from_spec(dict(model.to_dict(),unsupported=1))

    def test_stage_rebinding_preserves_rng_or_reseeds_explicitly(self):
        first=BrownianIntegrator(.1,.3,71);phase=json.loads(first._initial_json);rng=Random(71);rng.random();phase['rng']=rng.getstate();phase['steps']=5;new=BrownianIntegrator(.2,.7,71,distribution='gaussian');continued=json.loads(new.continue_state(json.dumps(phase)));self.assertEqual(continued['rng'],json.loads(json.dumps(phase['rng'])));self.assertEqual(continued['steps'],5);self.assertEqual(continued['parameters'],new.to_dict());reset=BrownianIntegrator(.2,.7,72);self.assertEqual(reset.continue_state(json.dumps(phase)),reset._initial_json)


@skipUnless(np is not None,'requires arrays extra')
class BrownianDynamics(TestCase):
    def frames(self,integrator,**options):
        from matterweave.array_md import periodic_md
        params=dict(masses=(1.,2.),potentials=[UniformField(force=(.03,.02,.01))],integrator=integrator,dt=.001,steps=7,pressure=True);params.update(options);return list(periodic_md(((1.,2.,3.),(3.,4.,5.)),((.1,.2,.3),)*2,Cell((8.,)*3),**params))

    def test_closed_deterministic_drift_is_mass_independent(self):
        model=BrownianIntegrator(1.,.3,71,distribution='none');frames=self.frames(model);final=frames[-1];np.testing.assert_allclose(final.velocities,((.1,2/30,1/30),)*2,rtol=0,atol=2e-17);np.testing.assert_allclose(final.positions,np.asarray(((1.,2.,3.),(3.,4.,5.)))+.007*np.asarray((.1,2/30,1/30)),rtol=0,atol=4e-15);self.assertIsNone(final.extended_energy)

    def test_uniform_and_gaussian_follow_independent_random_sequence(self):
        for distribution in ('uniform','gaussian'):
            model=BrownianIntegrator(.1,.3,71,distribution=distribution);frame=self.frames(model,steps=1,potentials=[])[-1];rng=Random(71);scale=sqrt((24 if distribution=='uniform' else 2)*.1/(.3*.001));noise=np.asarray([[rng.random()-.5 if distribution=='uniform' else rng.gauss(0.,1.) for k in range(3)] for i in range(2)]);np.testing.assert_allclose(frame.velocities,scale*noise,rtol=2e-15,atol=0);np.testing.assert_allclose(frame.positions,np.asarray(((1.,2.,3.),(3.,4.,5.)))+.001*scale*noise,rtol=0,atol=9e-16)

    def test_automatic_checkpoint_reconstructs_every_distribution(self):
        from matterweave.checkpoint import save_checkpoint,restart
        for distribution in ('none','uniform','gaussian'):
            model=BrownianIntegrator(.1,.3,71,distribution=distribution);frames=self.frames(model)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=True))
                for a,b in zip(tail,frames[3:]):
                    for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                with self.assertRaises(ValueError):list(restart(path,steps=1,integrator=BrownianIntegrator(.1,.3,72,distribution=distribution)))

    def test_selection_frozen_axes_and_zero_temperature_draws(self):
        model=BrownianIntegrator(0.,.3,71,particles=(1,),axes=(True,False,True));frames=self.frames(model,steps=1);a,b=frames;np.testing.assert_array_equal(b.positions[0],a.positions[0]);np.testing.assert_array_equal(b.velocities[0],a.velocities[0]);self.assertEqual(b.positions[1,1],a.positions[1,1]);self.assertEqual(b.velocities[1,1],0.);self.assertNotEqual(json.loads(b.integrator_state)['rng'],json.loads(model._initial_json)['rng'])
        empty=self.frames(BrownianIntegrator(.1,.3,71,particles=()),steps=1);np.testing.assert_array_equal(empty[0].positions,empty[1].positions);self.assertEqual(json.loads(empty[0].integrator_state)['rng'],json.loads(empty[1].integrator_state)['rng'])
        tiny=float.fromhex('0x0.0000000000001p-1022')
        for options in (dict(particles=()),dict(axes=(False,False,False))):
            frozen=self.frames(BrownianIntegrator(1e308,tiny,71,**options),steps=1,dt=tiny,potentials=[]);np.testing.assert_array_equal(frozen[0].positions,frozen[1].positions);self.assertEqual(json.loads(frozen[0].integrator_state)['rng'],json.loads(frozen[1].integrator_state)['rng'])
        for options in (dict(particles=(2,)),dict(max_atoms=1)):
            with self.assertRaises(ValueError):self.frames(BrownianIntegrator(.1,.3,71,**options),steps=0)

    def test_force_velocity_cache_and_dynamic_charges_continue_exactly(self):
        from matterweave import ChargeDynamics,ChargeEquilibration
        from matterweave.checkpoint import save_checkpoint,restart
        cases=([UniformField(force=(.03,.02,.01)),SelfPropulsion(.01,virial_mode='position')],[ChargeDynamics(ChargeEquilibration(((1,0.,3.),),cutoff=4.),mass=.3)])
        for index,models in enumerate(cases):
            options=dict(charges=(.2,-.2))
            if index:options['charge_velocities']=(.1,-.1)
            frames=self.frames(BrownianIntegrator(.001,.3,71),potentials=models,**options)
            self.assertTrue(all(frame.extended_energy is None for frame in frames))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=True))
                for a,b in zip(tail,frames[3:]):
                    for key in ('positions','velocities','forces','charges','charge_velocities'):
                        if getattr(a,key) is not None:np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_finite_velocity_survives_tiny_displacement_and_friction(self):
        from matterweave.array_md import periodic_md
        tiny=float.fromhex('0x0.0000000000001p-1022');model=BrownianIntegrator(tiny,1e308,71,distribution='gaussian');frame=list(periodic_md(((0.,0.,0.),),((0.,0.,0.),),(8.,)*3,potentials=[],integrator=model,dt=tiny,steps=1))[-1];self.assertTrue(np.any(frame.velocities));np.testing.assert_array_equal(frame.positions,((0.,0.,0.),));self.assertTrue(np.isfinite(frame.velocities).all())
        model=BrownianIntegrator(0.,tiny,71,distribution='none');frame=list(periodic_md(((0.,0.,0.),),((0.,0.,0.),),(8.,)*3,potentials=[UniformField(force=(tiny,0.,0.))],integrator=model,dt=1e-300,steps=1))[-1];self.assertEqual(frame.velocities[0,0],1.);self.assertEqual(frame.positions[0,0],1e-300)

    def test_runfile_and_deleted_input_protocol_keep_random_phase(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.array_md import periodic_md
        first=BrownianIntegrator(.1,.3,71);second=BrownianIntegrator(.2,.7,71,distribution='gaussian');x=((1.,2.,3.),(3.,4.,5.));v=((.1,.2,.3),)*2
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=x,velocities=v,box=[8.]*3,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002,integrator=second.to_dict())])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));a=list(periodic_md(x,v,(8.,)*3,potentials=[],integrator=first,dt=.001,steps=5,pressure=True));b=list(periodic_md(a[-1].positions,a[-1].velocities,(8.,)*3,potentials=[],integrator=second,_integrator_state=second.continue_state(a[-1].integrator_state),dt=.002,steps=7,pressure=True));expected=a+b;self.assertEqual(len(expected),len(frames))
            for a,b in zip(expected,frames):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.integrator_state,b.integrator_state)
            checkpoint=Path(tmp)/'phase.npz';save_checkpoint(checkpoint,frames[7]);tail=list(restart(checkpoint,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[7:]))
            for a,b in zip(tail,frames[7:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.integrator_state,b.integrator_state)

    def test_exclusive_integrator_controls_and_corrupt_embedded_phase(self):
        from matterweave import NoseHoover,Langevin,Rattle
        from matterweave.checkpoint import save_checkpoint,restart
        model=BrownianIntegrator(.1,.3,71)
        for options in (dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,11)),dict(constraints=Rattle([(0,1,sqrt(12.))])),dict(radii=(.4,.5),angular_velocities=((0.,)*3,)*2)):
            with self.assertRaises(ValueError):self.frames(model,**options)
        frames=self.frames(model)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);archive=np.load(path,allow_pickle=False);arrays={key:archive[key] for key in archive.files};archive.close();metadata=json.loads(arrays['metadata'].item());metadata['integrator_state']['rng'][1][-1]=999;arrays['metadata']=np.asarray(json.dumps(metadata));np.savez(path,**arrays)
            with self.assertRaises(ValueError):list(restart(path,steps=1))

    def test_cli_automatic_backend_and_checkpoint_without_callbacks(self):
        import contextlib,io,sys
        from unittest.mock import patch
        from matterweave.__main__ import main
        from matterweave.checkpoint import restart
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'input.json';saved=root/'phase.npz';source.write_text(json.dumps(dict(version=1,positions=[[1.,2.,3.],[3.,4.,5.]],velocities=[[0.,0.,0.]]*2,box=[8.]*3,potentials=[],integrator=BrownianIntegrator(.1,.7,71).to_dict(),dt=.001,steps=3)))
            with patch.object(sys,'argv',['matterweave','--input',str(source),'--checkpoint',str(saved)]),contextlib.redirect_stdout(io.StringIO()):main()
            self.assertEqual(list(restart(saved,steps=2))[-1].step,5)
            with patch.object(sys,'argv',['matterweave','--input',str(source),'--backend','python']),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main()

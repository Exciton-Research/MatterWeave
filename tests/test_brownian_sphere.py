#!/usr/bin/env python3
"""Spherical director rotation, laboratory noise and portable random phase."""

from dataclasses import replace
import json
from math import atan,cos,hypot,sin,sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import BrownianSphereIntegrator,State,Cell,IntrinsicTorque,UniformField,DipoleField,evaluate
from matterweave.brownian import brownian_from_spec,brownian_from_phase

try:
    import numpy as np
except ImportError:
    np=None


def system():
    return State((0,1),(1.,2.),((1.,2.,3.),(3.,2.,3.)),((.1,.2,.3),)*2,Cell((8.,)*3),types=(1,2),semiaxes=((.4,)*3,(.3,)*3),angular_momenta=((.01,.02,.03),)*2)


def director(q):
    w,x,y,z=q;return (1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y))


class BrownianSphereSettings(TestCase):
    def test_settings_factories_and_parameter_replacement(self):
        model=BrownianSphereIntegrator(.1,.7,.3,71,director=(1e200,2e200,-3e200));self.assertEqual(brownian_from_spec(model.to_dict()),model);self.assertEqual(brownian_from_phase(model.name,json.loads(model._initial_json)),model);self.assertEqual(replace(model,seed=72).seed,72)
        for options in (dict(friction=(1.,2.,3.)),dict(rotational_friction=0),dict(director=(0.,)*3),dict(rotation_style='bad'),dict(planar_rotation=1)):
            params=dict(temperature=.1,friction=.7,rotational_friction=.3,seed=71);params.update(options)
            with self.assertRaises(ValueError):BrownianSphereIntegrator(**params)

    def test_geometry_and_phase_reject_incompatible_owners(self):
        model=BrownianSphereIntegrator(.1,.7,.3,71)
        for axes in (((.3,.4,.5),(.3,)*3),((0.,)*3,(.3,)*3)):
            with self.assertRaises(ValueError):model.validate_state(replace(system(),semiaxes=axes))
        phase=json.loads(model._initial_json);phase['algorithm']='matterweave.brownian-body-v1'
        with self.assertRaises(ValueError):brownian_from_phase('matterweave.brownian-body-v1',phase)

    def test_parallel_torque_does_not_rotate_director(self):
        state=system();model=BrownianSphereIntegrator(0.,1.,1.,71,distribution='none');current,_=model.advance(state,evaluate(state,[IntrinsicTorque((1e250,0.,0.))]),1.,model._initial_json);self.assertEqual(current.quaternions,state.quaternions)

    def test_seed_carry_and_reset_preserve_cached_gaussian(self):
        first=BrownianSphereIntegrator(.1,.7,.3,71,distribution='gaussian',particles=(0,),axes=(False,)*3);state=system();_,encoded=first.advance(state,evaluate(state,[]),.001,first._initial_json);self.assertIsNotNone(json.loads(encoded)['rng'][2]);second=BrownianSphereIntegrator(.2,.8,.4,71,distribution='uniform');self.assertEqual(json.loads(second.continue_state(encoded))['rng'],json.loads(encoded)['rng']);self.assertEqual(replace(second,seed=72).continue_state(encoded),replace(second,seed=72)._initial_json)


@skipUnless(np is not None,'requires arrays extra')
class BrownianSphereMotion(TestCase):
    def frames(self,control,state=None,**options):
        from matterweave.array_md import periodic_md
        state=system() if state is None else state;parameters=dict(masses=state.masses,types=state.types,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=[UniformField(force=(.03,.02,.01)),DipoleField((.01,.02,.03),((1,1.,0.,0.),(2,1.,0.,0.)))],integrator=control,dt=.001,steps=7,pressure=True);parameters.update(options);return list(periodic_md(state.positions,state.velocities,state.cell,**parameters))

    def test_closed_constant_axis_both_rotation_schemes(self):
        for style in ('geometric','projection'):
            control=BrownianSphereIntegrator(0.,1.,.8,71,distribution='none',rotation_style=style);dt=.01;frames=self.frames(control,potentials=[IntrinsicTorque((0.,0.,.2))],dt=dt,steps=9);angle=9*(dt*.2/.8 if style=='geometric' else atan(dt*.2/.8));wanted=(cos(angle),sin(angle),0.)
            for q in frames[-1].quaternions:np.testing.assert_allclose(director(q),wanted,rtol=0,atol=3e-15)
            np.testing.assert_array_equal(frames[-1].angular_momenta,system().angular_momenta)

    def test_literal_first_lab_noise_and_tangent_projection(self):
        for distribution in ('uniform','gaussian'):
            for style in ('geometric','projection'):
                state=replace(system(),quaternions=((sqrt(.5),0.,0.,sqrt(.5)),)*2);control=BrownianSphereIntegrator(.1,.7,.3,71,distribution=distribution,rotation_style=style);frame=self.frames(control,state,potentials=[],steps=1)[-1];rng=Random(71);draw=lambda:rng.random()-.5 if distribution=='uniform' else rng.gauss(0.,1.);factor=24 if distribution=='uniform' else 2;raw=[sqrt(factor*.1*.001/.3)*draw() for _ in range(3)];turn=np.asarray((raw[0],0.,raw[2]));length=np.linalg.norm(turn);u=np.asarray((0.,1.,0.));expected=u*np.cos(length)+np.cross(turn/length,u)*np.sin(length) if style=='geometric' else (u+np.cross(turn,u))/np.linalg.norm(u+np.cross(turn,u));velocity=[sqrt(factor*.1/(.001*.7))*draw() for _ in range(3)];np.testing.assert_allclose(director(frame.quaternions[0]),expected,rtol=0,atol=8e-16);np.testing.assert_allclose(frame.velocities[0],velocity,rtol=2e-15,atol=0)

    def test_planar_geometric_preserves_out_of_plane_director(self):
        q=(cos(.3),0.,sin(.3),0.);state=replace(system(),quaternions=(q,q));control=BrownianSphereIntegrator(.1,.7,.3,71,distribution='gaussian',planar_rotation=True);frames=self.frames(control,state,potentials=[],steps=6)
        for frame in frames:
            for rotation in frame.quaternions:self.assertAlmostEqual(director(rotation)[2],director(q)[2],places=14)

    def test_planar_projection_retains_source_transverse_deterministic_torque(self):
        geometric=BrownianSphereIntegrator(0.,1.,1.,71,distribution='none',planar_rotation=True);projection=replace(geometric,rotation_style='projection');a=self.frames(geometric,potentials=[IntrinsicTorque((0.,.2,0.))],dt=.1,steps=1)[-1];b=self.frames(projection,potentials=[IntrinsicTorque((0.,.2,0.))],dt=.1,steps=1)[-1];np.testing.assert_array_equal(a.quaternions,system().quaternions);np.testing.assert_allclose(director(b.quaternions[0]),(1/sqrt(1+.02**2),0.,-.02/sqrt(1+.02**2)),rtol=0,atol=3e-16)

    def test_all_styles_noise_modes_exact_automatic_restart(self):
        from matterweave.checkpoint import save_checkpoint,restart
        for style in ('geometric','projection'):
            for noise in ('none','uniform','gaussian'):
                control=BrownianSphereIntegrator(.1,.7,.3,71,rotation_style=style,distribution=noise,particles=(0,));frames=self.frames(control)
                with TemporaryDirectory() as tmp:
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=4,pressure=True))
                    for a,b in zip(tail,frames[3:]):
                        for field in ('positions','velocities','quaternions','angular_momenta','forces','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.integrator_state,b.integrator_state);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.kinetic_energy,b.kinetic_energy);self.assertIsNone(a.extended_energy)

    def test_unselected_points_remain_fixed_and_selected_points_rejected(self):
        state=replace(system(),semiaxes=((.4,)*3,(0.,)*3),angular_momenta=((.01,.02,.03),(0.,)*3));control=BrownianSphereIntegrator(.1,.7,.3,71,particles=(0,));frames=self.frames(control,state,potentials=[]);np.testing.assert_array_equal(frames[-1].positions[1],state.positions[1]);np.testing.assert_array_equal(frames[-1].velocities[1],state.velocities[1])
        with self.assertRaises(ValueError):self.frames(replace(control,particles=(1,)),state,steps=0)

    def test_projection_huge_angle_and_geometric_finite_range_guard(self):
        for style in ('geometric','projection'):
            control=BrownianSphereIntegrator(0.,1.,1.,71,distribution='none',rotation_style=style);frames=self.frames(control,potentials=[IntrinsicTorque((0.,0.,1e200))],dt=1.,steps=1)
            self.assertTrue(np.isfinite(frames[-1].quaternions).all())
            if style=='projection':np.testing.assert_allclose(director(frames[-1].quaternions[0]),(0.,1.,0.),rtol=0,atol=1e-15)
        with self.assertRaises(ValueError):self.frames(BrownianSphereIntegrator(0.,1.,1e-300,71,distribution='none'),potentials=[IntrinsicTorque((0.,0.,1e300))],dt=1.,steps=1)

    def test_deleted_input_protocol_carries_then_reseeds_director_phase(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        state=system();first=BrownianSphereIntegrator(.01,.7,.3,71,distribution='gaussian');second=BrownianSphereIntegrator(.02,.8,.4,71,rotation_style='projection');third=replace(second,seed=72)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,semiaxes=state.semiaxes,angular_momenta=state.angular_momenta,box=state.cell.lengths,potentials=[],integrator=first.to_dict(),dt=.001,stages=[dict(name='geometric',steps=5),dict(name='projection',steps=4,dt=.002,integrator=second.to_dict()),dict(name='reseed',steps=3,integrator=third.to_dict())])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[7]);tail=list(restart(saved,steps=None,pressure=True))
            for a,b in zip(tail,frames[7:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.quaternions,b.quaternions);self.assertEqual(a.integrator_state,b.integrator_state)
            self.assertEqual(len(tail),len(frames[7:]))

    def test_cli_automatic_backend_and_restart(self):
        import contextlib,io,sys
        from unittest.mock import patch
        from matterweave.__main__ import main
        from matterweave.checkpoint import restart
        state=system();control=BrownianSphereIntegrator(.1,.7,.3,71)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';saved=Path(tmp)/'state.npz';path.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,semiaxes=state.semiaxes,box=state.cell.lengths,potentials=[],integrator=control.to_dict(),dt=.001,steps=3)))
            with patch.object(sys,'argv',['matterweave','--input',str(path),'--checkpoint',str(saved)]),contextlib.redirect_stdout(io.StringIO()):main()
            self.assertEqual(list(restart(saved,steps=2))[-1].step,5)

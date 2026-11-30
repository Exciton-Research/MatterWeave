#!/usr/bin/env python3
"""Active forces, orientation, pressure, ranges and complete continuation."""

from dataclasses import replace
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,SelfPropulsion,evaluate,velocity_verlet,MinimizationSettings,minimize

try:
    import numpy as np
except ImportError:
    np=None


def fixture():return State((0,1),(1.,2.),((1.,2.,3.),(3.,4.,5.)),((3.,4.,0.),(0.,0.,0.)),Cell((8.,)*3),types=(1,2))


class ActiveForces(TestCase):
    def test_velocity_direction_threshold_sign_and_power(self):
        s=fixture();model=SelfPropulsion(2.);result=evaluate(s,[model],virial=True);self.assertEqual(result.forces,((1.2,1.6,0.),(0.,)*3));self.assertEqual(result.energy,0.);self.assertEqual(result.virial,(0.,)*6);self.assertEqual(model.mechanical_power(s),10.);self.assertEqual(model.total_force(s),(1.2,1.6,0.))
        self.assertEqual(evaluate(s,[SelfPropulsion(-2.)]).forces,((-1.2,-1.6,0.),(0.,)*3))
        for speed,wanted in ((0.,0.),(1e-8,0.),(1e-7,0.),(2e-7,1.)):
            current=replace(s,velocities=((speed,0.,0.),(0.,)*3));self.assertEqual(evaluate(current,[SelfPropulsion(1.)]).forces[0][0],wanted)

    def test_unnormalized_world_dipoles_selection_and_zero_moment(self):
        s=fixture();model=SelfPropulsion(.5,mode='dipole',dipoles=((1,2.,-4.,0.),(2,0.,0.,0.)));self.assertEqual(evaluate(s,[model]).forces,((1.,-2.,0.),(0.,)*3));self.assertEqual(model.virial_mode,'position')
        only=SelfPropulsion(.5,mode='dipole',dipoles=((1,2.,-4.,0.),),particles=(0,));self.assertEqual(evaluate(s,[only]).forces,((1.,-2.,0.),(0.,)*3))
        with self.assertRaises(ValueError):evaluate(s,[replace(only,particles=None)])

    def test_quaternion_direction_and_body_dipole_rotation(self):
        q=(sqrt(.5),0.,0.,sqrt(.5));s=replace(fixture(),semiaxes=((.4,.5,.6),(.3,.3,.3)),quaternions=(q,(1.,0.,0.,0.)),angular_momenta=((.1,.2,.3),(0.,)*3));model=SelfPropulsion(2.,mode='quat',direction=(3.,0.,0.));result=evaluate(s,[model]);self.assertAlmostEqual(result.forces[0][0],0.,places=14);self.assertAlmostEqual(result.forces[0][1],2.,places=14);self.assertEqual(result.forces[1],(2.,0.,0.));self.assertEqual(result.torques,((0.,)*3,)*2)
        dipole=SelfPropulsion(.5,mode='dipole',dipoles=((1,2.,0.,0.),(2,0.,-4.,0.)),dipole_frame='body');forces=evaluate(s,[dipole]).forces;self.assertAlmostEqual(forces[0][1],1.);self.assertEqual(forces[1],(0.,-2.,0.))
        from matterweave.native import potential_spec,potential_from_spec
        self.assertEqual(potential_from_spec(potential_spec(model)),model)

    def test_complete_noncentral_force_moment_and_default_modes(self):
        s=fixture();model=SelfPropulsion(1.,mode='dipole',dipoles=((1,2.,-3.,4.),(2,-1.,5.,2.)));result=evaluate(s,[model],virial=True);forces=result.forces;slots=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));wanted=tuple(sum(p[a]*f[b] for p,f in zip(s.positions,forces)) for a,b in slots);self.assertEqual(result.virial,wanted[:6]);self.assertEqual(result.virial_lower,wanted[6:]);self.assertEqual(evaluate(s,[replace(model,virial_mode='none')],virial=True).virial,(0.,)*6)

    def test_combined_direction_products_across_float_range(self):
        s=replace(fixture(),velocities=((1e308,1e308,1e308),(1e-300,0.,0.)));forces=evaluate(s,[SelfPropulsion(1.,speed_threshold=0.)]).forces
        for value in forces[0]:self.assertAlmostEqual(value,1/sqrt(3.))
        self.assertEqual(forces[1],(1.,0.,0.))
        s=replace(fixture(),semiaxes=((.4,.5,.6),)*2);model=SelfPropulsion(1e308,mode='quat',direction=(1e308,1e-308,0.));forces=evaluate(s,[model]).forces;self.assertEqual(forces[0][0],1e308);self.assertEqual(forces[0][1],1e-308)
        self.assertEqual(evaluate(s,[SelfPropulsion(1e-308,mode='dipole',dipoles=((1,1e308,0.,0.),(2,0.,0.,0.)))]).forces[0][0],1e-308*1e308)

    def test_velocity_force_cache_obeys_verlet_half_kick_phase(self):
        from matterweave import UniformField
        s=State((0,),(1.,),((1.,2.,3.),),((.1,.2,.3),));model=SelfPropulsion(.4,speed_threshold=0.);dt=.01;baseline=UniformField(force=(.03,-.02,.01));samples=list(velocity_verlet(s,[baseline,model],dt,4));x=list(s.positions[0]);v=list(s.velocities[0]);force=evaluate(s,[baseline,model]).forces[0]
        for state,result in samples[1:]:
            half=[a+dt*f/2 for a,f in zip(v,force)];x=[a+dt*b for a,b in zip(x,half)];length=sqrt(sum(a*a for a in half));force=[b+.4*a/length for a,b in zip(half,baseline.force)];v=[a+dt*f/2 for a,f in zip(half,force)]
            for actual,wanted in zip(state.positions[0],x):self.assertAlmostEqual(actual,wanted,places=15)
            for actual,wanted in zip(state.velocities[0],v):self.assertAlmostEqual(actual,wanted,places=15)
            for actual,wanted in zip(result.forces[0],force):self.assertAlmostEqual(actual,wanted,places=15)

    def test_invalid_settings_owners_body_geometry_and_minimization(self):
        for options in (dict(magnitude=True),dict(magnitude=1.,mode='unknown'),dict(magnitude=1.,direction=(1.,0.,0.)),dict(magnitude=1.,mode='quat',direction=(0.,)*3),dict(magnitude=1.,mode='dipole'),dict(magnitude=1.,mode='dipole',dipoles=((1,1.,0.,0.),)*2),dict(magnitude=1.,speed_threshold=-1.),dict(magnitude=1.,particles=(0,0)),dict(magnitude=1.,step_offset=-1),dict(magnitude=1.,virial_mode='bad')):
            with self.assertRaises(ValueError):SelfPropulsion(**options)
        for model in (SelfPropulsion(1.,particles=(99,)),SelfPropulsion(1.,mode='quat'),SelfPropulsion(1.,max_atoms=1)):
            with self.assertRaises(ValueError):evaluate(fixture(),[model])
        with self.assertRaises(ValueError):minimize(fixture(),[SelfPropulsion(1.)],MinimizationSettings())

    def test_region_clock_and_json_round_trip(self):
        from matterweave import BlockRegion,MovingRegion
        from matterweave.native import potential_spec,potential_from_spec
        from matterweave.runfile import read_run
        import json
        region=MovingRegion(BlockRegion((0.,2.,0.,8.,0.,8.)),displacement=('.1*s',0.,0.));model=SelfPropulsion(1.,region=region);self.assertEqual(potential_from_spec(potential_spec(model)),model)
        self.assertEqual(evaluate(fixture(),[model]).forces[0],(.6,.8,0.));self.assertEqual(evaluate(replace(fixture(),step=20),[model]).forces[0],(0.,)*3)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'active.json';path.write_text(json.dumps(dict(version=1,positions=fixture().positions,velocities=fixture().velocities,potentials=[potential_spec(model)])));run=read_run(path);self.assertEqual(run.potentials[0],model)


@skipUnless(np is not None,'requires arrays extra')
class ActiveArrays(TestCase):
    def test_scalar_array_and_cached_checkpoint_for_every_shape(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_projected_minimization import system
        for shape in ('point','sphere','body','mixed'):
            reference,s,spring=system(shape);model=SelfPropulsion(.01,virial_mode='position');models=[spring,model];scalar=list(velocity_verlet(s,models,.0001,5,virial=True));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=models,dt=.0001,steps=5,pressure=True))
            for (state,result),frame in zip(scalar,frames):np.testing.assert_allclose(frame.positions,state.positions,rtol=0.,atol=2e-14);np.testing.assert_allclose(frame.velocities,state.velocities,rtol=0.,atol=2e-14)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=3,pressure=True))
                for a,b in zip(tail,frames[2:]):
                    for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)

    def test_rattle_baths_preserve_geometry_and_exact_force_phase(self):
        from matterweave import Rattle,NoseHoover,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        constraint=Rattle(((0,1,1.),));model=SelfPropulsion(.01,virial_mode='position')
        for controls in ({},dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,31))):
            frames=list(periodic_md(((2.,2.,2.),(3.,2.,2.)),((.01,.02,.03),)*2,Cell((8.,)*3),masses=(1.,2.),potentials=[model],constraints=constraint,dt=.0005,steps=6,pressure=True,**controls))
            for frame in frames:self.assertAlmostEqual(float(np.linalg.norm(frame.positions[1]-frame.positions[0])),1.,places=11)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=3,pressure=True))
                for a,b in zip(tail,frames[3:]):
                    for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_body_selection_in_mixed_state_and_saved_raw_direction(self):
        from matterweave.native import potential_spec,potential_from_spec
        from tests.test_projected_minimization import system
        reference,s,spring=system('mixed');ids=tuple(pid for pid,axes in zip(s.ids,s.semiaxes) if any(axes));model=SelfPropulsion(.3,mode='quat',particles=ids,direction=(1e308,1e-308,0.));self.assertEqual(potential_from_spec(potential_spec(model)),model);forces=evaluate(s,[model]).forces
        for pid,axes,force in zip(s.ids,s.semiaxes,forces):
            if not any(axes):self.assertEqual(force,(0.,)*3)
            else:self.assertAlmostEqual(sum(f*f for f in force),.09,places=14)

    def test_non_aligned_moving_region_protocol_checkpoint(self):
        import json
        from matterweave import MovingRegion,BlockRegion
        from matterweave.native import potential_spec
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        region=MovingRegion(BlockRegion((0.,1.5,0.,8.,0.,8.)),displacement=('.1*s',0.,0.));model=SelfPropulsion(.1,region=region);s=fixture()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(model)],dt=.001,stages=[dict(name='first',steps=5),dict(name='second',steps=7,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));checkpoint=Path(tmp)/'phase.npz';save_checkpoint(checkpoint,frames[3]);tail=list(restart(checkpoint,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[3:]))
            for a,b in zip(tail,frames[3:]):
                for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

#!/usr/bin/env python3
"""CSVR conditional kinetic transition, biases and absolute random steps."""

from dataclasses import replace
from fractions import Fraction
import json
from math import exp,fsum,sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CanonicalVelocityRescale,State,Cell,UniformField,BlockRegion,MovingRegion,PlaneRegion,GroupTorqueDrive,velocity_verlet,kinetic_analysis,minimize,Rattle,NoseHoover,Langevin,AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
from matterweave.native import potential_spec,potential_from_spec
from tests.test_momentum_control import state

try:
    import numpy as np
except ImportError:
    np=None


class CanonicalRescaling(TestCase):
    def test_closed_zero_target_exponential_and_energy_removed(self):
        s=State((0,1),(1.,1.),((1.,2.,3.),(2.,3.,4.)),((.5,)*3,(-.5,)*3));p=CanonicalVelocityRescale(0.,.1,71);frames=list(velocity_verlet(s,[p],.01,30))
        for n,(current,result) in enumerate(frames):self.assertAlmostEqual(current.kinetic_energy,s.kinetic_energy*exp(-n*.1),places=14)
        r=p.response(s,.01);self.assertAlmostEqual(r.energy_removed,s.kinetic_energy*(1-exp(-.1)),places=15);self.assertEqual(potential_from_spec(potential_spec(p)),p)

    def test_literal_conditional_kinetic_law_including_fractional_dof(self):
        s=replace(state(),step=7)
        for dof in (1.,2.5,9.):
            p=CanonicalVelocityRescale(.2,.1,71,extra_dof=12-dof);r=p.response(s,.03);rng=Random('matterweave-csvr/71/7');normal=rng.gauss(0.,1.);chi=rng.gammavariate((dof-1)/2,2.) if dof>1 else 0.;c=exp(-.3);a=(1-c)*.2/2;expected=(sqrt(c*r.before.energy)+sqrt(a)*normal)**2+a*chi;self.assertAlmostEqual(r.after.energy,expected,places=14);self.assertEqual(r.gaussian,normal);self.assertEqual(r.chi_square,chi)

    def test_selected_com_bias_frozen_components_and_spin(self):
        s=replace(state(),radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);p=CanonicalVelocityRescale(.2,.1,71,axes=(1,0,1),remove_com=True,region=BlockRegion((0.,2.5,0.,8.,0.,8.)));r=p.response(s,.01);self.assertEqual(r.state.velocities[2:],s.velocities[2:]);self.assertEqual(r.state.angular_velocities,s.angular_velocities)
        for k in range(3):self.assertAlmostEqual(fsum(s.masses[i]*(r.state.velocities[i][k]-s.velocities[i][k]) for i in (0,1)),0.,places=14)
        self.assertEqual([v[1] for v in r.state.velocities],[v[1] for v in s.velocities]);self.assertEqual(r.state.step,s.step)

    def test_absolute_step_seed_changes_and_target_expression(self):
        p=CanonicalVelocityRescale('.1+.01*s',.1,71,start_step=3,step_offset=5);s=replace(state(),step=2);r=p.response(s,.01);self.assertEqual(r.target,.14);self.assertEqual(r.gaussian,Random('matterweave-csvr/71/7').gauss(0.,1.));self.assertNotEqual(replace(p,seed=72).response(s,.01).gaussian,r.gaussian);self.assertEqual(p.response(s,.01),r)

    def test_empty_degrees_and_zero_current_energy(self):
        s=state();self.assertIs(CanonicalVelocityRescale('1/0',.1,71,axes=(0,0,0)).apply(s,dt=.01),s);self.assertIs(CanonicalVelocityRescale('1/0',.1,71,particles=()).apply(s,dt=.01),s)
        with self.assertRaisesRegex(ValueError,'nonzero'):CanonicalVelocityRescale(.1,.1,71).apply(replace(s,velocities=((0.,)*3,)*4),dt=.01)

    def test_dimensional_noise_survives_underflowed_dt_over_tau(self):
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((1e-100,)*3,)*2,step=1);r=CanonicalVelocityRescale(1e200,1e200,71).response(s,1e-200);self.assertGreater(r.after.energy,0.);self.assertNotEqual(r.after.energy,r.before.energy);self.assertTrue(0.<r.factor<10.)

    def test_unrepresentable_coefficient_rejects_without_changing_state(self):
        s=State((0,1),(1e-308,)*2,((0.,)*3,)*2,((1.,)*3,)*2);before=s.velocities
        with self.assertRaisesRegex(ValueError,'canonical rescaling'):CanonicalVelocityRescale(1e308,.1,71,boltzmann=1e308).response(s,.1)
        self.assertEqual(s.velocities,before)

    def test_validation_and_dynamics_guards(self):
        for options in (dict(seed=True),dict(seed=0),dict(damping_time=0.),dict(temperature=-1.),dict(final_temperature=.2),dict(axes=(1.,0,1))):
            params=dict(temperature=.2,damping_time=.1,seed=71);params.update(options)
            with self.assertRaises(ValueError):CanonicalVelocityRescale(**params)
        p=CanonicalVelocityRescale(.2,.1,71)
        with self.assertRaises(ValueError):p.response(state(),0.)
        with self.assertRaisesRegex(ValueError,'RATTLE'):list(velocity_verlet(state(),[p],.001,1,constraints=Rattle(((4,9,1.),))))
        with self.assertRaisesRegex(ValueError,'dynamics'):minimize(state(),[p])


@skipUnless(np is not None,'requires arrays extra')
class CanonicalRescalingFrames(TestCase):
    def test_shapes_ensembles_and_velocity_dependent_cache(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[GroupTorqueDrive((.01,-.02,.03)),CanonicalVelocityRescale('.2+.001*s',.03,71,remove_com=True)];baths=({},dict(nvt=NoseHoover(.2,.3)),dict(thermostat=Langevin(.2,.3,93)),dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',))),dict(npt=IsotropicNPT(.2,.001,.3,1.)),dict(npt=AnisotropicNPT(.2,.001,.3,1.)),dict(npt=TriclinicNPT(.2,.001,.3,1.)),dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.))))
        with TemporaryDirectory() as tmp:
            for shape in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for options in baths:
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0002,steps=9,pressure=True,**shape,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=6,pressure=True))
                    for a,b in zip(after,frames[3:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_input_changed_timestep_absolute_random_steps(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();region=MovingRegion(PlaneRegion((3.,0.,0.),(-1.,0.,0.)),displacement=('.02*s',0.,0.));models=[UniformField(acceleration=(.01,0.,0.)),CanonicalVelocityRescale('.1+.002*s',.03,71,region=region,remove_com=True)]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));first=list(velocity_verlet(s,models,.001,5));second=list(velocity_verlet(first[-1][0],models,.002,7))
            for f,(x,r) in zip(frames,first+second):np.testing.assert_allclose(f.positions,x.positions,rtol=0.,atol=2e-15);np.testing.assert_allclose(f.velocities,x.velocities,rtol=0.,atol=2e-15)
            for index in (3,6,7):
                saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[index]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[index:]))
                for a,b in zip(after,frames[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

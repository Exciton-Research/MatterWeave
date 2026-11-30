#!/usr/bin/env python3
"""CSLD normalized Gaussian mixing, zero-field heating and retained biases."""

from dataclasses import replace
import json
from math import exp,fsum,sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import CSLDTemperature,State,Cell,UniformField,BlockRegion,MovingRegion,PlaneRegion,GroupTorqueDrive,velocity_verlet,kinetic_analysis,minimize,Rattle,NoseHoover,Langevin,AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
from matterweave.native import potential_spec,potential_from_spec
from tests.test_momentum_control import state

try:
    import numpy as np
except ImportError:
    np=None


class CSLDMixing(TestCase):
    def test_stationary_field_heats_to_exact_normalized_noise_energy(self):
        s=replace(state(),velocities=((0.,)*3,)*4,step=1)
        for com in (False,True):
            p=CSLDTemperature(.2,.1,71,remove_com=com);r=p.response(s,.03);self.assertAlmostEqual(r.after.energy,(1-exp(-.6))*9*.2/2,places=14);self.assertAlmostEqual(r.after.temperature,(1-exp(-.6))*.2,places=14);self.assertEqual(potential_from_spec(potential_spec(p)),p)
            if com:self.assertTrue(all(abs(v)<1e-16 for v in kinetic_analysis(r.state,remove_com=True).center_velocity))

    def test_literal_mass_metric_noise_normalization_and_bias(self):
        s=replace(state(),step=7)
        for com in (False,True):
            p=CSLDTemperature(.2,.1,71,remove_com=com);r=p.response(s,.03);rng=Random('matterweave-csld/71/7');raw=[[rng.gauss(0.,1.)/sqrt(m) for _ in range(3)] for m in s.masses];mass=fsum(s.masses);bias=[fsum(m*v[k] for m,v in zip(s.masses,raw))/mass if com else 0. for k in range(3)];old_bias=[fsum(m*v[k] for m,v in zip(s.masses,s.velocities))/mass if com else 0. for k in range(3)];thermal=[[v-b for v,b in zip(row,bias)] for row in raw];energy=.5*fsum(m*v*v for m,row in zip(s.masses,thermal) for v in row);factor=sqrt((1-exp(-.6))*9*.2/(2*energy));wanted=[[b+exp(-.3)*(old-b)+factor*new for b,old,new in zip(old_bias,velocity,noise)] for velocity,noise in zip(s.velocities,thermal)]
            for actual,expected in zip(r.state.velocities,wanted):
                for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,places=14)

    def test_zero_target_preserves_com_and_has_closed_thermal_decay(self):
        s=state();before=kinetic_analysis(s,remove_com=True);p=CSLDTemperature(0.,.1,71,remove_com=True);frames=list(velocity_verlet(s,[p],.01,20))
        for n,(current,result) in enumerate(frames):
            after=kinetic_analysis(current,remove_com=True);self.assertAlmostEqual(after.energy,before.energy*exp(-2*n*.1),places=14)
            for a,b in zip(after.center_velocity,before.center_velocity):self.assertAlmostEqual(a,b,places=14)

    def test_selected_axes_region_and_finite_spin_are_preserved(self):
        s=replace(state(),radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);p=CSLDTemperature(.2,.1,71,axes=(1,0,1),remove_com=True,region=BlockRegion((0.,2.5,0.,8.,0.,8.)));r=p.response(s,.01);self.assertEqual(r.state.velocities[2:],s.velocities[2:]);self.assertEqual(r.state.angular_velocities,s.angular_velocities)
        for k in range(3):self.assertAlmostEqual(fsum(s.masses[i]*(r.state.velocities[i][k]-s.velocities[i][k]) for i in (0,1)),0.,places=14)
        self.assertEqual([v[1] for v in r.state.velocities],[v[1] for v in s.velocities]);self.assertEqual(r.state.step,s.step)

    def test_absolute_random_step_target_and_seed(self):
        p=CSLDTemperature('.1+.01*s',.1,71,start_step=3,step_offset=5);s=replace(state(),step=2);r=p.response(s,.01);self.assertEqual(r.target,.14);self.assertEqual(r,p.response(s,.01));self.assertNotEqual(r.state.velocities,replace(p,seed=72).response(s,.01).state.velocities)

    def test_representable_carry_is_retained_when_its_square_underflows(self):
        s=State((0,1),(1e-300,)*2,((0.,)*3,)*2,((1e300,0.,0.),)*2);r=CSLDTemperature(0.,1.,71).response(s,400.);self.assertGreater(r.after.energy,0.);self.assertAlmostEqual(r.state.velocities[0][0]/(exp(-400)*1e300),1.,places=14)

    def test_subnormal_time_ratio_still_heats_a_zero_field(self):
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2);r=CSLDTemperature(1e200,1e200,71).response(s,1e-200);self.assertGreater(r.after.energy,0.);self.assertAlmostEqual(r.after.energy/3e-200,1.,places=14)

    def test_empty_degrees_validation_and_dynamics_guards(self):
        s=state();self.assertIs(CSLDTemperature('1/0',.1,71,axes=(0,0,0)).apply(s,dt=.01),s)
        for options in (dict(seed=True),dict(seed=0),dict(damping_time=0.),dict(temperature=-1.)):
            params=dict(temperature=.2,damping_time=.1,seed=71);params.update(options)
            with self.assertRaises(ValueError):CSLDTemperature(**params)
        p=CSLDTemperature(.2,.1,71)
        with self.assertRaises(ValueError):p.response(s,0.)
        with self.assertRaisesRegex(ValueError,'RATTLE'):list(velocity_verlet(s,[p],.001,1,constraints=Rattle(((4,9,1.),))))
        with self.assertRaisesRegex(ValueError,'dynamics'):minimize(s,[p])


@skipUnless(np is not None,'requires arrays extra')
class CSLDFrames(TestCase):
    def test_shapes_ensembles_and_velocity_dependent_cache(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[GroupTorqueDrive((.01,-.02,.03)),CSLDTemperature('.2+.001*s',.03,71,remove_com=True)];baths=({},dict(nvt=NoseHoover(.2,.3)),dict(thermostat=Langevin(.2,.3,93)),dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',))),dict(npt=IsotropicNPT(.2,.001,.3,1.)),dict(npt=AnisotropicNPT(.2,.001,.3,1.)),dict(npt=TriclinicNPT(.2,.001,.3,1.)),dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.))))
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
        s=state();models=[UniformField(acceleration=(.01,0.,0.)),CSLDTemperature('.1+.002*s',.03,71,remove_com=True)]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));first=list(velocity_verlet(s,models,.001,5));second=list(velocity_verlet(first[-1][0],models,.002,7))
            for f,(x,r) in zip(frames,first+second):np.testing.assert_allclose(f.positions,x.positions,rtol=0.,atol=2e-15);np.testing.assert_allclose(f.velocities,x.velocities,rtol=0.,atol=2e-15)
            saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

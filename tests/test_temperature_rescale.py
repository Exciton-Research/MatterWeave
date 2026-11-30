#!/usr/bin/env python3
"""Scheduled thermal scaling, completed-step phase and bias-preserving restart."""

from dataclasses import replace
import json
from math import fsum,nextafter,inf
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (TemperatureRescale,MomentumControl,State,Cell,UniformField,
    BlockRegion,MovingRegion,PlaneRegion,GroupTorqueDrive,velocity_verlet,evaluate,
    kinetic_analysis,minimize,Rattle,NoseHoover,Langevin,AxisNPT,IsotropicNPT,
    AnisotropicNPT,TriclinicNPT,StressNPT)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_momentum_control import state

try:
    import numpy as np
except ImportError:
    np=None


class ScheduledThermalScaling(TestCase):
    def test_fraction_window_and_thermal_energy_removed(self):
        s=state();before=kinetic_analysis(s);p=TemperatureRescale(.2,fraction=.25);r=p.response(s);wanted=.75*before.temperature+.25*.2
        self.assertTrue(r.applied);self.assertAlmostEqual(r.after.temperature,wanted,places=15);self.assertAlmostEqual(r.energy_removed,.5*before.degrees_of_freedom*(before.temperature-wanted),places=15);self.assertEqual(r.state.positions,s.positions);self.assertEqual(potential_from_spec(potential_spec(p)),p)
        for window in (nextafter(abs(before.temperature-.2),inf),100.):
            r=replace(p,window=window).response(s);self.assertFalse(r.applied);self.assertIs(r.state,s);self.assertEqual(r.energy_removed,0.)

        exact=State((0,1),(1.,1.),((0.,)*3,)*2,((.5,)*3,(-.5,)*3));self.assertIs(TemperatureRescale(.25,window=.25).apply(exact),exact)

    def test_bias_components_selected_region_and_finite_spin(self):
        s=replace(state(),radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);p=TemperatureRescale(.4,axes=(1,0,1),remove_com=True,region=BlockRegion((0.,2.5,0.,8.,0.,8.)));r=p.response(s)
        self.assertAlmostEqual(r.after.temperature,.4,places=14);self.assertEqual(r.state.velocities[2:],s.velocities[2:]);self.assertEqual(r.state.angular_velocities,s.angular_velocities);self.assertEqual(r.state.radii,s.radii)
        for k in range(3):self.assertAlmostEqual(fsum(s.masses[i]*s.velocities[i][k] for i in (0,1)),fsum(s.masses[i]*r.state.velocities[i][k] for i in (0,1)),places=14)
        self.assertEqual([v[1] for v in r.state.velocities],[v[1] for v in s.velocities])

    def test_clock_ramp_and_lazy_expression(self):
        p=TemperatureRescale(.1,final_temperature=.5,ramp_steps=4,start_step=3)
        self.assertEqual([p.target(s) for s in (0,3,5,7,20)],[.1,.1,.3,.5,.5]);formula=TemperatureRescale('a+.01*s',parameters=(('a',.1),),start_step=5);self.assertAlmostEqual(formula.target(9),.14)
        lazy=TemperatureRescale('1/(s-1)',every=3,region=MovingRegion(PlaneRegion(),displacement=('1/(s-1)',0.,0.)));s=replace(state(),step=1);self.assertIs(lazy.apply(s),s);self.assertEqual(evaluate(s,[lazy]).forces,((0.,)*3,)*4)
        empty=replace(lazy,particles=());s0=replace(s,step=3);self.assertIs(empty.apply(s0),s0)

    def test_initial_frame_final_kick_and_order(self):
        s=state();p=TemperatureRescale(.3,every=3);models=[UniformField(acceleration=(.1,.2,-.1)),p];frames=list(velocity_verlet(s,models,.01,3));self.assertEqual(frames[0][0].velocities,s.velocities);self.assertNotAlmostEqual(kinetic_analysis(frames[2][0]).temperature,.3);self.assertAlmostEqual(kinetic_analysis(frames[3][0]).temperature,.3,places=15)
        a=list(velocity_verlet(s,[MomentumControl(every=3),p],.01,3))[-1][0];b=list(velocity_verlet(s,[p,MomentumControl(every=3)],.01,3))[-1][0];self.assertAlmostEqual(kinetic_analysis(a).temperature,.3,places=15);self.assertLess(kinetic_analysis(b).temperature,.3)

    def test_zero_temperature_no_degrees_and_extreme_ratios(self):
        s=replace(state(),velocities=((0.,)*3,)*4)
        with self.assertRaisesRegex(ValueError,'nonzero'):TemperatureRescale(0.,window=100.).apply(s)
        self.assertIs(TemperatureRescale('1/0',axes=(0,0,0)).apply(s),s)
        for speed,target in ((1e-100,2e200),(1e100,2e-200)):
            s=State((0,1),(1.,1.),((0.,)*3,)*2,((speed,)*3,)*2);r=TemperatureRescale(target).response(s);self.assertAlmostEqual(r.after.temperature/target,1.,places=14)
        s=state();r=TemperatureRescale(0.).response(s);self.assertEqual(r.state.velocities,((0.,)*3,)*4)

    def test_validation_and_dynamics_guards(self):
        for options in (dict(every=0),dict(fraction=0.),dict(fraction=1.1),dict(window=-1.),dict(temperature=-.1),dict(axes=(1.,0,1)),dict(remove_com=1),dict(final_temperature=.2),dict(ramp_steps=3),dict(start_step=-1),dict(temperature='rc'),dict(temperature='s',final_temperature=.2,ramp_steps=3)):
            kw=dict(temperature=.2);kw.update(options)
            with self.assertRaises(ValueError):TemperatureRescale(**kw)
        p=TemperatureRescale(.2)
        with self.assertRaisesRegex(ValueError,'RATTLE'):list(velocity_verlet(state(),[p],.001,1,constraints=Rattle(((4,9,1.),))))
        with self.assertRaisesRegex(ValueError,'dynamics'):minimize(state(),[p])
        with self.assertRaises(ValueError):TemperatureRescale(.2,particles=(999,)).apply(state())
        with self.assertRaises(ValueError):TemperatureRescale('-.1').apply(state())


@skipUnless(np is not None,'requires arrays extra')
class ScheduledThermalFrames(TestCase):
    def test_post_rescaling_pressure_and_scalar_mass(self):
        from matterweave.array_md import periodic_md
        s=state();p=TemperatureRescale(.2);f=list(periodic_md(s.positions,s.velocities,s.cell,masses=2.,potentials=[p],dt=.001,steps=1,pressure=True))[-1]
        self.assertAlmostEqual(sum(2.*v*v for row in f.velocities for v in row)/(12.-3.),.2,places=14);self.assertEqual(f.pressure_tensor.xy,fsum(2.*v[0]*v[1] for v in f.velocities)/s.cell.volume);self.assertIsNone(f.extended_energy)

    def test_all_shapes_ensembles_and_cached_impulse_phase(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[GroupTorqueDrive((.01,-.02,.03)),TemperatureRescale('.2+.001*s',every=3,fraction=.5,remove_com=True)];baths=({},dict(nvt=NoseHoover(.2,.3)),dict(thermostat=Langevin(.2,.3,93)),dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',))),dict(npt=IsotropicNPT(.2,.001,.3,1.)),dict(npt=AnisotropicNPT(.2,.001,.3,1.)),dict(npt=TriclinicNPT(.2,.001,.3,1.)),dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.))))
        with TemporaryDirectory() as tmp:
            for shape in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for options in baths:
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0002,steps=12,pressure=True,**shape,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[6]);after=list(restart(path,steps=6,pressure=True));self.assertEqual(len(after),7)
                    for a,b in zip(after,frames[6:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_input_ramp_protocol(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[TemperatureRescale(.1,final_temperature=.3,ramp_steps=12,every=3,remove_com=True)]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.001,stages=[dict(name='heat',steps=5),dict(name='continue',steps=7)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));last=replace(s,velocities=frames[-1].velocities);self.assertAlmostEqual(kinetic_analysis(last,remove_com=True).temperature,.3,places=14);saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

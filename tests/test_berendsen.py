#!/usr/bin/env python3
"""Berendsen temperature recurrence, finite factors and absolute protocol phase."""

from dataclasses import replace
from fractions import Fraction
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (BerendsenTemperature,State,Cell,UniformField,
    BlockRegion,MovingRegion,PlaneRegion,GroupTorqueDrive,velocity_verlet,
    kinetic_analysis,minimize,Rattle,NoseHoover,Langevin,AxisNPT,IsotropicNPT,
    AnisotropicNPT,TriclinicNPT,StressNPT)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_momentum_control import state

try:
    import numpy as np
except ImportError:
    np=None


class WeakTemperatureCoupling(TestCase):
    def test_closed_free_temperature_recurrence_and_action_energy(self):
        s=State((0,1),(1.,1.),((1.,2.,3.),(2.,3.,4.)),((.5,)*3,(-.5,)*3));p=BerendsenTemperature(.25,.1);frames=list(velocity_verlet(s,[p],.01,30))
        for n,(current,result) in enumerate(frames):self.assertAlmostEqual(kinetic_analysis(current).temperature,.25+.25*.9**n,places=14)
        r=p.response(s,.01);self.assertAlmostEqual(r.effective_temperature,.475,places=15);self.assertAlmostEqual(r.energy_removed,.0375,places=15);self.assertEqual(r.target,.25);self.assertEqual(potential_from_spec(potential_spec(p)),p)

    def test_selected_components_com_bias_and_spin(self):
        s=replace(state(),radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);p=BerendsenTemperature(.2,.1,axes=(1,0,1),remove_com=True,region=BlockRegion((0.,2.5,0.,8.,0.,8.)));r=p.response(s,.01);self.assertEqual(r.state.velocities[2:],s.velocities[2:]);self.assertEqual(r.state.angular_velocities,s.angular_velocities)
        for k in range(3):self.assertAlmostEqual(fsum(s.masses[i]*(r.state.velocities[i][k]-s.velocities[i][k]) for i in (0,1)),0.,places=14)
        self.assertEqual([v[1] for v in r.state.velocities],[v[1] for v in s.velocities]);self.assertAlmostEqual(r.after.temperature,.9*r.before.temperature+.1*.2,places=15)

    def test_overshoot_negative_temperature_and_zero_fields(self):
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((.5,)*3,(-.5,)*3));p=BerendsenTemperature(1.,.1);r=p.response(s,.15);self.assertAlmostEqual(r.effective_temperature,1.25,places=14)
        with self.assertRaisesRegex(ValueError,'negative'):BerendsenTemperature(0.,.1).apply(s,dt=.15)
        with self.assertRaisesRegex(ValueError,'nonzero'):p.apply(replace(s,velocities=((0.,)*3,)*2),dt=.01)
        self.assertIs(BerendsenTemperature('1/0',.1,axes=(0,0,0)).apply(s,dt=.01),s)
        self.assertIs(BerendsenTemperature(.5,1e-308).apply(s,dt=1e308),s)

    def test_dimensional_coupling_survives_source_ratio_range_loss(self):
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((1e-100,)*3,)*2)
        for dt,tau in ((1e-100,1e100),(1e-200,1e200)):
            p=BerendsenTemperature(1e200,tau);r=p.response(s,dt);current=Fraction(r.before.temperature);expected=float(current+Fraction(dt)/Fraction(tau)*(Fraction(1e200)-current));self.assertAlmostEqual(r.after.temperature/expected,1.,places=14)

    def test_target_clock_validation_and_dynamics_guards(self):
        p=BerendsenTemperature('.1+.01*s',.1,start_step=3,step_offset=5);s=replace(state(),step=2);self.assertEqual(p.response(s,.01).target,.14)
        for kw in (dict(damping_time=0.),dict(damping_time=-1.),dict(temperature=-1.),dict(final_temperature=.2),dict(axes=(1.,0,1))):
            args=dict(temperature=.2,damping_time=.1);args.update(kw)
            with self.assertRaises(ValueError):BerendsenTemperature(**args)
        with self.assertRaises(ValueError):p.apply(s,dt=0.)
        with self.assertRaisesRegex(ValueError,'RATTLE'):list(velocity_verlet(state(),[p],.001,1,constraints=Rattle(((4,9,1.),))))
        with self.assertRaisesRegex(ValueError,'dynamics'):minimize(state(),[p])


@skipUnless(np is not None,'requires arrays extra')
class WeakTemperatureFrames(TestCase):
    def test_all_shapes_ensembles_and_cached_force_phase(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[GroupTorqueDrive((.01,-.02,.03)),BerendsenTemperature('.2+.001*s',.03,remove_com=True)];baths=({},dict(nvt=NoseHoover(.2,.3)),dict(thermostat=Langevin(.2,.3,93)),dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',))),dict(npt=IsotropicNPT(.2,.001,.3,1.)),dict(npt=AnisotropicNPT(.2,.001,.3,1.)),dict(npt=TriclinicNPT(.2,.001,.3,1.)),dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.))))
        with TemporaryDirectory() as tmp:
            for shape in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for options in baths:
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0002,steps=12,pressure=True,**shape,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[6]);after=list(restart(path,steps=6,pressure=True));self.assertEqual(len(after),7)
                    for a,b in zip(after,frames[6:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_changed_timestep_absolute_target_pose_and_deleted_input(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();region=MovingRegion(PlaneRegion((3.,0.,0.),(-1.,0.,0.)),displacement=('.02*s',0.,0.));models=[UniformField(acceleration=(.01,0.,0.)),BerendsenTemperature('.1+.002*s',.03,region=region,remove_com=True)]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));first=list(velocity_verlet(s,models,.001,5));second=list(velocity_verlet(first[-1][0],models,.002,7))
            for f,(x,r) in zip(frames,first+second):np.testing.assert_allclose(f.positions,x.positions,rtol=0.,atol=2e-15);np.testing.assert_allclose(f.velocities,x.velocities,rtol=0.,atol=2e-15)
            for index in (3,6,7):
                saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[index]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[index:]))
                for a,b in zip(after,frames[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

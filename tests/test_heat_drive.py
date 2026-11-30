#!/usr/bin/env python3
"""Scheduled HEX rates, active stage timesteps, particle fields and exact phase."""

from dataclasses import replace
import json
from math import fsum,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (HeatDrive,MomentumControl,State,Cell,UniformField,
    BlockRegion,MovingRegion,PlaneRegion,GroupTorqueDrive,velocity_verlet,evaluate,
    heat_exchange,particle_heat_exchange,minimize,Rattle,NoseHoover,Langevin,
    AxisNPT,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_momentum_control import state

try:
    import numpy as np
except ImportError:
    np=None


class ScheduledHeat(TestCase):
    def test_scalar_rate_impulse_energy_and_preserved_momentum(self):
        s=replace(state(),step=3);p=HeatDrive(.2,every=3);r=p.response(s,.01);expected=heat_exchange(s,.006)
        self.assertEqual(r.state,expected.state);self.assertAlmostEqual(r.exchange.actual_energy,.006,places=15);self.assertAlmostEqual(r.exchange.requested_energy,.006,places=17)
        for value in r.exchange.momentum_change:self.assertAlmostEqual(value,0.,places=15)
        self.assertEqual(potential_from_spec(potential_spec(p)),p);self.assertEqual(r.state.positions,s.positions)

    def test_absolute_schedule_completed_kick_and_variable_rate(self):
        s=state();field=UniformField(acceleration=(.1,.2,-.1));p=HeatDrive('.1+.01*s',every=3);before=list(velocity_verlet(s,[field],.01,3))[-1][0];wanted=p.apply(before,dt=.01);frames=list(velocity_verlet(s,[field,p],.01,3));self.assertEqual(frames[0][0],s);self.assertEqual(frames[-1][0],wanted)
        s1=replace(s,step=1);self.assertIs(p.apply(s1,dt=.01),s1);self.assertAlmostEqual(p.response(before,.01).exchange.requested_energy,.0039,places=16)

    def test_particle_expression_selected_owners_and_current_types_charges(self):
        s=replace(state(),step=3,types=(1,2,3,4),charges=(.2,-.3,.4,-.5));p=HeatDrive('.01*mass+.02*q+.003*type+.004*id+.001*x+.002*vx+.0001*s',particle=True,every=3,particles=(4,9));r=p.response(s,.01);rates=tuple(.01*m+.02*q+.003*t+.004*pid+.001*x[0]+.002*v[0]+.0001*s.step for m,q,t,pid,x,v in zip(s.masses,s.charges,s.types,s.ids,s.positions,s.velocities));expected=particle_heat_exchange(s,tuple(rate*.03 for rate in rates),ids=(4,9));self.assertEqual(r.state,expected.state);self.assertEqual(r.state.velocities[2:],s.velocities[2:]);self.assertNotAlmostEqual(r.exchange.actual_energy,r.exchange.requested_energy,places=10)
        lazy=HeatDrive('1/(x-2.7)',particle=True,particles=(4,9));self.assertIsNot(lazy.apply(s,dt=.01),s)

    def test_region_lazy_pose_spin_and_zero_heat(self):
        s=replace(state(),radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);p=HeatDrive(.2,region=BlockRegion((0.,2.5,0.,8.,0.,8.)));r=p.response(s,.01);self.assertEqual(r.state.velocities[2:],s.velocities[2:]);self.assertEqual(r.state.angular_velocities,s.angular_velocities);self.assertAlmostEqual(r.exchange.actual_energy,.002,places=15)
        lazy=HeatDrive('1/(s-1)',every=3,region=MovingRegion(PlaneRegion(),displacement=('1/(s-1)',0.,0.)));s1=replace(s,step=1);self.assertIs(lazy.apply(s1,dt=.01),s1);self.assertEqual(evaluate(s1,[lazy]).forces,((0.,)*3,)*4)
        cold=replace(s,velocities=((.1,)*3,)*4);self.assertIs(HeatDrive(0.).apply(cold,dt=.01),cold)
        with self.assertRaisesRegex(ValueError,'thermal'):HeatDrive(.1).apply(cold,dt=.01)

    def test_two_dimensions_cooling_and_order(self):
        s=state();p=HeatDrive(-.1,dimension=2);r=p.response(s,.01);self.assertEqual([v[2] for v in r.state.velocities],[v[2] for v in s.velocities]);self.assertAlmostEqual(r.exchange.actual_energy,-.001,places=15)
        with self.assertRaisesRegex(ValueError,'negative'):HeatDrive(-100.).apply(s,dt=1.)
        a=list(velocity_verlet(s,[MomentumControl(),HeatDrive(.1)],.01,1))[-1][0];b=list(velocity_verlet(s,[HeatDrive(.1),MomentumControl()],.01,1))[-1][0]
        for row,wanted in zip(a.velocities,b.velocities):
            for v,w in zip(row,wanted):self.assertAlmostEqual(v,w,places=15)

    def test_validation_limits_and_dynamics_guards(self):
        for options in (dict(every=0),dict(particle=1),dict(dimension=4),dict(rate='x'),dict(rate='rc'),dict(particles=(4,4)),dict(max_operations=0)):
            kw=dict(rate=.1);kw.update(options)
            with self.assertRaises(ValueError):HeatDrive(**kw)
        p=HeatDrive(.1)
        with self.assertRaises(ValueError):p.apply(state(),dt=0.)
        with self.assertRaisesRegex(ValueError,'max_operations'):HeatDrive('sin(s)+cos(s)',max_operations=1).apply(state(),dt=.01)
        with self.assertRaisesRegex(ValueError,'RATTLE'):list(velocity_verlet(state(),[p],.001,1,constraints=Rattle(((4,9,1.),))))
        with self.assertRaisesRegex(ValueError,'dynamics'):minimize(state(),[p])


@skipUnless(np is not None,'requires arrays extra')
class ScheduledHeatFrames(TestCase):
    def test_array_particle_fields_types_charges_and_pressure(self):
        from matterweave.array_md import periodic_md
        s=replace(state(),ids=tuple(range(4)),types=(1,2,3,4),charges=(.2,-.3,.4,-.5));p=HeatDrive('.01*mass+.02*q+.003*type+.004*id+.001*x+.002*vx+.0001*s',particle=True);a=list(velocity_verlet(s,[p],.001,1))[-1][0];b=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[p],dt=.001,steps=1,pressure=True))[-1];np.testing.assert_array_equal(b.velocities,a.velocities);self.assertEqual(b.pressure_tensor.xy,fsum(m*v[0]*v[1] for m,v in zip(s.masses,b.velocities))/s.cell.volume);self.assertIsNone(b.extended_energy)

    def test_all_shapes_ensembles_and_cached_impulse_phase(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[GroupTorqueDrive((.01,-.02,.03)),HeatDrive('.01+.001*mass+.0001*s',particle=True,every=3)];baths=({},dict(nvt=NoseHoover(.2,.3)),dict(thermostat=Langevin(.2,.3,93)),dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',))),dict(npt=IsotropicNPT(.2,.001,.3,1.)),dict(npt=AnisotropicNPT(.2,.001,.3,1.)),dict(npt=TriclinicNPT(.2,.001,.3,1.)),dict(npt=StressNPT(.2,.001,.3,1.,deviatoric=(.0001,-.0001,0.,0.,0.,0.))))
        with TemporaryDirectory() as tmp:
            for shape in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for options in baths:
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=models,dt=.0002,steps=12,pressure=True,**shape,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[6]);after=list(restart(path,steps=6,pressure=True));self.assertEqual(len(after),7)
                    for a,b in zip(after,frames[6:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_protocol_operations_keep_absolute_clock_and_pose(self):
        from matterweave import OneWayGate,TemperatureRescale
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();region=MovingRegion(PlaneRegion((3.,0.,0.),(-1.,0.,0.)),displacement=('.02*s',0.,0.));operations=(OneWayGate(region,'x',every=3),MomentumControl(every=3,linear=(1,0,0),region=region),TemperatureRescale('.1+.002*s',every=3,region=region,remove_com=True),HeatDrive('.01+.001*s',every=3,region=region))
        with TemporaryDirectory() as tmp:
            for operation in operations:
                models=[UniformField(acceleration=(.01,0.,0.)),operation];path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));first=list(velocity_verlet(s,models,.001,5));second=list(velocity_verlet(first[-1][0],models,.002,7));expected=first+second
                self.assertEqual([f.step for f in frames],[x.step for x,r in expected])
                for f,(x,r) in zip(frames,expected):np.testing.assert_allclose(f.positions,x.positions,rtol=0.,atol=2e-15);np.testing.assert_allclose(f.velocities,x.velocities,rtol=0.,atol=2e-15)
                for index in (3,6,7):
                    saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[index]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[index:]))
                    for a,b in zip(after,frames[index:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_input_protocol_uses_each_active_timestep(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();models=[HeatDrive(.1,every=3)]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(p) for p in models],dt=.001,stages=[dict(name='fine',steps=5),dict(name='coarse',steps=7,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));self.assertAlmostEqual(frames[-1].kinetic_energy-s.kinetic_energy,.1*(3*.001+9*.002),places=14);saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]))
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

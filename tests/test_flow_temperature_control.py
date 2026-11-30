#!/usr/bin/env python3
"""Flow-aware deterministic end controls, source clocks and complete restart."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,CellFlow,FlowTemperatureControl,TemperatureRescale,
    BerendsenTemperature,BlockRegion,Morse,flow_kinetics,flow_temperature_rescaling)
from matterweave.native import potential_spec,potential_from_spec
from matterweave.runfile import read_run
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


class FlowTemperatureLaw(TestCase):
    def test_fraction_relaxation_and_preserved_thermal_bias(self):
        s=replace(system(),step=2);flow=CellFlow((.02,-.015,-.005),(.015,-.007,.011));options=dict(particles=(0,1),axes=(True,False,True),remove_com=True);before=flow_kinetics(s,flow,ids=(0,1),axes=options['axes'],remove_com=True)
        for control,weight in ((TemperatureRescale(.03,every=2,fraction=.7,**options),Fraction(.7)),(BerendsenTemperature(.03,.1,**options),Fraction(.004)/Fraction(.1))):
            p=FlowTemperatureControl(control,flow);r=p.response(s,.004);expected=float((1-weight)*Fraction(before.temperature)+weight*Fraction(.03));reference=flow_temperature_rescaling(s,flow,expected,ids=(0,1),axes=options['axes'],remove_com=True);self.assertEqual(r.state,reference.state);self.assertAlmostEqual(r.after.temperature,expected,delta=3e-15);self.assertEqual(r.energy_removed,r.before.energy-r.after.energy);self.assertTrue(r.scheduled and r.applied);self.assertEqual(potential_from_spec(potential_spec(p)),p)
        p=FlowTemperatureControl(TemperatureRescale(.03,every=2),flow);skipped=replace(s,step=1);r=p.response(skipped);self.assertFalse(r.scheduled);self.assertIs(r.state,skipped);self.assertFalse(r.applied)
        p=FlowTemperatureControl(TemperatureRescale(.03,window=100.),flow);self.assertIs(p.response(s).state,s)

    def test_region_precedes_bias_and_nested_absolute_clock(self):
        s=system();s=replace(s,positions=((0.,0.,0.),(3.,0.,0.),*s.positions[2:]));flow=CellFlow((1e308,0.,0.));control=TemperatureRescale(.03,extra_dof=0,region=BlockRegion((-.5,.5,-.5,.5,-.5,.5)));p=FlowTemperatureControl(control,flow,wrapped=False,origin_velocity=(0.,0.,0.));r=p.response(s);self.assertEqual(r.before.ids,(0,));self.assertAlmostEqual(r.after.temperature,.03,delta=3e-15);self.assertEqual(r.state.velocities[1:],s.velocities[1:]);self.assertEqual(potential_from_spec(potential_spec(p)),p)
        control=TemperatureRescale(.01,final_temperature=.03,ramp_steps=8,every=2,step_offset=1);p=FlowTemperatureControl(control,CellFlow(),step_offset=3);r=p.response(system());self.assertTrue(r.scheduled);self.assertAlmostEqual(r.target,.02,delta=3e-18)
        for options in ({'wrapped':1},{'step_offset':True},{'origin_velocity':(0.,0.)},{'control':object()},{'flow':object()}):
            with self.assertRaises(ValueError):FlowTemperatureControl(**dict(dict(control=control,flow=CellFlow()),**options))
        p=FlowTemperatureControl(BerendsenTemperature(0.,.1),CellFlow())
        with self.assertRaises(ValueError):p.response(system(),.3)
        with self.assertRaises(ValueError):p.response(system())

    def test_deleted_run_input_captures_nested_models(self):
        s=system();flow=CellFlow(shear_rates=(.015,-.007,.011));p=FlowTemperatureControl(TemperatureRescale('a+.001*s',parameters=(('a',.03),),particles=(0,1)),flow)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=3.5),potential_spec(flow),potential_spec(p)],dt=.001,steps=3);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();self.assertEqual(run.potentials[2],p);self.assertEqual(run.potentials[2].flow,run.potentials[1]);self.assertAlmostEqual(run.potentials[2].response(replace(s,step=1),.001).target,.031,delta=3e-18)


@skipUnless(np is not None,'NumPy is optional')
class FlowTemperatureDynamics(TestCase):
    def test_point_sphere_body_orders_and_pressure_free_complete_checkpoint(self):
        from itertools import product
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();flow=CellFlow(shear_rates=(.015,-.007,.011),remap='none')
        standalone=FlowTemperatureControl(TemperatureRescale(.03),CellFlow((.02,0.,0.)));probe=list(periodic_md(s.positions,s.velocities,s.cell.lengths,masses=s.masses,types=s.types,potentials=[Morse(.2,1.3,1.1,3.5),standalone],dt=.001,steps=2,pressure=False))
        from tests.test_flow_thermal import snapshot
        self.assertAlmostEqual(flow_kinetics(snapshot(probe[-1]),standalone.flow).temperature,.03,delta=3e-15)
        for mode,first,geometry,observed in product(('rescale','berendsen'),(False,True),('point','sphere','body'),(False,True)):
            control=TemperatureRescale(.03,every=2,fraction=.7,window=.0001,particles=(0,1),remove_com=True,final_temperature=.05,ramp_steps=12) if mode=='rescale' else BerendsenTemperature(.03,.1,particles=(0,1),remove_com=True,final_temperature=.05,ramp_steps=12);bath=FlowTemperatureControl(control,flow);operators=[flow,bath] if first else [bath,flow];extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if geometry=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4) if geometry=='body' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[Morse(.2,1.3,1.1,3.5),*operators],dt=.001,steps=5,pressure=observed,**extra))
            with TemporaryDirectory() as tmp:
                for mid in (2,4):
                    path=Path(tmp)/('phase-'+str(mid)+'.npz');save_checkpoint(path,frames[mid]);tail=list(restart(path,steps=5-mid,pressure=observed))
                    for a,b in zip(tail,frames[mid:]):
                        for key in ('positions','velocities','forces','radii','angular_velocities','semiaxes','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                        self.assertEqual(a.settings.cell,b.settings.cell)
                        for key in ('potential_energy','kinetic_energy','rotational_kinetic_energy','pressure_tensor','extended_energy'):self.assertEqual(getattr(a,key),getattr(b,key))

    def test_variable_dt_protocol_rebases_nested_cadence_and_ramp_once(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();flow=CellFlow(shear_rates=(.015,-.007,.011),remap='none')
        for control in (TemperatureRescale(.01,final_temperature=.03,ramp_steps=8,every=2,step_offset=1),BerendsenTemperature(.01,.1,final_temperature=.03,ramp_steps=8,step_offset=1)):
            bath=FlowTemperatureControl(control,flow,step_offset=2)
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[dict(style='zero_pair',cutoff=3.5),potential_spec(flow),potential_spec(bath)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)]);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True))
                from matterweave import ZeroPair,velocity_verlet
                current=s;reference={0:s}
                for step in range(1,8):
                    current,_=list(velocity_verlet(current,[ZeroPair(3.5),flow,bath],.001 if step<=3 else .002,1,virial=True))[-1];reference[step]=current
                for f in frames:
                    np.testing.assert_allclose(f.positions,reference[f.step].positions,rtol=0,atol=3e-14);np.testing.assert_allclose(f.velocities,reference[f.step].velocities,rtol=0,atol=3e-14)
                for mid in (2,3,4,6):
                    cp=root/('phase-'+str(mid)+'.npz');save_checkpoint(cp,frames[mid]);tail=list(restart(cp,steps=None,pressure=True))
                    for a,b in zip(tail,frames[mid:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.cell,b.settings.cell);self.assertEqual(a.settings.potentials,b.settings.potentials);self.assertEqual(a.protocol_state,b.protocol_state)

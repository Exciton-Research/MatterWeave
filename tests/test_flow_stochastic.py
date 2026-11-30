"""Flow-biased CSVR/CSLD laws, preserved noise projection and exact random phase."""

from dataclasses import replace
from math import exp,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (CellFlow,FlowTemperatureControl,CanonicalVelocityRescale,
    CSLDTemperature,BlockRegion,Morse,flow_velocity_bias,flow_kinetics)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


class FlowStochasticLaw(TestCase):
    def test_translating_the_stream_preserves_draws_and_thermal_projection(self):
        s=replace(system(),step=2);flow=CellFlow((.02,-.015,-.005),(.015,-.007,.011));bias=flow_velocity_bias(s,flow);unbiased=replace(s,velocities=tuple(tuple(v-b for v,b in zip(row,offset)) for row,offset in zip(s.velocities,bias)))
        for cls in (CanonicalVelocityRescale,CSLDTemperature):
            for options in ({},{'particles':(0,1),'axes':(True,False,True)},{'particles':(0,1),'remove_com':True}):
                control=cls(.03,.1,719,**options);r=FlowTemperatureControl(control,flow).response(s,.004);reference=control.response(unbiased,.004);self.assertEqual(r.before,reference.before)
                for pid,row,offset,expected,original in zip(s.ids,r.state.velocities,bias,reference.state.velocities,s.velocities):
                    for k,(v,b,u) in enumerate(zip(row,offset,expected)):
                        if options.get('particles') is not None and pid not in options['particles'] or not options.get('axes',(True,)*3)[k]:self.assertEqual(v,original[k])
                        else:self.assertAlmostEqual(v-b,u,delta=3e-16)
                for name in ('gaussian','chi_square') if cls is CanonicalVelocityRescale else ('noise_energy','carry_factor','noise_factor'):self.assertEqual(getattr(r,name),getattr(reference,name))

    def test_zero_bath_decay_and_zero_thermal_noise_energy_in_flow(self):
        s=replace(system(),step=1);flow=CellFlow(shear_rates=(2.,0.,0.));bias=flow_velocity_bias(s,flow);zero=replace(s,velocities=bias)
        for cls,power in ((CanonicalVelocityRescale,1),(CSLDTemperature,2)):
            control=cls(0.,.1,719,remove_com=True);before=flow_kinetics(s,flow,remove_com=True);r=FlowTemperatureControl(control,flow).response(s,.01);self.assertAlmostEqual(r.after.energy,before.energy*exp(-power*.01/.1),delta=3e-15)
            for a,b in zip(r.after.center_velocity,before.center_velocity):self.assertAlmostEqual(a,b,delta=3e-15)
        for seed in (17,18,19):
            r=FlowTemperatureControl(CSLDTemperature(.03,.1,seed),flow).response(zero,.01);self.assertEqual(r.before.energy,0.);self.assertAlmostEqual(r.after.energy,.5*r.before.degrees_of_freedom*.03*(1-exp(-.2)),delta=3e-15)
        with self.assertRaises(ValueError):FlowTemperatureControl(CanonicalVelocityRescale(.03,.1,719),flow).response(zero,.01)

    def test_absolute_draw_clock_region_and_nested_specification(self):
        s=replace(system(),step=2);flow=CellFlow(shear_rates=(.015,-.007,.011));bias=flow_velocity_bias(s,flow);unbiased=replace(s,velocities=tuple(tuple(v-b for v,b in zip(row,offset)) for row,offset in zip(s.velocities,bias)))
        for cls in (CanonicalVelocityRescale,CSLDTemperature):
            control=cls('a+.001*s',.1,719,parameters=(('a',.03),),step_offset=1);p=FlowTemperatureControl(control,flow,step_offset=2);r=p.response(s,.001);reference=replace(control,step_offset=3).response(unbiased,.001);self.assertEqual(r.target,.03+.001*5)
            for name in ('gaussian','chi_square') if cls is CanonicalVelocityRescale else ('noise_energy','noise_factor'):self.assertEqual(getattr(r,name),getattr(reference,name))
            self.assertEqual(p.response(s,.001),r);self.assertEqual(potential_from_spec(potential_spec(p)),p)
            with self.assertRaises(ValueError):p.response(s)
            initial=system();initial=replace(initial,positions=((0.,0.,0.),(3.,0.,0.),*initial.positions[2:]));regional=FlowTemperatureControl(cls(.03,.1,719,extra_dof=0,region=BlockRegion((-.5,.5,-.5,.5,-.5,.5))),CellFlow((1e308,0.,0.)),wrapped=False,origin_velocity=(0.,)*3);self.assertEqual(regional.response(initial,.001).before.ids,(0,))


@skipUnless(np is not None,'NumPy is optional')
class FlowStochasticDynamics(TestCase):
    def test_point_sphere_body_orders_and_complete_random_checkpoint(self):
        from itertools import product
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();flow=CellFlow(shear_rates=(.015,-.007,.011),remap='none')
        for cls,first,geometry,observed in product((CanonicalVelocityRescale,CSLDTemperature),(False,True),('point','sphere','body'),(False,True)):
            bath=FlowTemperatureControl(cls(.03,.1,719,particles=(0,1),remove_com=True,final_temperature=.05,ramp_steps=12),flow);operators=[flow,bath] if first else [bath,flow];extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if geometry=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.001,.002,.003),)*4) if geometry=='body' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[Morse(.2,1.3,1.1,3.5),*operators],dt=.001,steps=5,pressure=observed,**extra))
            with TemporaryDirectory() as tmp:
                for mid in (2,4):
                    path=Path(tmp)/('phase-'+str(mid)+'.npz');save_checkpoint(path,frames[mid]);tail=list(restart(path,steps=5-mid,pressure=observed))
                    for a,b in zip(tail,frames[mid:]):
                        for name in ('positions','velocities','forces','radii','angular_velocities','semiaxes','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.settings.cell,b.settings.cell)
                        for name in ('potential_energy','kinetic_energy','rotational_kinetic_energy','pressure_tensor','extended_energy'):self.assertEqual(getattr(a,name),getattr(b,name))

    def test_deleted_input_variable_dt_protocol_matches_global_random_clock(self):
        import json
        from matterweave import ZeroPair,velocity_verlet
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.runfile import read_run
        s=system();flow=CellFlow(shear_rates=(.015,-.007,.011),remap='none')
        for cls in (CanonicalVelocityRescale,CSLDTemperature):
            bath=FlowTemperatureControl(cls(.01,.1,719,final_temperature=.03,ramp_steps=8,step_offset=1),flow,step_offset=2)
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'run.json';payload=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,potentials=[potential_spec(ZeroPair(3.5)),potential_spec(flow),potential_spec(bath)],dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)]);path.write_text(json.dumps(payload));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));current=s;reference={0:s}
                for step in range(1,8):current,_=list(velocity_verlet(current,[ZeroPair(3.5),flow,bath],.001 if step<=3 else .002,1,virial=True))[-1];reference[step]=current
                for f in frames:np.testing.assert_allclose(f.positions,reference[f.step].positions,rtol=0,atol=3e-14);np.testing.assert_allclose(f.velocities,reference[f.step].velocities,rtol=0,atol=3e-14)
                for mid in (2,3,4,6):
                    cp=root/('phase-'+str(mid)+'.npz');save_checkpoint(cp,frames[mid]);tail=list(restart(cp,steps=None,pressure=True))
                    for a,b in zip(tail,frames[mid:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.settings.cell,b.settings.cell);self.assertEqual(a.settings.potentials,b.settings.potentials);self.assertEqual(a.protocol_state,b.protocol_state)

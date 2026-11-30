"""Independent charge cooling, closed damped oscillators and phase restart."""

from dataclasses import replace
from math import cos,exp,fsum,sin,sqrt
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ChargeDynamics,ChargeEquilibration,State,Cell,velocity_verlet,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from tests.test_charge_dynamics import model,system

try:
    import numpy as np
except ImportError:
    np=None


def exact(t,q=.15,v=.02,tau=.5):
    center=.1;decay=1/(2*tau);omega=sqrt(6-decay*decay);a=q-center;b=(v+decay*a)/omega;wave=a*cos(omega*t)+b*sin(omega*t)
    return center+exp(-decay*t)*wave,exp(-decay*t)*(-decay*wave-a*omega*sin(omega*t)+b*omega*cos(omega*t))


class ChargeCooling(TestCase):
    def test_analytic_underdamped_unequal_mass_oscillator_second_order(self):
        p=replace(model(),damping_time=.5);s=replace(system(),positions=((0.,)*3,(2.,0.,0.)),masses=(1e30,)*2,velocities=((0.,)*3,)*2);errors=[]
        for dt in (.004,.002,.001):
            maximum=0.
            for state,result in velocity_verlet(s,[p],dt,round(.4/dt)):
                q,v=exact(state.step*dt);maximum=max(maximum,abs(state.charges[0]-q),abs(state.charge_velocities[0]-v));self.assertAlmostEqual(fsum(state.charges),0.,delta=2e-17);self.assertAlmostEqual(fsum(state.charge_velocities),0.,delta=2e-17)
            errors.append(maximum)
        for a,b in zip(errors,errors[1:]):self.assertTrue(3.8<a/b<4.2,(errors,a/b))

    def test_exact_damped_kick_with_constraint_and_constant_force(self):
        p=replace(model(),damping_time=.3);s=p.initialize(system());dt=.2;gradient=p.model.charge_gradient(s);a=(gradient[1]-gradient[0])/sum(m for _,m in p.mass_by_type);c=exp(-dt/.3);expected=c*s.charge_velocities[0]+.3*(1-c)*a;r=p.kick(s,dt);self.assertAlmostEqual(r.charge_velocities[0],expected,delta=2e-17);self.assertEqual(r.charge_velocities[1],-r.charge_velocities[0]);self.assertEqual(r.positions,s.positions);self.assertEqual(r.velocities,s.velocities);self.assertEqual(r.charges,s.charges)

    def test_zero_force_exponential_decay_and_temperature_power(self):
        base=model();p=replace(base,model=replace(base.model,coefficients=((1,0.,3.),(2,0.,4.))),damping_time=.5);s=replace(system(),positions=((0.,)*3,(2.,0.,0.)),charges=(0.,0.),charge_velocities=(.02,-.02));r=p.kick(s,.3);self.assertAlmostEqual(r.charge_velocities[0],.02*exp(-.6),delta=1e-17);self.assertAlmostEqual(p.temperature(s),.0004,delta=1e-18);self.assertAlmostEqual(p.temperature(s,boltzmann=2.),.0002,delta=1e-18);self.assertAlmostEqual(p.damping_power(s),.0008,delta=1e-18);self.assertEqual(model().damping_power(s),0.)

    def test_stiff_damping_and_tiny_ratio_are_finite(self):
        s=replace(system(),positions=((0.,)*3,(2.,0.,0.)),charges=(.1,-.1),charge_velocities=(.02,-.02));tiny=replace(model(),damping_time=5e-324);r=tiny.kick(s,1.);self.assertEqual(r.charge_velocities,(0.,0.));weak=replace(model(),damping_time=1e308);r=weak.kick(s,5e-324);self.assertEqual(r.charge_velocities,s.charge_velocities)
        # A finite diagnostic can survive a kinetic-energy square outside range.
        large=replace(s,charge_velocities=(1e200,-1e200));p=replace(model(),damping_time=1e200);self.assertAlmostEqual(p.damping_power(large)/1e200,1.,delta=3e-16);self.assertAlmostEqual(p.temperature(large,boltzmann=1e200)/1e200,1.,delta=3e-16)
        with self.assertRaisesRegex(ValueError,'temperature exceeds'):p.temperature(large)

    def test_selected_fixed_sites_and_no_free_charge_mode(self):
        s=State((0,1,2),(1.,)*3,((0.,)*3,(2.,0.,0.),(6.,0.,0.)),((0.,)*3,)*3,types=(1,2,1),charges=(.15,-.15,.4),charge_velocities=(.02,-.02,0.));p=replace(model(),particles=(0,1),damping_time=.5);r=list(velocity_verlet(s,[p],.0001,3))[-1][0];self.assertEqual(r.charges[2],.4);self.assertEqual(r.charge_velocities[2],0.);self.assertAlmostEqual(p.temperature(s),.0004,delta=1e-18);single=replace(p,particles=(0,),total_charge=.15);initial=single.initialize(replace(s,charge_velocities=(0.,)*3));self.assertEqual(single.temperature(initial),0.);self.assertEqual(single.damping_power(initial),0.)

    def test_optional_default_json_and_validation(self):
        p=model();s=system();self.assertFalse(p.dissipates_energy);self.assertEqual(list(velocity_verlet(s,[p],.001,3)),list(velocity_verlet(s,[replace(p,damping_time=None)],.001,3)))
        for tau in (0.,-1.,True,float('inf'),float('nan'),'1'):
            with self.assertRaises(ValueError):replace(p,damping_time=tau)
        for factor in (0.,True,-1.):
            with self.assertRaises(ValueError):p.temperature(s,boltzmann=factor)
        for tau in (None,.5):
            variant=replace(p,damping_time=tau);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(variant)))),variant)


@skipUnless(np is not None,'requires arrays extra')
class ChargeCoolingArrays(TestCase):
    def test_independent_nuclear_ensembles_all_shapes_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=replace(model(),damping_time=.3)
        with TemporaryDirectory() as tmp:
            for kind in ('point','sphere','body'):
                geometry=dict(radii=(.2,.3),angular_velocities=((.1,.2,.3),)*2) if kind=='sphere' else dict(semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2) if kind=='body' else {}
                for bath in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,83))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,charge_velocities=s.charge_velocities,potentials=[p],dt=.0001,steps=6,pressure=True,**geometry,**bath));self.assertTrue(all(f.extended_energy is None for f in frames));self.assertTrue(all(f.charge_kinetic_energy>=0 for f in frames));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=3,pressure=True))
                    for a,b in zip(after,frames[3:]):
                        for field in ('positions','velocities','forces','charges','charge_velocities'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)

    def test_deleted_source_protocol_retains_charge_damping(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=replace(model(),damping_time=.5)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';data=dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,box=s.cell.lengths,charges=s.charges,charge_velocities=s.charge_velocities,potentials=[potential_spec(p)],dt=.0001,stages=[dict(name='motion',steps=4),dict(name='bath',steps=4,nvt=dict(temperature=.1,tdamp=.3))]);path.write_text(json.dumps(data));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[3:]));self.assertEqual(run.potentials[0].damping_time,.5)
            for a,b in zip(after,frames[3:]):np.testing.assert_array_equal(a.charges,b.charges);np.testing.assert_array_equal(a.charge_velocities,b.charge_velocities);np.testing.assert_array_equal(a.positions,b.positions)

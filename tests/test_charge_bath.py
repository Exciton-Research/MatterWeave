"""Constrained finite-temperature charge noise and exact absolute-step streams."""

from dataclasses import replace
from math import exp,fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ChargeDynamics,State,Cell,velocity_verlet,NoseHoover,IsotropicNPT,Langevin
from matterweave.native import potential_spec,potential_from_spec
from tests.test_charge_dynamics import model,system

try:
    import numpy as np
except ImportError:
    np=None


def bath(seed=83,temperature=.1):
    base=model();return replace(base,model=replace(base.model,coefficients=((1,0.,3.),(2,0.,4.))),damping_time=.3,bath_temperature=temperature,bath_seed=seed)


def neutral():
    return replace(system(),charges=(0.,0.),charge_velocities=(0.,0.))


class ThermalCharges(TestCase):
    def test_closed_unequal_mass_gaussian_covariance_and_heating_power(self):
        s=neutral();h=.2;draws=[]
        for seed in range(1,4001):
            p=bath(seed);r=p.kick(s,h);self.assertEqual(r.charge_velocities[0],-r.charge_velocities[1]);draws.append(r.charge_velocities[0])
        mean=fsum(draws)/len(draws);variance=fsum((v-mean)**2 for v in draws)/len(draws);expected=.1*(1-exp(-2*h/.3));self.assertLess(abs(mean),.012);self.assertAlmostEqual(variance/expected,1.,delta=.06);p=bath();self.assertAlmostEqual(p.expected_bath_power(s),-.1/.3,delta=1e-16);self.assertEqual(p.damping_power(s),0.)

    def test_step_phase_identity_streams_and_storage_permutation(self):
        s=neutral();p=bath();first=p.kick(s,.01);self.assertEqual(first,p.kick(s,.01));self.assertNotEqual(first.charge_velocities,p.kick(s,.01,phase=1).charge_velocities);self.assertNotEqual(first.charge_velocities,p.kick(replace(s,step=1),.01).charge_velocities);permuted=replace(s,ids=s.ids[::-1],masses=s.masses[::-1],types=s.types[::-1],positions=s.positions[::-1]);self.assertEqual(p.kick(permuted,.01).charge_velocities,first.charge_velocities[::-1])

    def test_extreme_masses_and_subnormal_variance_retain_projected_noise(self):
        s=replace(neutral(),types=(1,2));p=replace(bath(),mass_by_type=((1,1e-300),(2,1e300)));r=p.kick(s,.1);self.assertNotEqual(r.charge_velocities[0],0.);self.assertEqual(r.charge_velocities[0],-r.charge_velocities[1]);self.assertLess(abs(r.charge_velocities[0]),1e-149)
        p=replace(bath(),damping_time=1e308,bath_temperature=1e300,mass_by_type=((1,1e-300),(2,1e-300)));r=p.kick(s,5e-324);self.assertNotEqual(r.charge_velocities[0],0.);self.assertEqual(r.charge_velocities[0],-r.charge_velocities[1])

    def test_fixed_sites_singleton_zero_temperature_and_validation(self):
        s=neutral();p=bath();single=replace(p,particles=(0,));self.assertEqual(single.kick(s,.1).charge_velocities,(0.,0.));self.assertEqual(single.expected_bath_power(s),0.);cold=replace(p,bath_temperature=0.);old=replace(cold,bath_seed=None);self.assertEqual(cold.kick(s,.1),old.kick(s,.1));self.assertEqual(old.expected_bath_power(s),old.damping_power(s));self.assertEqual(potential_from_spec(potential_spec(p)),p)
        for options in (dict(bath_temperature=-1.),dict(bath_temperature=True),dict(bath_seed=None),dict(bath_seed=0),dict(bath_seed=True),dict(damping_time=None)):
            with self.assertRaises(ValueError):replace(p,**options)
        for phase in (-1,2,True):
            with self.assertRaises(ValueError):p.kick(s,.1,phase=phase)
        with self.assertRaises(ValueError):p.kick(s,-.1)

    def test_serial_continuation_uses_distinct_half_kicks(self):
        s=neutral();p=bath();whole=list(velocity_verlet(s,[p],.0001,8));tail=list(velocity_verlet(whole[3][0],[p],.0001,5));self.assertEqual(tail,whole[3:]);self.assertNotEqual(whole[-1][0].charges,s.charges)


@skipUnless(np is not None,'requires arrays extra')
class ThermalChargeArrays(TestCase):
    def test_all_shapes_independent_ensembles_and_exact_charge_noise_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=neutral();p=bath()
        with TemporaryDirectory() as tmp:
            for kind in ('point','sphere','body'):
                geometry=dict(radii=(.2,.3),angular_velocities=((.1,.2,.3),)*2) if kind=='sphere' else dict(semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2) if kind=='body' else {}
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,91))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,charge_velocities=s.charge_velocities,potentials=[p],dt=.0001,steps=6,pressure=True,**geometry,**control));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=3,pressure=True));self.assertEqual(len(after),len(frames[3:]))
                    for a,b in zip(after,frames[3:]):
                        for field in ('positions','velocities','forces','charges','charge_velocities'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertIsNone(a.extended_energy)

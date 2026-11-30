"""Independent partition sums and fixed-coordinate physical perturbations."""

from dataclasses import replace
from decimal import Decimal,localcontext
from math import exp,log
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,SoftCoreLennardJones,SoftCoreCoulomb,SoftCoreMorse,RadialMixture,PeriodicImages,energy_perturbation,free_energy_difference,evaluate
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


class FreeEnergyLaw(TestCase):
    def test_independent_partition_sums_and_volume_weighting(self):
        for values in ((0.,1.,2.),(-1000.,0.,1000.),(1000.,1001.,1002.),(-1000.,-1001.,-1002.)):
            for weights in ((1.,1.,1.),(.1,2.,3.),(1e-300,1e300,0.)):
                with localcontext() as ctx:
                    ctx.prec=120;D=Decimal;kT=D(.7)*D(1.3);expected=-kT*(sum(D(w)*(-D(v)/kT).exp() for v,w in zip(values,weights))/sum(D(w) for w in weights)).ln()
                self.assertAlmostEqual(free_energy_difference(values,.7,boltzmann=1.3,weights=weights),float(expected),delta=3e-13)
        self.assertEqual(free_energy_difference((3.,3.,3.),1e-300,weights=(1e300,1e-300,0.)),3.)
        self.assertEqual(free_energy_difference((1e300,),1e-300),1e300)

    def test_fixed_coordinate_charges_backgrounds_and_logarithms(self):
        s=replace(system(),charges=(.3,-.2,.1,-.4));p=SoftCoreCoulomb(activation=.3,cutoff=3.5);q=replace(p,activation=.7);before=repr(s);result=energy_perturbation(s,[p],[q],.7,volume_weighted=True)
        self.assertEqual(result.delta_energy,evaluate(s,[q]).energy-evaluate(s,[p]).energy);self.assertAlmostEqual(result.boltzmann_factor/(s.cell.volume*exp(-result.delta_energy/.7)),1.,delta=8e-16);self.assertEqual(repr(s),before)
        charges=(.6,-.2,.1,-.4);result=energy_perturbation(s,[p],[p],.7,perturbed_charges=charges);self.assertAlmostEqual(result.delta_energy,evaluate(replace(s,charges=charges),[p]).energy-evaluate(s,[p]).energy,delta=1e-16);self.assertEqual(repr(s),before)
        # A shared large constant must not hide a small changed component.
        constant=SoftCoreMorse(depth=1e300,alpha=0.);a=SoftCoreLennardJones(epsilon=.1);b=replace(a,epsilon=.2);result=energy_perturbation(s,[constant,a],[constant,b],1.);self.assertEqual(result.delta_energy,evaluate(s,[b]).energy-evaluate(s,[a]).energy)
        two=State((0,1),(1.,1.),((0.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2,Cell((1e100,)*3));p=SoftCoreMorse(depth=1000.,alpha=0.,activation=1.);result=energy_perturbation(two,[p],[],1.,volume_weighted=True);self.assertGreater(result.boltzmann_factor,0.);self.assertAlmostEqual(result.log_factor,-1000.+log(two.cell.volume),delta=1e-13)
        result=energy_perturbation(two,[],[p],1.);self.assertEqual(result.log_factor,1000.)
        with self.assertRaisesRegex(ValueError,'log_factor'):result.boltzmann_factor

    def test_empty_models_zero_weights_and_invalid_inputs(self):
        s=system();self.assertEqual(energy_perturbation(s,[],[],1.).boltzmann_factor,1.)
        for options in (dict(temperature=0.),dict(temperature=-1.),dict(temperature=True),dict(temperature=1.,boltzmann=0.),dict(temperature=1.,volume_weighted=1)):
            with self.assertRaises(ValueError):energy_perturbation(s,[],[],**options)
        with self.assertRaises(ValueError):energy_perturbation(replace(s,cell=None),[],[],1.,volume_weighted=True)
        for values,weights in (((),None),((1.,),(1.,2.)),((1.,),(0.,)),((1.,),(-1.,)),((float('nan'),),None)):
            with self.assertRaises(ValueError):free_energy_difference(values,1.,weights=weights)

    def test_explicit_typed_images_and_forward_reverse_constant_work(self):
        s=replace(system(),types=(1,)*4);p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5);q=replace(p,activation=.7)
        for first,second in ((p,q),(RadialMixture(((1,1,p),)),RadialMixture(((1,1,q),))),(PeriodicImages(p),PeriodicImages(q))):
            forward=energy_perturbation(s,[first],[second],1.);reverse=energy_perturbation(s,[second],[first],1.);self.assertEqual(forward.delta_energy,-reverse.delta_energy);self.assertEqual(free_energy_difference((forward.delta_energy,)*3,1.),forward.delta_energy)


@skipUnless(np is not None,'NumPy is optional')
class FreeEnergyDynamics(TestCase):
    def test_observation_preserves_complete_checkpoint_continuation(self):
        from matterweave.array_md import periodic_md
        from tests.test_softcore_lj import continuation
        from matterweave import Langevin
        s=system();p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5);q=replace(p,activation=.7)
        for body in (False,True):
            geometry=dict(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4) if body else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.001,steps=7,pressure=True,thermostat=Langevin(.01,.3,42),**geometry))
            for frame in frames:
                snapshot=replace(s,positions=tuple(map(tuple,frame.positions)),velocities=tuple(map(tuple,frame.velocities)),cell=frame.settings.cell or Cell(frame.settings.box),**(dict(semiaxes=geometry['semiaxes'],quaternions=frame.quaternions,angular_momenta=frame.angular_momenta) if body else {}));before=repr(snapshot);energy_perturbation(snapshot,[p],[q],.7);self.assertEqual(repr(snapshot),before)
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=3)

"""Atom-style heat fields, requested/measured energy and momentum bias."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,BlockRegion,heat_exchange,particle_heat_exchange,
    particle_heat_rate_exchange)
from tests.test_heat_exchange import fixture
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def literal(s,energies,ids=None,dimension=3):
    with localcontext() as context:
        context.prec=100;D=Decimal;chosen=set(s.ids if ids is None else ids);indices=tuple(i for i,pid in enumerate(s.ids) if pid in chosen);mass=sum(D(s.masses[i]) for i in indices);center=tuple(sum(D(s.masses[i])*D(s.velocities[i][k]) for i in indices)/mass for k in range(3));before=sum(D(s.masses[i])*sum((D(s.velocities[i][k])-center[k])**2 for k in range(dimension)) for i in indices)/2;factors={i:((before+D(energies[i]))/before).sqrt() for i in indices};bias=tuple(sum(D(s.masses[i])*(factors[i]-1)*D(s.velocities[i][k]) for i in indices)/mass for k in range(3));velocities=list(s.velocities)
        for i in indices:velocities[i]=tuple(float(factors[i]*D(v)-bias[k]) if k<dimension else v for k,v in enumerate(s.velocities[i]))
        after_center=tuple(sum(D(s.masses[i])*D(velocities[i][k]) for i in indices)/mass for k in range(3));after=sum(D(s.masses[i])*sum((D(velocities[i][k])-after_center[k])**2 for k in range(dimension)) for i in indices)/2
        return tuple(velocities),tuple(float(factors[i]) for i in indices),float(after-before)


class ParticleHeatPhysics(TestCase):
    def test_100_digit_fields_groups_dimensions_and_momentum(self):
        s=fixture()
        for ids,dimension,fraction in product((None,(0,2)),(2,3),(.25,-.5)):
            before=heat_exchange(s,0.,ids=ids,dimension=dimension).thermal_before;energies=tuple(fraction*before*(i+1)/4 for i in range(4));r=particle_heat_exchange(s,energies,ids=ids,dimension=dimension);velocities,factors,change=literal(s,energies,ids,dimension)
            for row,expected in zip(r.state.velocities,velocities):
                for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=3e-17)
            for a,b in zip(r.factors,factors):self.assertAlmostEqual(a,b,delta=3e-16)
            self.assertAlmostEqual(r.actual_energy,change,delta=3e-18)
            for v in r.momentum_change:self.assertAlmostEqual(v,0.,delta=3e-17)

    def test_closed_field_not_sum_heat_uniform_equivalence_and_boost_dependence(self):
        s=State((0,1),(1.,)*2,((1.,1.,1.),(2.,1.,1.)),((1.,0.,0.),(-1.,0.,0.)));r=particle_heat_exchange(s,(3.,0.));self.assertEqual(r.factors,(2.,1.));self.assertEqual(r.mean_factor,1.5);self.assertEqual(r.state.velocities,((1.5,0.,0.),(-1.5,0.,0.)));self.assertEqual(r.actual_energy,1.25);self.assertEqual(r.requested_energy,3.);self.assertEqual(r.momentum_change,(0.,)*3)
        boosted=replace(s,velocities=((3.,0.,0.),(1.,0.,0.)));r=particle_heat_exchange(boosted,(3.,0.));self.assertEqual(r.actual_energy,5.25);self.assertEqual(r.state.velocities,((4.5,0.,0.),(-.5,0.,0.)))
        for energy in (0.,.5,-1.):self.assertEqual(particle_heat_exchange(s,(energy,)*2).state,heat_exchange(s,energy).state)
        r=particle_heat_exchange(s,(.5,)*2);self.assertAlmostEqual(r.actual_energy,.5,delta=3e-16);self.assertEqual(r.requested_energy,1.)
        r=particle_heat_exchange(s,(-1.,0.));self.assertEqual(r.state.velocities,((.5,0.,0.),(-.5,0.,0.)));self.assertEqual(r.actual_energy,-.75)

    def test_zero_fields_empty_zero_motion_and_overdraw(self):
        s=fixture();self.assertIs(particle_heat_exchange(s,(0.,)*4).state,s);self.assertIs(particle_heat_exchange(s,(1e-100,2e-100,3e-100,4e-100)).state,s);self.assertIs(particle_heat_exchange(s,(.1,)*4,ids=()).state,s);zero=replace(s,velocities=((.1,.2,.3),)*4);self.assertIs(particle_heat_exchange(zero,(0.,)*4).state,zero)
        for current,fields,options in ((zero,(.1,)*4,{}),(s,(-1.,)*4,{}),(s,(.1,)*4,dict(ids=(0,)))):
            with self.assertRaises(ValueError):particle_heat_exchange(current,fields,**options)

    def test_region_selection_order_and_inactive_components(self):
        s=fixture();region=BlockRegion((-1.,3.3,-1.,4.,-1.,4.));energies=(.0001,.0002,.0003,.0004);r=particle_heat_exchange(s,energies,region=region,dimension=2);selected=tuple(pid for pid,row in zip(s.ids,s.positions) if row[0]<=3.3);self.assertEqual(r,particle_heat_exchange(s,energies,ids=selected,dimension=2));order=(2,0,3,1);other=particle_heat_exchange(permuted(s,order),tuple(energies[i] for i in order),region=region,dimension=2);self.assertEqual(other.state.velocities,tuple(r.state.velocities[i] for i in order));self.assertEqual(other.actual_energy,r.actual_energy)
        for old,new in zip(s.velocities,r.state.velocities):self.assertEqual(old[2],new[2])

    def test_shape_spin_metadata_preserved(self):
        s=fixture();fields=(.0001,.0002,.0003,.0004);baseline=particle_heat_exchange(s,fields)
        for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,quaternions=((.7,.7,.2,0.),)*4,angular_momenta=((.01,.02,.03),)*4)):
            current=replace(s,**geometry,step=12);r=particle_heat_exchange(current,fields);self.assertEqual(r.state.velocities,baseline.state.velocities)
            for field in ('positions','step','cell','radii','angular_velocities','semiaxes','quaternions','angular_momenta','charges','removed_dof'):self.assertEqual(getattr(r.state,field),getattr(current,field))

    def test_dimensional_energies_scale_ratio_mass_overflow_and_rate_product(self):
        s=State((0,1),(1.,)*2,((1.,1.,1.),(2.,1.,1.)),((1e-150,0.,0.),(-1e-150,0.,0.)));r=particle_heat_exchange(s,(1e300,0.));self.assertAlmostEqual(r.thermal_after/2.5e299,1.,delta=5e-16)
        s=replace(s,masses=(1e308,)*2,velocities=((.1,0.,0.),(-.1,0.,0.)));before=heat_exchange(s,0.).thermal_before;fields=(.25*before,-.25*before);r=particle_heat_exchange(s,fields);velocities,factors,change=literal(s,fields);self.assertAlmostEqual(r.actual_energy/change,1.,delta=2e-14)
        for row,expected in zip(r.state.velocities,velocities):self.assertAlmostEqual(row[0],expected[0],delta=3e-17)
        s=replace(s,masses=(1.,)*2,velocities=((1.,0.,0.),(-1.,0.,0.)));r=particle_heat_rate_exchange(s,(1e308,0.),1e-308,every=3);self.assertAlmostEqual(r.requested_energies[0],3.,delta=9e-16);self.assertEqual(r.state.step,s.step)

    def test_invalid_fields_bounded_iterators_and_rate_controls(self):
        s=fixture()
        for fields in (None,(),(.1,),(.1,)*5,(True,0.,0.,0.),(float('nan'),0.,0.,0.)):
            with self.assertRaises(ValueError):particle_heat_exchange(s,fields)
        for options in (dict(ids=(99,)),dict(dimension=1),dict(max_atoms=3)):
            with self.assertRaises(ValueError):particle_heat_exchange(s,(0.,)*4,**options)
        for rates,dt,every in ((None,.1,1),((.1,)*4,0.,1),((.1,)*4,.1,0),((.1,)*4,.1,True),((.1,)*4,.1,10**1000)):
            with self.assertRaises(ValueError):particle_heat_rate_exchange(s,rates,dt,every=every)
        seen=[]
        def fields():
            for i in range(100):seen.append(i);yield 0.
        with self.assertRaises(ValueError):particle_heat_exchange(s,fields())
        self.assertEqual(len(seen),5)


@skipUnless(np is not None,'requires arrays extra')
class ParticleHeatContinuation(TestCase):
    def test_snapshot_fields_after_all_ensemble_restarts_are_exact(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        def observe(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities);r=particle_heat_exchange(current,(.0001,.0002,.0003,.0004));return r.state.velocities,r.factors,r.actual_energy,r.thermal_after,r.momentum_change
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,83)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual([observe(f) for f in after],[observe(f) for f in frames[3:]])

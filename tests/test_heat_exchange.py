"""Heat addition/removal, selected momentum and finite particle independence."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import isfinite,ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,BlockRegion,SphereRegion,heat_exchange,apply_heat,heat_rate_exchange
from tests.test_mofff import system
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():return replace(system(),masses=(1.,2.,3.,4.),cell=Cell((8.,9.,10.)))


def literal(s,energy,ids=None,dimension=3):
    with localcontext() as context:
        context.prec=100;D=Decimal;selected=set(s.ids if ids is None else ids);indices=tuple(i for i,pid in enumerate(s.ids) if pid in selected);velocities=list(s.velocities)
        if not indices:return 1.,0.,tuple(velocities)
        mass=sum(D(s.masses[i]) for i in indices);center=tuple(sum(D(s.masses[i])*D(s.velocities[i][k]) for i in indices)/mass for k in range(3));before=sum(D(s.masses[i])*sum((D(s.velocities[i][k])-center[k])**2 for k in range(dimension)) for i in indices)/2;target=before+D(energy);factor=(target/before).sqrt() if before else D(1)
        for i in indices:velocities[i]=tuple(float(center[k]+factor*(D(v)-center[k])) if k<dimension else v for k,v in enumerate(s.velocities[i]))
        return float(factor),float(before),tuple(velocities)


class HeatExchangePhysics(TestCase):
    def test_100_digit_heating_cooling_groups_dimensions_and_momentum(self):
        s=fixture()
        for ids,dimension,fraction in product((None,s.ids[::2]),(2,3),(0.,.25,-.5)):
            before=heat_exchange(s,0.,ids=ids,dimension=dimension).thermal_before;energy=fraction*before;actual=heat_exchange(s,energy,ids=ids,dimension=dimension);factor,thermal,velocities=literal(s,energy,ids,dimension);self.assertAlmostEqual(actual.factor,factor,delta=3e-16);self.assertAlmostEqual(actual.thermal_before,thermal,delta=2e-18);self.assertAlmostEqual(actual.actual_energy,energy,delta=3e-18)
            for row,target in zip(actual.state.velocities,velocities):
                for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=2e-17)
            for change in actual.momentum_change:self.assertAlmostEqual(change,0.,delta=3e-17)
            self.assertEqual(apply_heat(s,energy,ids=ids,dimension=dimension),actual.state)

    def test_complete_cooling_empty_zero_thermal_and_overdraw(self):
        original=fixture();tiny=heat_exchange(original,1e-100);self.assertIs(tiny.state,original);self.assertEqual(tiny.actual_energy,0.)
        s=State((0,1),(1.,)*2,((1.,1.,1.),(2.,1.,1.)),((1.,0.,0.),(-1.,0.,0.)));result=heat_exchange(s,-1.);self.assertEqual(result.factor,0.);self.assertEqual(result.thermal_after,0.);self.assertEqual(result.actual_energy,-1.);self.assertEqual(result.state.velocities,((0.,)*3,)*2)
        zero=replace(s,velocities=((.1,.2,.3),)*2);self.assertIs(heat_exchange(zero,0.).state,zero);self.assertIs(heat_exchange(s,0.,ids=()).state,s)
        for current,energy,ids in ((s,-2.,None),(zero,.1,None),(zero,-.1,None),(s,.1,()),(s,.1,(0,))):
            with self.assertRaises(ValueError):heat_exchange(current,energy,ids=ids)

    def test_shape_order_metadata_and_galilean_boost(self):
        s=fixture();energy=.0005;expected=heat_exchange(s,energy);order=(2,0,3,1);other=heat_exchange(permuted(s,order),energy);self.assertEqual(other.factor,expected.factor);self.assertEqual(other.thermal_after,expected.thermal_after);self.assertEqual(other.state.velocities,tuple(expected.state.velocities[i] for i in order));boost=(2.,-3.,4.);boosted=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,boost)) for row in s.velocities));shifted=heat_exchange(boosted,energy)
        for row,target in zip(shifted.state.velocities,expected.state.velocities):
            for a,v,b in zip(row,target,boost):self.assertAlmostEqual(a,v+b,delta=9e-16)
        for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,quaternions=((.7,.7,.2,0.),)*4,angular_momenta=((.01,.02,.03),)*4)):
            current=replace(s,**geometry,removed_dof=2);result=heat_exchange(current,energy);self.assertEqual(result.state.velocities,expected.state.velocities);self.assertEqual(result.state.removed_dof,2)
            for field in ('radii','angular_velocities','semiaxes','quaternions','angular_momenta','positions','charges'):self.assertEqual(getattr(result.state,field),getattr(current,field))

    def test_region_intersections_primary_wrapping_and_empty_region(self):
        s=fixture();region=BlockRegion((-1.,3.3,-1.,4.,-1.,4.));selected=tuple(pid for pid,row in zip(s.ids,s.positions) if row[0]<=3.3);actual=heat_exchange(s,.0001,region=region);expected=heat_exchange(s,.0001,ids=selected);self.assertEqual(actual.state,expected.state);self.assertEqual(actual.ids,selected);outside=SphereRegion((100.,100.,100.),1.);self.assertIs(heat_exchange(s,0.,region=outside).state,s)
        with self.assertRaises(ValueError):heat_exchange(s,.1,region=outside)
        wound=replace(s,positions=tuple((x+8.,y,z) for x,y,z in s.positions),cell=Cell((8.,9.,10.)));self.assertEqual(heat_exchange(wound,.0001,region=region).ids,selected)
        with self.assertRaises(ValueError):heat_exchange(wound,.0001,region=region,wrapped=False)

    def test_local_energy_large_boost_mass_sum_and_six_hundred_order_mass_ratios(self):
        origin=float(2**30);s=State((0,1),(1.,3.),((1.,1.,1.),(2.,1.,1.)),((origin-1.,0.,0.),(origin+1.,0.,0.)));actual=heat_exchange(s,1.5);self.assertEqual(actual.thermal_before,1.5);factor,energy,velocities=literal(s,1.5);self.assertEqual(actual.state.velocities,velocities);self.assertAlmostEqual(actual.thermal_after,3.,delta=12*ulp(origin));self.assertTrue(all(isfinite(v) for row in actual.state.velocities for v in row))
        s=replace(s,masses=(1e308,)*2,velocities=((.1,0.,0.),(-.1,0.,0.)));result=heat_exchange(s,2.5e305);factor,before,velocities=literal(s,2.5e305);self.assertAlmostEqual(result.thermal_before/before,1.,delta=4e-16);self.assertAlmostEqual(result.actual_energy/2.5e305,1.,delta=8e-16)
        s=replace(s,masses=(1e-300,1e300),velocities=((1e300,0.,0.),(0.,)*3));before=heat_exchange(s,0.).thermal_before;result=heat_exchange(s,.21*before);self.assertAlmostEqual(result.factor,1.1,delta=3e-16);self.assertAlmostEqual(result.actual_energy/(.21*before),1.,delta=3e-15);self.assertAlmostEqual(result.momentum_change[0],0.,delta=3e-16)

    def test_factored_scale_ratio_and_rate_interval_products(self):
        s=State((0,1),(1.,)*2,((1.,1.,1.),(2.,1.,1.)),((1e-150,0.,0.),(-1e-150,0.,0.)));result=heat_exchange(s,1e300);self.assertAlmostEqual(result.thermal_after/1e300,1.,delta=5e-16);self.assertTrue(all(isfinite(v) for row in result.state.velocities for v in row))
        s=replace(s,velocities=((1.,0.,0.),(-1.,0.,0.)));result=heat_rate_exchange(s,1e308,1e-308,every=3);self.assertAlmostEqual(result.requested_energy,3.,delta=9e-16);self.assertAlmostEqual(result.thermal_after,4.,delta=9e-16);self.assertEqual(result.state.step,s.step)

    def test_invalid_parameters_selection_and_bounded_iterators(self):
        s=fixture()
        for energy,params in ((True,{}),(float('nan'),{}),(.1,dict(ids=(99,))),(.1,dict(ids=(0,0))),(.1,dict(dimension=4)),(.1,dict(dimension=True)),(.1,dict(max_atoms=3)),(.1,dict(wrapped=1)),(.1,dict(step=-1))):
            with self.assertRaises(ValueError):heat_exchange(s,energy,**params)
        for rate,dt,every in ((float('inf'),.1,1),(.1,0.,1),(.1,.1,0),(.1,.1,True),(.1,.1,10**1000)):
            with self.assertRaises(ValueError):heat_rate_exchange(s,rate,dt,every=every)
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):heat_exchange(s,0.,ids=values(),max_atoms=3)
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class HeatExchangeContinuation(TestCase):
    def test_snapshot_exchange_after_all_ensemble_shape_restarts_is_exact(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        def observe(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities);result=heat_exchange(current,.0001,ids=(0,2));return result.state.velocities,result.factor,result.actual_energy,result.thermal_after,result.momentum_change
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual([observe(f) for f in after],[observe(f) for f in frames[3:]])

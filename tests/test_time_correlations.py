"""Time-origin counts, cross-pair direction, integration and transport scaling."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import time_correlations,correlation_integral,green_kubo_conductivity,heat_flux,Cell
from tests.test_heat_flux import fixture,fields

try:
    import numpy as np
except ImportError:
    np=None


def literal(rows,pairs,max_lag,*,prefactor=1.,demean=False):
    with localcontext() as context:
        context.prec=100;D=Decimal;data=tuple(tuple(map(D,row)) for row in rows);count=len(data);means=tuple(sum(row[k] for row in data)/count if demean else D(0) for k in range(len(data[0])));data=tuple(tuple(v-c for v,c in zip(row,means)) for row in data);result=[]
        for lag in range(max_lag+1):
            n=max(0,count-lag);result.append(tuple(float(D(prefactor)*sum(data[t][i]*data[t+lag][j] for t in range(n))/n) if n else 0. for i,j in pairs))
        return tuple(result)


def integral_literal(correlation,*,prefactor=1.,denominator=()):
    with localcontext() as context:
        context.prec=100;D=Decimal;result=[]
        for end in range(len(correlation.values)):
            row=[]
            for column in range(len(correlation.pairs)):
                value=sum((D(correlation.values[i-1][column])+D(correlation.values[i][column]))*D(correlation.sample_interval)/2 for i in range(1,end+1))*D(prefactor)
                for divisor in denominator:value/=D(divisor)
                row.append(float(value))
            result.append(tuple(row))
        return tuple(result)


class TimeCorrelationPhysics(TestCase):
    def test_100_digit_every_pair_mode_prefactor_and_centering(self):
        rows=((1.,2.,-1.),(2.,-3.,4.),(-2.,.5,3.),(.25,1.,-2.),(-1.,4.,2.));modes=('auto','upper','lower','auto/upper','auto/lower','full','first')
        for mode,demean,prefactor in product(modes,(False,True),(0.,.4,-.4)):
            actual=time_correlations(rows,max_lag=6,pairs=mode,demean=demean,prefactor=prefactor,sample_interval=.2);expected=literal(rows,actual.pairs,6,prefactor=prefactor,demean=demean);self.assertEqual(actual.counts,(5,4,3,2,1,0,0));self.assertEqual(actual.times,tuple(.2*i for i in range(7)))
            for row,target in zip(actual.values,expected):
                for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=9e-16)
            self.assertEqual(actual.values[-1],(0.,)*len(actual.pairs))

    def test_cross_pair_direction_source_order_and_scalar_empty_pairs(self):
        rows=((1.,10.,100.),(2.,20.,200.),(3.,30.,300.));upper=time_correlations(rows,max_lag=1,pairs='upper');lower=time_correlations(rows,max_lag=1,pairs='lower');self.assertEqual(upper.pairs,((0,1),(0,2),(1,2)));self.assertEqual(lower.pairs,((1,0),(2,0),(2,1)));self.assertEqual(time_correlations(rows,pairs='first').pairs,((0,0),(0,1),(0,2)))
        directional=((1.,0.),(0.,2.),(3.,0.));result=time_correlations(directional,max_lag=1,pairs='full');self.assertEqual(result.values[1][1],1.);self.assertEqual(result.values[1][2],3.)
        self.assertEqual(time_correlations((1.,2.,3.),max_lag=2).values,((14/3,),(4.,),(3.,)));self.assertEqual(time_correlations((1.,2.,3.),pairs='upper').values,((),(),()))

    def test_local_demeaning_preserves_offsets_and_factored_product_ranges(self):
        origin=float(2**45);data=(origin,origin+.5,origin+1.,origin+1.5);actual=time_correlations(data,max_lag=3,demean=True);plain=time_correlations((0.,.5,1.,1.5),max_lag=3,demean=True);self.assertEqual(actual.values,plain.values);self.assertEqual(actual.centers,(origin+.75,));self.assertEqual(time_correlations((1e308,)*4,demean=True).values,((0.,),)*4)
        for value,prefactor in ((1e200,1e-200),(1e-200,1e200),(1e154,1.),(1.,1e308)):
            rows=((value,),)*9;actual=time_correlations(rows,max_lag=3,prefactor=prefactor);expected=literal(rows,actual.pairs,3,prefactor=prefactor)
            for row,target in zip(actual.values,expected):self.assertAlmostEqual(row[0]/target[0],1.,delta=5e-16)
        rows=tuple((1e308,2. if i%2==0 else -2.) for i in range(9));actual=time_correlations(rows,max_lag=0,pairs='upper');expected=literal(rows,actual.pairs,0);self.assertAlmostEqual(actual.values[0][0]/expected[0][0],1.,delta=4e-16)

    def test_cumulative_trapezoids_include_interval_and_do_not_overflow_endpoints(self):
        rows=((1.,2.),(2.,3.),(-1.,4.),(.5,-2.),(3.,1.));correlation=time_correlations(rows,max_lag=4,pairs='full',sample_interval=.2);actual=correlation_integral(correlation,prefactor=.4);expected=integral_literal(correlation,prefactor=.4);self.assertEqual(actual.times,correlation.times);self.assertEqual(actual.values[0],(0.,)*4)
        for row,target in zip(actual.values,expected):
            for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=2e-16)
        correlation=time_correlations((1e154,)*3,max_lag=1,sample_interval=1e-300);result=correlation_integral(correlation);self.assertAlmostEqual(result.values[1][0]/1e8,1.,delta=5e-16)
        with self.assertRaises(ValueError):correlation_integral(time_correlations((1.,),max_lag=1))

    def test_extensive_density_green_kubo_equivalence_isotropic_and_two_dimensions(self):
        rows=((1.,2.,3.),(2.,3.,1.),(-1.,4.,2.),(.5,-2.,3.),(3.,1.,-1.));volume=8.;correlation=time_correlations(rows,max_lag=4,pairs='full',sample_interval=.2);result=green_kubo_conductivity(correlation,.4,volume,boltzmann=.5);density=time_correlations(tuple(tuple(v/volume for v in row) for row in rows),max_lag=4,pairs='full',sample_interval=.2);other=green_kubo_conductivity(density,.4,volume,boltzmann=.5,extensive=False);self.assertEqual(result.values,other.values);expected=integral_literal(correlation,denominator=(.5,.4,.4,volume))
        for row,target in zip(result.values,expected):
            for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=8e-16)
        for row,value in zip(result.values,result.isotropic):self.assertAlmostEqual(value,(row[0]+row[4]+row[8])/3,delta=4e-16)
        plane=green_kubo_conductivity(correlation,.4,volume,dimension=2);self.assertEqual(plane.pairs,((0,0),(0,1),(1,0),(1,1)));self.assertEqual(plane.dimension,2);self.assertEqual(len(plane.isotropic),5)
        partial=green_kubo_conductivity(time_correlations(rows,pairs='upper'),.4,volume);self.assertIsNone(partial.isotropic)

    def test_conductivity_scaling_precedes_unrepresentable_integral_and_temperature_square(self):
        correlation=time_correlations(((1e154,)*3,)*3,max_lag=1,sample_interval=1e308)
        with self.assertRaises(ValueError):correlation_integral(correlation)
        actual=green_kubo_conductivity(correlation,1e200,1e200);self.assertTrue(all(v>0 for v in actual.values[-1]));expected=integral_literal(correlation,denominator=(1.,1e200,1e200,1e200))
        for a,b in zip(actual.values[-1],expected[-1]):self.assertAlmostEqual(a/b,1.,delta=7e-16)

    def test_invalid_shapes_pairs_budgets_uniform_grid_and_bounded_inputs(self):
        for values,options in (((),{}),((True,),{}),(((1.,2.),(1.,)),{}),((1.,2.),dict(max_lag=-1)),((1.,2.),dict(max_lag=True)),((1.,2.),dict(pairs='bad')),((1.,2.),dict(sample_interval=0.)),((1.,2.),dict(prefactor=float('inf'))),((1.,2.),dict(demean=1)),(((1.,2.),)*3,dict(pairs=((0,2),))),(((1.,2.),)*3,dict(pairs=((0,1),(0,1)))),(((1.,2.),)*3,dict(max_columns=1)),(((1.,2.),)*3,dict(pairs='full',max_pairs=3)),((1.,)*3,dict(max_lag=3,max_lags=3)),(((1.,2.),)*10,dict(pairs='full',max_products=10))):
            with self.assertRaises(ValueError):time_correlations(values,**options)
        valid=time_correlations(((1.,2.,3.),)*4)
        for kwargs in (dict(temperature=0.),dict(volume=0.),dict(boltzmann=0.),dict(extensive=1),dict(conversion=-1.),dict(dimension=True),dict(dimension=4)):
            arguments=dict(temperature=.4,volume=8.);arguments.update(kwargs)
            with self.assertRaises(ValueError):green_kubo_conductivity(valid,**arguments)
        for changed in (replace(valid,times=(0.,1.,3.,4.)),replace(valid,values=((1.,),)*4)):
            with self.assertRaises(ValueError):correlation_integral(changed)
        with self.assertRaises(ValueError):correlation_integral(valid,max_products=1)
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):time_correlations(values(),max_samples=3)
        self.assertEqual(len(seen),4)
        seen=[]
        with self.assertRaises(ValueError):time_correlations((values(),),max_columns=3)
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class TimeCorrelationContinuation(TestCase):
    def test_retained_prefix_and_checkpoint_tail_reproduce_series_integrals_and_transport(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();pe,stress=fields(s,9)
        def observe(frame):return heat_flux(replace(s,velocities=frame.velocities),pe,stress).total
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=8,pressure=True,**geometry,**controls));series=tuple(map(observe,frames));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));restored=series[:3]+tuple(map(observe,after));self.assertEqual(restored,series);a=time_correlations(series,max_lag=4,pairs='full',sample_interval=.0001,demean=True);b=time_correlations(restored,max_lag=4,pairs='full',sample_interval=.0001,demean=True);self.assertEqual(a,b);self.assertEqual(correlation_integral(a),correlation_integral(b));self.assertEqual(green_kubo_conductivity(a,.1,512.),green_kubo_conductivity(b,.1,512.))

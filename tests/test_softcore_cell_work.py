"""Finite affine work despite force underflow, and exact bounded accumulation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from fractions import Fraction
from math import copysign,hypot
from random import Random
from unittest import TestCase
from unittest.mock import patch

from matterweave import (Cell,State,evaluate,pressure_tensor,RadialMixture,PeriodicImages,
    SoftCoreLennardJones,SoftCoreClass2LennardJones,SoftCoreCharmmLennardJones,
    SoftCoreCoulomb,SoftCoreEwaldReal,SoftCoreMorse,GapsysLennardJones,
    GapsysClass2LennardJones,GapsysCoulomb)
from matterweave.softcore_accumulation import _WorkSum,_AmbiguousSum


def controls():
    r=1e150;sigma=1e100
    values=[(SoftCoreLennardJones(1.,sigma,1.,cutoff=1.5*r),r),
        (SoftCoreClass2LennardJones(1.,sigma,1.,cutoff=1.5*r),r),
        (SoftCoreCharmmLennardJones(1.,sigma,1.,inner=1.1*r,cutoff=1.5*r),r),
        (GapsysLennardJones(epsilon=1.,sigma=sigma,activation=0.,cutoff=1.5*r),r),
        (GapsysClass2LennardJones(epsilon=1.,sigma=sigma,activation=0.,cutoff=1.5*r),r)]
    r=1e200;values.extend(((SoftCoreCoulomb(1.,cutoff=1.5*r),r),
        (SoftCoreEwaldReal(1.,screening=0.,cutoff=1.5*r),r),
        (GapsysCoulomb(0.,cutoff=1.5*r),r),
        (SoftCoreMorse(depth=1e-200,alpha=1e-200,length=0.,activation=1.,cutoff=1.5*r),r)))
    return values


def oracle(p,distance):
    with localcontext() as ctx:
        ctx.prec=2000;D=Decimal;r=D(distance)
        def raw(x):
            if isinstance(p,SoftCoreMorse):
                t=(D(p.alpha)*(D(p.length)-x)).exp();return D(p.depth)*(t*t-2*t),2*D(p.depth)*D(p.alpha)*x*t*(t-1)
            if getattr(p,'uses_charges',False):return D(1)/x,D(1)/x
            s=D(p.sigma)/x
            if isinstance(p,(SoftCoreClass2LennardJones,GapsysClass2LennardJones)):energy=2*s**9-3*s**6;work=18*(s**9-s**6)
            else:energy=4*(s**12-s**6);work=24*(2*s**12-s**6)
            if isinstance(p,SoftCoreCharmmLennardJones):
                c=D(p.cutoff);i=D(p.inner)
                if x>=c:return D(0),D(0)
                if x>i:
                    switch=(c*c-x*x)**2*(c*c+2*x*x-3*i*i)/(c*c-i*i)**3;slope=12*x*(c*c-x*x)*(i*i-x*x)/(c*c-i*i)**3;work=switch*work-x*slope*energy;energy*=switch
            return energy,work
        energy,work=raw(r)
        if p.cutoff_mode!='none':
            edge,edge_work=raw(D(p.cutoff));energy-=edge
            if p.cutoff_mode=='force_shift':energy+=(r-D(p.cutoff))*edge_work/D(p.cutoff);work-=r*edge_work/D(p.cutoff)
        return float(energy),float(work)


class SoftCoreCellWork(TestCase):
    def test_normal_force_sums_match_exact_rationals_bit_for_bit(self):
        from matterweave.softcore_accumulation import _evaluate_softcore
        pairs=[SoftCoreLennardJones(.2,1.1,.7,cutoff=4.),
               SoftCoreClass2LennardJones(.2,1.1,.7,cutoff=4.),
               SoftCoreCharmmLennardJones(.2,1.1,.7,inner=2.,cutoff=4.),
               SoftCoreCoulomb(.7,cutoff=4.),SoftCoreEwaldReal(.7,screening=.2,cutoff=4.),
               SoftCoreMorse(.2,1.1,1.,.7,cutoff=4.),
               GapsysLennardJones(.2,1.1,.3,cutoff=4.),
               GapsysClass2LennardJones(.2,1.1,.3,cutoff=4.),GapsysCoulomb(.3,cutoff=4.)]
        rng=Random(81);positions=tuple(tuple(rng.uniform(-1,1) for _ in range(3)) for _ in range(12))
        state=State(tuple(range(12)),(1.,)*12,positions,((0.,)*3,)*12,charges=tuple(rng.uniform(-1,1) for _ in range(12)))
        for pair in pairs:
            with self.subTest(pair=type(pair).__name__):
                first=[0.]*6;last=[0.]*6
                exact=_evaluate_softcore(pair,state,first,exact=True);bounded=_evaluate_softcore(pair,state,last)
                self.assertEqual(exact.energy.hex(),bounded.energy.hex())
                self.assertEqual([[v.hex() for v in row] for row in exact.forces],[[v.hex() for v in row] for row in bounded.forces])
                self.assertEqual([v.hex() for v in first],[v.hex() for v in last])

    def test_uniform_typed_and_image_pressure_in_all_cutoff_modes(self):
        for (base,r),mode in ((row,mode) for row in controls() for mode in ('none','energy_shift','force_shift')):
            p=replace(base,cutoff_mode=mode);s=State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((4*r,1e-100,1e-100),periodic=(False,)*3),charges=(1.,1.));energy,work=oracle(p,r)
            for model in (p,RadialMixture(((1,1,p),)),PeriodicImages(p),PeriodicImages(RadialMixture(((1,1,p),)))):
                a=evaluate(s,[model],virial=True);self.assertAlmostEqual(a.energy/energy,1.,delta=4e-15);self.assertAlmostEqual(a.virial[0]/work,1.,delta=4e-15);self.assertEqual(a.forces,((0.,)*3,)*2);self.assertAlmostEqual(pressure_tensor(s,a).xx/(work/s.cell.volume),1.,delta=5e-15)

    def test_off_diagonal_work_is_contracted_before_force_rounding(self):
        for p,r in controls():
            delta=(.6*r,.8*r,0.);distance=hypot(*delta);energy,work=oracle(p,distance);s=State((0,1),(1.,1.),((0.,)*3,delta),((0.,)*3,)*2,Cell((4*r,)*3,periodic=(False,)*3),charges=(1.,1.))
            for model in (p,RadialMixture(((1,1,p),)),PeriodicImages(RadialMixture(((1,1,p),)))):
                a=evaluate(s,[model],virial=True)
                for index,(x,y) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                    expected=work*(delta[x]/distance)*(delta[y]/distance)
                    if expected:self.assertAlmostEqual(a.virial[index]/expected,1.,delta=5e-15)
                    else:self.assertEqual(a.virial[index],0.)

    def test_affine_energy_derivative_checks_the_nonzero_work(self):
        for p,r in controls():
            s=State((0,1),(1.,1.),((0.,)*3,(r,0.,0.)),((0.,)*3,)*2,charges=(1.,1.));a=evaluate(s,[p],virial=True);h=1e-4;values=[evaluate(replace(s,positions=((0.,)*3,(r*(1+sign*h),0.,0.))),[p]).energy for sign in (-1,1)];finite_difference=-(values[1]-values[0])/(2*h);self.assertNotEqual(a.virial[0],0.);self.assertAlmostEqual(finite_difference/a.virial[0],1.,delta=2e-7)


class CertifiedWorkSum(TestCase):
    def test_signed_zero_and_fallback_before_mutating_existing_tally(self):
        tiny=_WorkSum();tiny+=Fraction(-1,10**340)
        self.assertEqual(copysign(1.,tiny.rounded(preserve_zero_sign=True)),-1.)
        from matterweave.softcore_accumulation import _evaluate_softcore
        state=State((0,1),(1.,1.),((0.,0.,0.),(1.3,.2,.1)),((0.,)*3,)*2)
        pair=SoftCoreLennardJones(.2,1.1,.7,cutoff=2.5)
        expected_tally=[1.,2.,3.,4.,5.,6.];tally=expected_tally.copy()
        expected=_evaluate_softcore(pair,state,expected_tally,exact=True)
        with patch.object(_WorkSum,'rounded',side_effect=_AmbiguousSum):
            actual=_evaluate_softcore(pair,state,tally)
        self.assertEqual(actual,expected);self.assertEqual(tally,expected_tally)

    def test_exact_rounding_for_random_rationals_and_cancellation(self):
        rng=Random(180);values=[Fraction(rng.randrange(-10**20,10**20),rng.randrange(1,10**15)) for _ in range(1000)];values.extend((Fraction(10**300),-Fraction(10**300),Fraction(1,10**400)))
        total=_WorkSum()
        for value in values:total+=value
        self.assertEqual(total.rounded(),float(sum(values,Fraction(0))))
        tiny=_WorkSum();tiny+=Fraction(-1,10**400);self.assertEqual(tiny.rounded(),0.)

    def test_ambiguous_midpoint_requests_the_exact_fallback(self):
        total=_WorkSum();total+=Fraction(1,3);total+=Fraction(1)+Fraction(1,2**53)-Fraction(1,3)
        with self.assertRaises(_AmbiguousSum):total.rounded()

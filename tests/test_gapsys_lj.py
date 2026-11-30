"""Independent Gapsys 12-6/9-6 laws, transition work and complete phase."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import GapsysLennardJones,GapsysClass2LennardJones,RadialMixture,PeriodicImages,SpecialBonds,State,Cell,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_berendsen_pressure import system
from tests.test_softcore_lj import continuation

try:
    import numpy as np
except ImportError:
    np=None

CLASSES=(GapsysLennardJones,GapsysClass2LennardJones)


def oracle(p,r,precision=120,weight=1.):
    with localcontext() as ctx:
        ctx.prec=precision;D=Decimal;radius=D(r);sigma=D(p.sigma);epsilon=D(p.epsilon)*D(weight);lam=D(p.activation);m=12 if type(p) is GapsysLennardJones else 9;coefficients=((12,D(4)),(6,D(-4))) if m==12 else ((9,D(2)),(6,D(-3)));factor=D(26)/7 if m==12 else D(100)/49;inner=D(p.smoothing)*sigma*((factor*lam)**(D(1)/6) if lam else D(0))
        if not epsilon:return 0.,0.,0.
        if radius>=inner:
            e=sum(c*(sigma/radius)**n for n,c in coefficients);f=sum(n*c*(sigma/radius)**n/radius for n,c in coefficients);return float(epsilon*e),float(epsilon*f),0.
        delta=radius-inner;e=f=d=D(0)
        for n,c in coefficients:
            base=c*(sigma/inner)**n;first=-n*base/inner;second=n*(n+1)*base/inner**2;third=-n*(n+1)*(n+2)*base/inner**3;e+=base+first*delta+second*delta*delta/2;f-=first+second*delta;d+=third*delta*delta*inner/(12*lam)
        return float(epsilon*e),float(epsilon*f),float(epsilon*d)


def stationary_controls():
    """Exact rational stationary separations at extreme dimensional scales."""
    from fractions import Fraction
    from math import ldexp
    records=[]
    for cls,num,den in ((GapsysLennardJones,39,32),(GapsysClass2LennardJones,35,32)):
        if cls is GapsysLennardJones:
            activation=Fraction(7,26)*Fraction(num,den)**6;sigma=26*den**6-7*num**6;distance=Fraction(num,den)*(28*den**6-8*num**6)
        else:
            activation=Fraction(49,100)*Fraction(num,den)**6;sigma=10*den**3-7*num**3;distance=Fraction(num,den)*(11*den**3-8*num**3)
        p=cls(epsilon=1e300,sigma=ldexp(sigma,-1000),activation=float(activation),smoothing=1.);r=ldexp(float(distance),-1000);inner=Fraction(p.sigma)*Fraction(num,den);radius=Fraction(r)
        if cls is GapsysLennardJones:
            s6=(Fraction(p.sigma)/inner)**6;numerator=4*inner*(7*s6-2)-radius*(26*s6-7)
        else:
            s3=(Fraction(p.sigma)/inner)**3;numerator=inner*(11*s3-8)-radius*(10*s3-7)
        if numerator:raise AssertionError('stationary control must have exactly zero radial force')
        records.append((p,r))
    return tuple(records)


class GapsysLJLaw(TestCase):
    def test_independent_laws_and_activation_derivatives(self):
        for cls,lam,smoothing,r in product(CLASSES,(0.,.01,.3,1.),(.5,.85,1.),(.1,.7,1.,1.5,3.)):
            p=cls(.2,1.1,lam,smoothing);expected=oracle(p,r)
            for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected):self.assertAlmostEqual(a/max(1.,abs(b)),b/max(1.,abs(b)),delta=4e-16)
        for cls in CLASSES:
            p=cls(.2,1.1,.3,.85);h=1e-6
            for r in (.1,.7,1.5):
                self.assertAlmostEqual(p.radial(r)[1],-(p.radial(r+h)[0]-p.radial(r-h)[0])/(2*h),delta=3e-8);self.assertAlmostEqual(p.activation_derivative(r),(replace(p,activation=p.activation+h).radial(r)[0]-replace(p,activation=p.activation-h).radial(r)[0])/(2*h),delta=3e-8)

    def test_transition_continuity_endpoint_and_chargeless_cusp(self):
        for cls in CLASSES:
            p=cls(activation=0.);r=1.1;expected=oracle(p,r);self.assertEqual(p.radial(r),expected[:2]);self.assertEqual(p.activation_derivative(r),0.)
            with self.assertRaises(ValueError):p.radial(0.)
            p=cls();edge=p.inner_radius();h=1e-6;left=p.radial(edge-h);right=p.radial(edge+h);center=p.radial(edge);self.assertAlmostEqual(left[0]-right[0],2*h*center[1],delta=1e-8);self.assertAlmostEqual(p.activation_derivative(edge),0.,delta=1e-25)
            # One-sided curvature estimates have a first-order truncation error.
            step=h/100;left_slope=(center[1]-p.radial(edge-step)[1])/step;right_slope=(p.radial(edge+step)[1]-center[1])/step;scale=max(1.,abs(left_slope));self.assertAlmostEqual(left_slope/scale,right_slope/scale,delta=2e-7)
            s=State((0,1),(1.,1.),((0.,)*3,)*2,((0.,)*3,)*2)
            with self.assertRaisesRegex(ValueError,'overlapping'):evaluate(s,(p,))
            self.assertEqual(evaluate(s,(replace(p,epsilon=0.),)).energy,0.)
            for options in (dict(epsilon=-1.),dict(sigma=0.),dict(activation=-.1),dict(activation=1.1),dict(smoothing=0.),dict(max_pairs=0)):
                with self.assertRaises(ValueError):cls(**options)

    def test_dimensional_powers_and_weights(self):
        for cls in CLASSES:
            for p,r in ((cls(epsilon=1e-300,sigma=1e-180,activation=0.),1e-200),(cls(epsilon=1e300,sigma=1e200),1e200),(cls(epsilon=1e-200,sigma=1e-200),1e-201)):
                expected=oracle(p,r,2000)
                for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected):self.assertAlmostEqual(a/b if b else a,1. if b else 0.,delta=4e-16)
            s=State((0,1),(1.,1.),((0.,0.,0.),(1e-200,0.,0.)),((0.,)*3,)*2);p=cls(epsilon=1e-300,sigma=1e-180,activation=0.);a=evaluate(s,(p,),virial=True);b=evaluate(s,(RadialMixture(((1,1,p),)),),virial=True);self.assertEqual(a.energy,b.energy);self.assertEqual(a.forces,b.forces)

    def test_exact_stationary_forces_survive_extreme_core_scaling(self):
        for p,r in stationary_controls():
            expected=oracle(p,r,2000);self.assertEqual(p.radial(r)[1],0.)
            for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected):self.assertAlmostEqual(a/b if b else a,1. if b else 0.,delta=4e-16)
        p=GapsysClass2LennardJones(epsilon=1e300,activation=121/4096,smoothing=2.);self.assertEqual(p.activation_derivative(.7),0.)

    def test_conservative_cell_work_molecular_tables_images_and_specs(self):
        s=replace(system(),types=(1,)*4);h=1e-6
        for cls,mode in product(CLASSES,('none','energy_shift','force_shift')):
            p=cls(.2,1.1,.3,.85,cutoff=3.5,cutoff_mode=mode);a=evaluate(s,(p,),virial=True)
            for i,k in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    rows=[list(row) for row in s.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(s,positions=rows),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][k],-(values[1]-values[0])/(2*h),delta=3e-10)
            for index,(x,y) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[x] if k==y else v for k,v in enumerate(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual(a.virial[index],-(values[1]-values[0])/(2*h),delta=3e-10)
            graph=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.3,.6,.9));table=RadialMixture(((1,1,p),),special_bonds=graph);a=evaluate(s,(replace(p,special_bonds=graph),));b=evaluate(s,(table,));self.assertAlmostEqual(a.energy,b.energy,delta=3e-16)
            for model in (p,table,PeriodicImages(p)):self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)


@skipUnless(np is not None,'NumPy is optional')
class GapsysLJDynamics(TestCase):
    def test_shapes_ensembles_and_complete_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        s=system()
        for cls,shape,bath in product(CLASSES,('point','sphere','body'),('nve','nvt','npt','langevin')):
            p=cls(.2,1.1,.3,.85,cutoff=3.5);extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if shape=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4) if shape=='body' else {};controls=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.01,.3,719)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.001,steps=6,pressure=True,**extra,**controls))
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=2)

    def test_deleted_protocol_and_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        s=system()
        for style,dictionary in product(('gapsys_lj','gapsys_class2'),(False,True)):
            with TemporaryDirectory() as tmp:
                params=dict(epsilon=.2,sigma=1.1,activation=.3,smoothing=.85,cutoff=3.5);entries={style:params} if dictionary else [dict(params,style=style)];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(Path(tmp)/'phase.npz',frames,mid=2,protocol=True)

"""Independent CHARMM-switched soft cores, smooth joins and physical continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import SoftCoreCharmmLennardJones,SoftCoreLennardJones,RadialMixture,PeriodicImages,SpecialBonds,State,Cell,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_berendsen_pressure import system
from tests.test_softcore_lj import continuation

try:
    import numpy as np
except ImportError:
    np=None


def oracle(p,r,precision=120):
    with localcontext() as ctx:
        ctx.prec=precision;D=Decimal;r=D(r);lam=D(p.activation);n=D(p.exponent);a=D(p.softness);epsilon=D(p.epsilon);sigma=D(p.sigma);inner=D(p.inner);outer=D(p.cutoff)
        if r>=outer or not epsilon:return 0.,0.,0.
        b=(r/sigma)**6;den=a*(1-lam)**2+b;scale=(lam.ln()*n).exp() if lam else D(0);e=4*epsilon*(1/den**2-1/den);f=24*epsilon*b*(2-den)/(r*den**3) if r else D(0);switch=D(1);slope=D(0)
        if r>inner:
            switch=(outer**2-r**2)**2*(outer**2+2*r**2-3*inner**2)/(outer**2-inner**2)**3;slope=12*r*(outer**2-r**2)*(inner**2-r**2)/(outer**2-inner**2)**3
        if lam:derivative=scale*4*epsilon*(n*(1-den)*den+2*a*lam*(1-lam)*(2-den))/(lam*den**3)
        elif n==1:derivative=e
        elif n>1:derivative=D(0)
        else:raise ValueError('activation derivative diverges')
        return float(scale*e*switch),float(scale*(f*switch-e*slope)),float(derivative*switch)


def range_controls():
    return ((SoftCoreCharmmLennardJones(epsilon=1e308,sigma=10.,activation=1.,inner=.5,cutoff=1.),nextafter(1.,0.)),(SoftCoreCharmmLennardJones(epsilon=1e-300,sigma=1e-180,activation=1.),1e-200),(SoftCoreCharmmLennardJones(epsilon=1e300,sigma=1e200,activation=.3,inner=5e199,cutoff=2e200),1e200))


class SoftCoreCharmmLaw(TestCase):
    def test_independent_switch_and_activation_derivative(self):
        for lam,n,soft,r in product((0.,.2,.7,1.),(.5,1.,2.),(0.,.5),(.1,1.,2.,2.7,3.2,3.5,4.)):
            p=SoftCoreCharmmLennardJones(.2,1.1,lam,n,soft,cutoff=3.5,inner=2.5)
            if not lam and n<1:
                if r<p.cutoff:
                    with self.assertRaises(ValueError):p.activation_derivative(r)
                continue
            expected=oracle(p,r)
            for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected):self.assertAlmostEqual(a/max(1.,abs(b)),b/max(1.,abs(b)),delta=5e-16)
        p=SoftCoreCharmmLennardJones(.2,1.1,.3,cutoff=3.5,inner=2.5);h=1e-6
        for r in (.7,2.7,3.2):
            self.assertAlmostEqual(p.radial(r)[1],-(p.radial(r+h)[0]-p.radial(r-h)[0])/(2*h),delta=3e-10);self.assertAlmostEqual(p.activation_derivative(r),(replace(p,activation=.3+h).radial(r)[0]-replace(p,activation=.3-h).radial(r)[0])/(2*h),delta=3e-10)

    def test_smooth_joins_overlap_and_invalid_inner_cutoffs(self):
        p=SoftCoreCharmmLennardJones(.2,1.1,.3,cutoff=3.5,inner=2.5);base=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5)
        for r in (0.,1.,2.5):self.assertEqual(p.radial(r),base.radial(r))
        for r in (3.5,4.,1e300):self.assertEqual(p.radial(r),(0.,0.));self.assertEqual(p.activation_derivative(r),0.)
        h=1e-7
        for r in (p.inner,p.cutoff):
            a=p.radial(r-h);b=p.radial(r+h)
            for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=2e-8)
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((0.,)*3,)*2);self.assertEqual(evaluate(s,[p]).forces,((0.,)*3,)*2)
        with self.assertRaises(ValueError):evaluate(s,[replace(p,activation=1.)])
        for options in (dict(inner=-1.),dict(inner=2.5),dict(inner=3.),dict(inner=True)):
            with self.assertRaises(ValueError):SoftCoreCharmmLennardJones(**options)

    def test_switched_finite_products_and_dimensional_powers(self):
        for p,r in range_controls():
            expected=oracle(p,r,2000)
            for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected):self.assertAlmostEqual(a/b if b else a,1. if b else 0.,delta=5e-16)
        p,r=range_controls()[0]
        with self.assertRaises(ValueError):SoftCoreLennardJones(p.epsilon,p.sigma,p.activation).radial(r)
        self.assertGreater(p.radial(r)[0],0.)

    def test_cartesian_cell_work_tables_images_and_checkpoint_specs(self):
        s=replace(system(),types=(1,)*4);h=1e-6;graph=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.3,.6,.9),coul=(.9,.8,.7));p=SoftCoreCharmmLennardJones(.2,1.1,.3,cutoff=3.5,inner=2.);a=evaluate(s,[p],virial=True)
        for i,k in product(range(4),range(3)):
            values=[]
            for sign in (-1,1):
                positions=[list(row) for row in s.positions];positions[i][k]+=sign*h;values.append(evaluate(replace(s,positions=positions),[p]).energy)
            self.assertAlmostEqual(a.forces[i][k],-(values[1]-values[0])/(2*h),delta=3e-10)
        for index,(x,y) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            values=[]
            for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[x] if k==y else v for k,v in enumerate(row)) for row in s.positions)),[p]).energy)
            self.assertAlmostEqual(a.virial[index],-(values[1]-values[0])/(2*h),delta=3e-10)
        model=replace(p,special_bonds=graph);table=RadialMixture(((1,1,p),),special_bonds=graph);self.assertAlmostEqual(evaluate(s,[model]).energy,evaluate(s,[table]).energy,delta=2e-17)
        for model in (p,table,PeriodicImages(p)):self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)


@skipUnless(np is not None,'NumPy is optional')
class SoftCoreDynamics(TestCase):
    def test_point_sphere_body_full_phase_and_baths(self):
        from matterweave.array_md import periodic_md
        from matterweave import NoseHoover,Langevin,IsotropicNPT
        s=system();p=SoftCoreCharmmLennardJones(.2,1.1,.3,cutoff=3.5)
        for shape,bath in product(('point','sphere','body'),('nve','nvt','npt','langevin')):
            geometry=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if shape=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4) if shape=='body' else {};control=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.01,.3,719)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.001,steps=6,pressure=True,**geometry,**control))
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=2)

    def test_deleted_protocol_input_and_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        s=system()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(epsilon=.2,sigma=1.1,activation=.3,exponent=2.,softness=.5,cutoff=3.5);entries=dict(softcore_charmm_lj=params) if dictionary else [dict(params,style='softcore_charmm_lj')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(Path(tmp)/'phase.npz',frames,mid=2,protocol=True)

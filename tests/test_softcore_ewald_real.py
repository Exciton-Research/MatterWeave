"""Independent screened soft cores, molecular corrections, work and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from fractions import Fraction
from itertools import product
import json
from math import sqrt,pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import SoftCoreEwaldReal,SoftCoreCoulomb,EwaldReal,RadialMixture,PeriodicImages,SpecialBonds,State,Cell,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_berendsen_pressure import system
from tests.test_softcore_lj import continuation

try:
    import numpy as np
except ImportError:
    np=None

from decimal import Decimal,localcontext

PI='3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798214808651328230664709384460955'


def oracle(p,r,first_charge=1.,second_charge=1.,weight=1.,precision=120):
    with localcontext() as ctx:
        ctx.prec=precision;D=Decimal;x=D(p.screening)*D(r);root_pi=D(PI).sqrt();r=D(r);a=D(p.softness);lam=D(p.activation);den=a*(1-lam)**2+r*r;pref=D(p.coupling)*D(first_charge)*D(second_charge)/D(p.dielectric);power=D(p.exponent);scale=(power*lam.ln()).exp() if lam else D(0)
        if x<4:
            term=total=x
            for i in range(1,10000):
                term*=-x*x/i;value=term/(2*i+1);new=total+value
                if new==total:break
                total=new
            coefficient=D(weight)-2*total/root_pi
        else:
            if x<20:raise ValueError('independent oracle uses the Taylor or asymptotic range')
            term=total=D(1);last=abs(term)
            for i in range(1,2000):
                term*=-(2*i-1)/(2*x*x)
                if abs(term)>last:break
                new=total+term
                if new==total:break
                total=new;last=abs(term)
            coefficient=(-x*x).exp()*total/(root_pi*x)+(D(weight)-1)
        root=den.sqrt();gaussian=2*D(p.screening)*(-x*x).exp()/root_pi;energy=pref*scale*coefficient/root;force=pref*scale*(coefficient*r/(den*root)+gaussian/root)
        if lam:derivative=pref*scale*coefficient*(power/lam+a*(1-lam)/den)/root
        elif power==1:derivative=pref*coefficient/root
        elif power>1:derivative=D(0)
        else:raise ValueError('zero activation derivative diverges')
        return float(energy),float(force),float(derivative)


def range_controls():
    return ((SoftCoreEwaldReal(activation=.3,softness=.5,screening=1.,dielectric=1e-308),30.,(1e100,-1e100),1.),(SoftCoreEwaldReal(activation=.3,softness=1e-300,screening=1e200),1e-200,(1e-100,-1e-100),1.),(SoftCoreEwaldReal(activation=1.,screening=1.),1e-200,(5e153,5e153),0.))


class SoftCoreEwaldLaw(TestCase):
    def test_independent_law_and_activation_derivative(self):
        for lam,soft,g,w,r in product((0.,.3,.7,1.),(0.,.5),(0.,.8),(0.,.3,1.),(.01,.7,1.,3.)):
            p=SoftCoreEwaldReal(activation=lam,softness=soft,screening=g);expected=oracle(p,r,.3,-.2,w);actual=(*p.pair_values(r,.3,-.2,coulomb_weight=w),p.activation_derivative(r,first_charge=.3,second_charge=-.2,coulomb_weight=w))
            for a,b in zip(actual,expected):self.assertAlmostEqual(a/max(1.,abs(b)),b/max(1.,abs(b)),delta=3e-15)
        p=SoftCoreEwaldReal(activation=.3,softness=.5);h=1e-6
        for w,r in product((0.,.3,1.),(.1,.7,1.5)):
            self.assertAlmostEqual(p._values(r,False,w)[1],-(p._values(r+h,False,w)[0]-p._values(r-h,False,w)[0])/(2*h),delta=3e-9);self.assertAlmostEqual(p.activation_derivative(r,coulomb_weight=w),(replace(p,activation=.3+h)._values(r,False,w)[0]-replace(p,activation=.3-h)._values(r,False,w)[0])/(2*h),delta=3e-9)

    def test_overlap_zero_weights_screening_limit_and_endpoint_derivatives(self):
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((0.,)*3,)*2,charges=(.3,-.2));graph=SpecialBonds(((0,1),),lj=(1.,1.,1.),coul=(0.,0.,0.));p=SoftCoreEwaldReal(activation=.3,softness=.5)
        for model in (p,replace(p,special_bonds=graph)):
            with self.assertRaisesRegex(ValueError,'overlapping'):evaluate(s,[model])
        self.assertEqual(evaluate(s,[replace(p,activation=0.)]).energy,0.);self.assertEqual(evaluate(replace(s,charges=(0.,0.)),[replace(p,activation=1.)]).energy,0.)
        p=replace(p,activation=1.,special_bonds=graph);a=evaluate(s,[p]);self.assertAlmostEqual(a.energy,-2*.8*.3*(-.2)/sqrt(pi),delta=2e-17);self.assertEqual(a.forces,((0.,)*3,)*2)
        with self.assertRaisesRegex(ValueError,'endpoint overlap'):p.activation_derivative(0.,coulomb_weight=0.)
        p=replace(p,softness=0.);self.assertAlmostEqual(p.activation_derivative(0.,coulomb_weight=0.),-4*.8/sqrt(pi),delta=5e-16)
        for lam,r,w in product((0.,.3,1.),(.1,1.,3.),(0.,.3,1.)):
            p=SoftCoreEwaldReal(activation=lam,softness=.5,screening=0.);plain=SoftCoreCoulomb(activation=lam,softness=.5);self.assertEqual(p._values(r,False,w),plain._values(r,False,w));self.assertEqual(p._values(r,True,w),plain._values(r,True,w))
        for options in (dict(screening=-1.),dict(activation=1.1),dict(softness=-1.),dict(dielectric=0.),dict(max_pairs=0)):
            with self.assertRaises(ValueError):SoftCoreEwaldReal(**options)
        with self.assertRaises(ValueError):SoftCoreEwaldReal().pair_values(1.,1.,1.,coulomb_weight=1.1)

    def test_extreme_screened_products_and_tiny_charged_geometry(self):
        for p,r,q,w in range_controls():
            expected=oracle(p,r,*q,w,precision=2000);actual=(*p.pair_values(r,*q,coulomb_weight=w),p.activation_derivative(r,first_charge=q[0],second_charge=q[1],coulomb_weight=w))
            for a,b in zip(actual,expected):self.assertAlmostEqual(a/b if b else a,1. if b else 0.,delta=2e-15)
        p,r,q,w=range_controls()[1];s=State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=q);a=evaluate(s,[p],virial=True);b=evaluate(s,[RadialMixture(((1,1,p),))],virial=True);self.assertEqual(a.energy,b.energy);self.assertEqual(a.forces,b.forces)

    def test_cartesian_cell_derivatives_zero_weight_tables_images_and_specs(self):
        s=replace(system(),types=(1,)*4,charges=(.3,-.2,.1,-.4));h=1e-6;graph=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.9,.8,.7),coul=(0.,.6,.9))
        for mode in ('none','energy_shift','force_shift'):
            p=SoftCoreEwaldReal(activation=.3,softness=.5,cutoff=3.5,cutoff_mode=mode,special_bonds=graph);a=evaluate(s,[p],virial=True)
            for i,k in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    rows=[list(row) for row in s.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(s,positions=rows),[p]).energy)
                self.assertAlmostEqual(a.forces[i][k],-(values[1]-values[0])/(2*h),delta=3e-11)
            for index,(x,y) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[x] if k==y else v for k,v in enumerate(row)) for row in s.positions)),[p]).energy)
                self.assertAlmostEqual(a.virial[index],-(values[1]-values[0])/(2*h),delta=3e-11)
            table=RadialMixture(((1,1,replace(p,special_bonds=None)),),special_bonds=graph);b=evaluate(s,[table]);self.assertAlmostEqual(a.energy,b.energy,delta=1e-17)
            for model in (p,table,PeriodicImages(replace(p,special_bonds=None))):self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)


@skipUnless(np is not None,'NumPy is optional')
class SoftCoreEwaldRealDynamics(TestCase):
    def test_point_sphere_body_ensembles_and_complete_charge_phase(self):
        from matterweave.array_md import periodic_md
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from tests.test_softcore_lj import continuation
        s=replace(system(),charges=(.3,-.2,.1,-.4));p=SoftCoreEwaldReal(.3,2.,2.,cutoff=3.5)
        for shape,bath in product(('point','sphere','body'),('nve','nvt','npt','langevin')):
            geometry=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if shape=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4) if shape=='body' else {};control=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.01,.3,719)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,charges=s.charges,potentials=[p],dt=.001,steps=6,pressure=True,**geometry,**control))
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=2)

    def test_deleted_protocol_inputs_and_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from tests.test_softcore_lj import continuation
        s=replace(system(),charges=(.3,-.2,.1,-.4))
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(activation=.3,exponent=2.,softness=2.,cutoff=3.5);entries=dict(softcore_ewald_real=params) if dictionary else [dict(params,style='softcore_ewald_real')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,charges=s.charges,box=s.cell.lengths,potentials=entries,dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(Path(tmp)/'phase.npz',frames,mid=2,protocol=True)

"""Charge-dependent Gapsys kernels, transition smoothness and portable phase."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import GapsysCoulomb,RadialMixture,PeriodicImages,SpecialBonds,ImageSpecialBonds,State,Cell,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_berendsen_pressure import system
from tests.test_softcore_lj import continuation

try:
    import numpy as np
except ImportError:
    np=None


def oracle(p,r,first_charge=1.,second_charge=1.,precision=120,weight=1.):
    with localcontext() as ctx:
        ctx.prec=precision;D=Decimal;lam=D(p.activation);radius=D(r);product=D(first_charge)*D(second_charge);q=D(p.coupling)*product*D(weight)/D(p.dielectric);inner=D(p.radius_scale)*(1+D(p.charge_scale)*abs(product))*(lam**(D(1)/6) if lam else D(0))
        if not q:return 0.,0.,0.
        if radius>=inner:return float(q/radius),float(q/radius**2),0.
        energy=q*(radius**2/inner**3-3*radius/inner**2+3/inner);force=q*(3/inner**2-2*radius/inner**3);derivative=-q*(1-radius/inner)**2/(2*lam*inner)
        return float(energy),float(force),float(derivative)


def range_controls():
    return ((GapsysCoulomb(radius_scale=1e-200,dielectric=1e200),1e-201,(.3,-.2)),
        (GapsysCoulomb(radius_scale=1e200,charge_scale=1e200,coupling=1e308),1.,(1e100,1e100)),
        (GapsysCoulomb(activation=5e-324),1e-200,(1e-100,1e-100)))


class GapsysLaw(TestCase):
    def test_independent_charged_law_and_activation_derivative(self):
        for lam,alpha,sigma,r,charge in product((0.,.01,.3,1.),(.2,2.5),(.2,1.),(.1,.7,1.3,4.),(-.3,.2)):
            p=GapsysCoulomb(lam,alpha,sigma,dielectric=1.7,coupling=.8);expected=oracle(p,r,.4,charge);actual=(*p.pair_values(r,.4,charge),p.activation_derivative(r,first_charge=.4,second_charge=charge))
            for a,b in zip(actual,expected):self.assertAlmostEqual(a/max(1.,abs(b)),b/max(1.,abs(b)),delta=4e-16)
        p=GapsysCoulomb(.3,2.5);h=1e-6
        for r in (.1,.7,4.):
            self.assertAlmostEqual(p.radial(r)[1],-(p.radial(r+h)[0]-p.radial(r-h)[0])/(2*h),delta=2e-9);self.assertAlmostEqual(p.activation_derivative(r),(replace(p,activation=p.activation+h).radial(r)[0]-replace(p,activation=p.activation-h).radial(r)[0])/(2*h),delta=2e-9)

    def test_coulomb_endpoint_cusp_and_two_continuous_derivatives(self):
        p=GapsysCoulomb(activation=0.);self.assertEqual(p.pair_values(.5,.3,-.2),(-.12,-.24));self.assertEqual(p.activation_derivative(.5),0.);self.assertEqual(p.pair_values(0.,0.,1.),(0.,0.))
        with self.assertRaises(ValueError):p.radial(0.)
        p=GapsysCoulomb(activation=1.,radius_scale=.5);self.assertEqual(p.inner_radius(),1.);self.assertEqual(p.radial(0.),(3.,3.));self.assertEqual(p.radial(1.),(1.,1.));self.assertEqual(p.activation_derivative(1.),0.)
        h=1e-5;left=(p.radial(1.)[1]-p.radial(1.-h)[1])/h;right=(p.radial(1.+h)[1]-p.radial(1.)[1])/h;self.assertAlmostEqual(left,-2.,delta=2e-10);self.assertAlmostEqual(right,-2.,delta=4e-5)
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((0.,)*3,)*2,charges=(1.,1.))
        with self.assertRaisesRegex(ValueError,'overlapping'):evaluate(s,(p,))
        self.assertEqual(evaluate(replace(s,charges=(0.,1.)),(p,)).energy,0.)
        for options in (dict(activation=-.1),dict(activation=1.1),dict(radius_scale=0.),dict(charge_scale=0.),dict(dielectric=0.),dict(coupling=-1.),dict(max_pairs=0)):
            with self.assertRaises(ValueError):GapsysCoulomb(**options)

    def test_dimensional_kernel_and_cancelled_activation_gap(self):
        for p,r,charges in range_controls():
            expected=oracle(p,r,*charges,precision=2000);actual=(*p.pair_values(r,*charges),p.activation_derivative(r,first_charge=charges[0],second_charge=charges[1]))
            for a,b in zip(actual,expected):self.assertAlmostEqual(a/b if b else a,1. if b else 0.,delta=4e-16)
        p=GapsysCoulomb(activation=1.,radius_scale=1.,coupling=1e308,dielectric=1e-308);expected=oracle(p,1.,1e-100,1e-100,precision=2000)[2];self.assertNotEqual(expected,0.);self.assertAlmostEqual(p.activation_derivative(1.,first_charge=1e-100,second_charge=1e-100)/expected,1.,delta=4e-16)
        p,r,q=range_controls()[0];s=State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=q);a=evaluate(s,(p,),virial=True);b=evaluate(s,(RadialMixture(((1,1,p),)),),virial=True);self.assertEqual(a.energy,b.energy);self.assertEqual(a.forces,b.forces)
        with self.assertRaises(ValueError):range_controls()[1][0].inner_radius(1e100,1e100)

    def test_cartesian_cell_derivatives_weights_images_and_roundtrip(self):
        s=replace(system(),charges=(.3,-.2,.1,-.4),types=(1,)*4);h=1e-6
        for mode in ('none','energy_shift','force_shift'):
            p=GapsysCoulomb(.3,2.5,cutoff=3.5,cutoff_mode=mode);a=evaluate(s,(p,),virial=True)
            for i,k in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    rows=[list(row) for row in s.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(s,positions=rows),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][k],-(values[1]-values[0])/(2*h),delta=3e-11)
            for index,(x,y) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[x] if k==y else v for k,v in enumerate(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual(a.virial[index],-(values[1]-values[0])/(2*h),delta=3e-11)
            graph=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.9,.8,.7),coul=(.3,.6,.9));weighted=replace(p,special_bonds=graph);table=RadialMixture(((1,1,p),),special_bonds=graph);a=evaluate(s,(weighted,));b=evaluate(s,(table,));self.assertAlmostEqual(a.energy,b.energy,delta=3e-17)
            for row,target in zip(a.forces,b.forces):
                for x,y in zip(row,target):self.assertAlmostEqual(x,y,delta=3e-17)
        for model in (p,table,PeriodicImages(p,image_special_bonds=ImageSpecialBonds(((0,1,0,0,0),),coul=(.3,1.,1.)))):self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)
        for params in (dict(max_atoms=1),dict(max_pairs=1)):
            with self.assertRaisesRegex(ValueError,'max_atoms|max_pairs'):evaluate(s,(RadialMixture(((1,1,GapsysCoulomb(**params)),)),))


@skipUnless(np is not None,'NumPy is optional')
class GapsysDynamics(TestCase):
    def test_shapes_ensembles_and_exact_physical_phase(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        s=replace(system(),charges=(.3,-.2,.1,-.4));p=GapsysCoulomb(.3,2.5,cutoff=3.5)
        for shape,bath in product(('point','sphere','body'),('nve','nvt','npt','langevin')):
            extra=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if shape=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4) if shape=='body' else {};controls=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.01,.3,719)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,charges=s.charges,potentials=[p],dt=.001,steps=6,pressure=True,**extra,**controls))
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=2)

    def test_both_json_forms_and_deleted_protocol_inputs(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        s=replace(system(),charges=(.3,-.2,.1,-.4))
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(activation=.3,radius_scale=2.5,charge_scale=1.,cutoff=3.5);entries=dict(gapsys_coulomb=params) if dictionary else [dict(params,style='gapsys_coulomb')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,charges=s.charges,box=s.cell.lengths,potentials=entries,dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(Path(tmp)/'phase.npz',frames,mid=2,protocol=True)

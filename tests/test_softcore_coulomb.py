"""Soft-core Coulomb kernels, charge fields, cell work and complete phase."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import SoftCoreCoulomb,RadialMixture,PeriodicImages,SpecialBonds,ImageSpecialBonds,State,Cell,evaluate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


def oracle(p,r,first_charge=1.,second_charge=1.,precision=120,weight=1.):
    with localcontext() as ctx:
        ctx.prec=precision;D=Decimal;lam=D(p.activation);radius=D(r);alpha=D(p.softness);den=alpha*(1-lam)**2+radius**2
        prefactor=D(p.coupling)*D(first_charge)*D(second_charge)*D(weight)/D(p.dielectric)
        if not lam or not prefactor:return 0.,0.,0.
        root=den.sqrt();value=prefactor*lam**D(p.exponent);energy=value/root;force=value*radius/(den*root);derivative=value*(D(p.exponent)/lam+alpha*(1-lam)/den)/root
        return float(energy),float(force),float(derivative)


class SoftCoreCoulombLaw(TestCase):
    def test_independent_charges_activation_and_physical_gradients(self):
        for lam,n,alpha,r,charge in product((.01,.3,.9,1.),(.5,1.,2.3),(0.,.5,10.),(.1,.7,1.3),(-.3,.2)):
            p=SoftCoreCoulomb(lam,n,alpha,dielectric=1.7,coupling=.8);expected=oracle(p,r,.4,charge);actual=(*p.pair_values(r,.4,charge),p.activation_derivative(r,first_charge=.4,second_charge=charge))
            for a,b in zip(actual,expected):self.assertAlmostEqual(a/max(1.,abs(b)),b/max(1.,abs(b)),delta=3e-16)
        p=SoftCoreCoulomb(.3,2.3,2.);h=1e-6
        for r in (.1,.7,1.3):
            self.assertAlmostEqual(p.radial(r)[1],-(p.radial(r+h)[0]-p.radial(r-h)[0])/(2*h),delta=2e-10);self.assertAlmostEqual(p.activation_derivative(r),(replace(p,activation=p.activation+h).radial(r)[0]-replace(p,activation=p.activation-h).radial(r)[0])/(2*h),delta=2e-10)

    def test_overlap_deactivated_zero_charges_and_endpoint_derivative(self):
        p=SoftCoreCoulomb();self.assertAlmostEqual(p.radial(0.)[0],.25/(2.5**.5),delta=3e-17);self.assertEqual(p.radial(0.)[1],0.);self.assertEqual(replace(p,activation=0.,softness=0.).radial(0.),(0.,0.));self.assertEqual(replace(p,activation=1.).pair_values(0.,0.,1.),(0.,0.))
        for options in (dict(activation=1.),dict(softness=0.)):
            with self.assertRaises(ValueError):replace(p,**options).radial(0.)
        for n in (.5,1.,2.):
            q=replace(p,activation=0.,exponent=n)
            if n<1:
                with self.assertRaises(ValueError):q.activation_derivative(.7)
            else:self.assertAlmostEqual(q.activation_derivative(.7),1/(10.+.7**2)**.5 if n==1 else 0.,delta=3e-17)
        for options in (dict(activation=-.1),dict(activation=1.1),dict(exponent=0.),dict(softness=-1.),dict(dielectric=0.),dict(coupling=-1.),dict(max_atoms=0)):
            with self.assertRaises(ValueError):SoftCoreCoulomb(**options)

    def test_dimensional_charges_and_denominator_cubes_remain_finite(self):
        for p,r,charges in ((SoftCoreCoulomb(softness=1e-300),1e-200,(1e-100,1e-100)),(SoftCoreCoulomb(activation=1.,dielectric=1e308,cutoff=2e154),1e154,(1e308,1e308))):
            expected=oracle(p,r,*charges,precision=2000)
            for a,b in zip((*p.pair_values(r,*charges),p.activation_derivative(r,first_charge=charges[0],second_charge=charges[1])),expected):self.assertAlmostEqual(a/b if b else a,1. if b else 0.,delta=4e-16)
            s=State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=charges);model=replace(p,cutoff=max(p.cutoff,2*r));a=evaluate(s,(model,),virial=True);self.assertAlmostEqual(a.energy/expected[0],1.,delta=4e-16);self.assertAlmostEqual(a.forces[1][0]/expected[1],1.,delta=4e-16)
            table=RadialMixture(((1,1,model),));b=evaluate(s,(table,),virial=True);self.assertAlmostEqual(b.energy/a.energy,1.,delta=4e-16);self.assertAlmostEqual(b.forces[1][0]/a.forces[1][0],1.,delta=4e-16)
        if np is not None:
            s=State((0,1),(1.,1.),np.asarray(((0.,0.,0.),(1.2,0.,0.)),dtype=np.float32),np.zeros((2,3),dtype=np.float32),charges=np.asarray((.3,-.2),dtype=np.float32));p=SoftCoreCoulomb();expected=p.pair_values(float(s.positions[1][0]),float(s.charges[0]),float(s.charges[1]))
            for model in (p,RadialMixture(((1,1,p),)),PeriodicImages(p)):
                r=evaluate(s,(model,),virial=True);self.assertEqual(r.energy,expected[0]);self.assertEqual(r.forces[1][0],expected[1])
        for options in (dict(max_atoms=1),dict(max_pairs=1)):
            p=SoftCoreCoulomb(**options)
            for model in (p,RadialMixture(((1,1,p),)),PeriodicImages(RadialMixture(((1,1,p),)))):
                with self.assertRaisesRegex(ValueError,'max_atoms|max_pairs'):evaluate(replace(system(),types=(1,)*4,charges=(.3,-.2,.1,-.4)),(model,))

    def test_charge_specific_weights_cutoffs_images_and_nine_cell_derivatives(self):
        s=replace(system(),charges=(.3,-.2,.1,-.4),types=(1,)*4);h=1e-6
        for mode in ('none','energy_shift','force_shift'):
            p=SoftCoreCoulomb(.3,2.,2.,cutoff=3.5,cutoff_mode=mode);actual=evaluate(s,(p,),virial=True)
            for i,k in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    rows=[list(row) for row in s.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(s,positions=rows),(p,)).energy)
                self.assertAlmostEqual(actual.forces[i][k],-(values[1]-values[0])/(2*h),delta=2e-11)
            for a,b in product(range(3),repeat=2):
                values=[]
                for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row)) for row in s.positions)),(p,)).energy)
                key={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(1,0):3,(0,2):4,(2,0):4,(1,2):5,(2,1):5}[a,b];self.assertAlmostEqual(actual.virial[key],-(values[1]-values[0])/(2*h),delta=2e-11)
            special=SpecialBonds(((0,1),(1,2),(2,3)),lj=(.9,.8,.7),coul=(.3,.6,.9));p=replace(p,special_bonds=special);table=RadialMixture(((1,1,replace(p,special_bonds=None)),),special_bonds=special);a=evaluate(s,(p,),virial=True);b=evaluate(s,(table,),virial=True);self.assertAlmostEqual(a.energy,b.energy,delta=3e-17)
            for row,target in zip(a.forces,b.forces):
                for x,y in zip(row,target):self.assertAlmostEqual(x,y,delta=3e-17)
        for model in (p,table,PeriodicImages(replace(p,special_bonds=None))):self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)
        s=State((0,1),(1.,1.),((.2,.3,.4),(.7,.8,.9)),((0.,)*3,)*2,Cell((2.1,3.2,4.3)),charges=(.3,-.2));p=SoftCoreCoulomb(cutoff=2.8);graph=ImageSpecialBonds(((0,1,0,0,0),),lj=(.9,1.,1.),coul=(.3,1.,1.));plain=evaluate(s,(PeriodicImages(p),),virial=True);wrapped=PeriodicImages(p,image_special_bonds=graph);weighted=evaluate(s,(wrapped,),virial=True);delta=tuple(a-b for a,b in zip(s.positions[0],s.positions[1]));radius=sum(x*x for x in delta)**.5;energy,force=p.pair_values(radius,*s.charges);self.assertAlmostEqual(weighted.energy,plain.energy-.7*energy,delta=3e-17)
        for k in range(3):self.assertAlmostEqual(weighted.forces[0][k],plain.forces[0][k]-.7*force*delta[k]/radius,delta=3e-17)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(wrapped)))),wrapped)


@skipUnless(np is not None,'NumPy is optional')
class SoftCoreCoulombDynamics(TestCase):
    def test_point_sphere_body_ensembles_and_complete_charge_phase(self):
        from matterweave.array_md import periodic_md
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from tests.test_softcore_lj import continuation
        s=replace(system(),charges=(.3,-.2,.1,-.4));p=SoftCoreCoulomb(.3,2.,2.,cutoff=3.5)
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
                params=dict(activation=.3,exponent=2.,softness=2.,cutoff=3.5);entries=dict(softcore_coulomb=params) if dictionary else [dict(params,style='softcore_coulomb')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,charges=s.charges,box=s.cell.lengths,potentials=entries,dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(Path(tmp)/'phase.npz',frames,mid=2,protocol=True)

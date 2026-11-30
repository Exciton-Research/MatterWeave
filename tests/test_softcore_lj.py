"""Soft-core alchemical laws, core limits, affine work and complete restarts."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (SoftCoreLennardJones,RadialMixture,PeriodicImages,
    SpecialBonds,State,Cell,evaluate)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_berendsen_pressure import system

try:
    import numpy as np
except ImportError:
    np=None


def continuation(path,frames,mid=4,protocol=False,pressure=True):
    from matterweave.checkpoint import save_checkpoint,restart
    save_checkpoint(path,frames[mid]);tail=list(restart(path,steps=None if protocol else frames[-1].step-frames[mid].step,pressure=pressure));expected=frames[mid:]
    if len(tail)!=len(expected):raise AssertionError('soft-core continuation frame count')
    for a,b in zip(tail,expected):
        for name in ('positions','velocities','forces','charges','charge_velocities','radii','angular_velocities','semiaxes','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        np.testing.assert_array_equal(a.settings.box,b.settings.box)
        if a.settings.cell!=b.settings.cell or a.settings.dt!=b.settings.dt or a.settings.potentials!=b.settings.potentials:raise AssertionError('soft-core continuation cell/settings')
        if any(getattr(a,k)!=getattr(b,k) for k in ('step','potential_energy','kinetic_energy','rotational_kinetic_energy','pressure_tensor','integrator_state','extended_energy','charge_kinetic_energy','protocol_state')):raise AssertionError('complete soft-core physical/force continuation')


def oracle(p,r,precision=120,weight=1.):
    with localcontext() as ctx:
        ctx.prec=precision;D=Decimal;lam=D(p.activation);radius=D(r);den=D(p.softness)*(1-lam)**2+(radius/D(p.sigma))**6
        if not lam:return 0.,0.,0.
        prefactor=4*D(p.epsilon)*D(weight)*lam**D(p.exponent);energy=prefactor*(1-den)/den**2;force=6*prefactor*(radius/D(p.sigma))**6*(2-den)/(radius*den**3) if radius else D(0);derivative=prefactor*(D(p.exponent)*(1-den)/(lam*den**2)+2*D(p.softness)*(1-lam)*(2-den)/den**3)
        return float(energy),float(force),float(derivative)


class SoftCoreLaw(TestCase):
    def test_independent_activation_force_and_lambda_derivatives(self):
        for lam,n,alpha,r in product((.01,.3,.9,1.),(.5,1.,2.3),(0.,.5,2.),(.1,.7,1.,1.3,3.)):
            p=SoftCoreLennardJones(.7,1.1,lam,n,alpha);expected=oracle(p,r)
            for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected):self.assertAlmostEqual(a/max(1.,abs(b)),b/max(1.,abs(b)),delta=3e-16)
        p=SoftCoreLennardJones(.7,1.1,.3,2.3,.5);h=1e-6
        for r in (.1,.7,1.3):
            self.assertAlmostEqual(p.radial(r)[1],-(p.radial(r+h)[0]-p.radial(r-h)[0])/(2*h),delta=2e-8)
            self.assertAlmostEqual(p.activation_derivative(r),(replace(p,activation=p.activation+h).radial(r)[0]-replace(p,activation=p.activation-h).radial(r)[0])/(2*h),delta=2e-8)

    def test_overlap_deactivated_and_singular_endpoint_conventions(self):
        p=SoftCoreLennardJones();self.assertEqual(p.radial(0.),(56.,0.));self.assertEqual(replace(p,activation=0.,softness=0.).radial(0.),(0.,0.));self.assertEqual(replace(p,epsilon=0.).activation_derivative(0.),0.)
        for options in (dict(activation=1.),dict(softness=0.)):
            with self.assertRaises(ValueError):replace(p,**options).radial(0.)
        for n in (.5,1.,2.):
            p=SoftCoreLennardJones(activation=0.,exponent=n)
            if n<1:
                with self.assertRaises(ValueError):p.activation_derivative(.7)
            elif n==1:self.assertAlmostEqual(p.activation_derivative(.7),4*(1/(.5+.7**6)**2-1/(.5+.7**6)),delta=3e-15)
            else:self.assertEqual(p.activation_derivative(.7),0.)
        self.assertEqual(SoftCoreLennardJones(activation=0.,exponent=.5,softness=1.).activation_derivative(0.),0.)

    def test_finite_dimensional_ranges_and_activation_cancellation(self):
        for p,r in ((SoftCoreLennardJones(epsilon=1e-300,sigma=1e-180,activation=1.),1e-200),(SoftCoreLennardJones(epsilon=1e308,activation=1e-300,exponent=.1,softness=1.),0.),(SoftCoreLennardJones(epsilon=1e300,sigma=1e200,activation=.3),1e200)):
            expected=oracle(p,r,2000)
            for a,b in zip((*p.radial(r),p.activation_derivative(r)),expected):self.assertAlmostEqual(a/b if b else a,1. if b else 0.,delta=4e-16)
        p=SoftCoreLennardJones(epsilon=1e-300,sigma=1e-180,activation=1.);s=State((0,1),(1.,1.),((0.,0.,0.),(1e-200,0.,0.)),((0.,)*3,)*2);r=evaluate(s,(p,),virial=True);energy,force,_=oracle(p,1e-200,2000);self.assertEqual(r.energy,energy);self.assertEqual(r.forces[0][0],-force);self.assertAlmostEqual(r.virial[0]/(force*1e-200),1.,delta=3e-16)
        table=RadialMixture(((1,1,p),));other=evaluate(s,(table,),virial=True);self.assertEqual(other.energy,r.energy);self.assertEqual(other.forces,r.forces);self.assertEqual(other.virial,r.virial)
        s=replace(s,positions=((0.,0.,0.),(.001,0.,0.)));special=SpecialBonds(((0,1),),lj=(1e-300,1.,1.))
        for mode in ('energy_shift','force_shift'):
            p=SoftCoreLennardJones(epsilon=1e308,activation=1.,cutoff=.01,cutoff_mode=mode,special_bonds=special);table=RadialMixture(((1,1,replace(p,special_bonds=None)),),special_bonds=special);a=evaluate(s,(p,),virial=True);b=evaluate(s,(table,),virial=True);energy,force,_=oracle(p,.001,weight=1e-300);edge,edge_force,_=oracle(p,.01,weight=1e-300);expected=energy-edge+((.001-.01)*edge_force if mode=='force_shift' else 0.);self.assertAlmostEqual(a.energy/expected,1.,delta=4e-16);self.assertAlmostEqual(b.energy/a.energy,1.,delta=4e-16);self.assertAlmostEqual(b.forces[0][0]/a.forces[0][0],1.,delta=4e-16)
        for params in (dict(activation=-.1),dict(activation=1.1),dict(exponent=0.),dict(sigma=0.),dict(softness=-1.),dict(max_pairs=0)):
            with self.assertRaises(ValueError):SoftCoreLennardJones(**params)
        for options in (dict(max_atoms=1),dict(max_pairs=1)):
            p=SoftCoreLennardJones(**options)
            for model in (p,RadialMixture(((1,1,p),)),PeriodicImages(RadialMixture(((1,1,p),)))):
                with self.assertRaisesRegex(ValueError,'max_atoms|max_pairs'):evaluate(replace(system(),types=(1,)*4),(model,))
        if np is not None:
            s=State((0,1),(1.,1.),np.asarray(((0.,0.,0.),(1.2,0.,0.)),dtype=np.float32),np.zeros((2,3),dtype=np.float32));p=SoftCoreLennardJones();expected=p.radial(float(s.positions[1][0]))
            for model in (p,RadialMixture(((1,1,p),)),PeriodicImages(p)):
                r=evaluate(s,(model,),virial=True);self.assertEqual(r.energy,expected[0]);self.assertEqual(r.forces[1][0],expected[1])

    def test_cartesian_affine_cutoff_exclusions_images_and_nested_specs(self):
        s=system();h=1e-6
        for cutoff_mode in ('none','energy_shift','force_shift'):
            p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5,cutoff_mode=cutoff_mode);r=evaluate(s,(p,),virial=True)
            for i,k in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    rows=[list(row) for row in s.positions];rows[i][k]+=sign*h;values.append(evaluate(replace(s,positions=rows),(p,)).energy)
                self.assertAlmostEqual(r.forces[i][k],-(values[1]-values[0])/(2*h),delta=3e-10)
            for n,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-1,1):values.append(evaluate(replace(s,positions=tuple(tuple(v+sign*h*row[a] if k==b else v for k,v in enumerate(row)) for row in s.positions)),(p,)).energy)
                self.assertAlmostEqual(r.virial[n],-(values[1]-values[0])/(2*h),delta=3e-10)
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((0.,)*3,)*2);p=SoftCoreLennardJones(activation=1.,special_bonds=SpecialBonds(((0,1),),lj=(0.,0.,0.)));self.assertEqual(evaluate(s,(p,)).energy,0.)
        s=replace(s,positions=((0.,0.,0.),(1.2,0.,0.)))
        for mode in ('none','energy_shift','force_shift'):
            special=SpecialBonds(((0,1),),lj=(.3,.6,.9));p=SoftCoreLennardJones(cutoff_mode=mode,special_bonds=special);table=RadialMixture(((1,1,replace(p,special_bonds=None)),),special_bonds=special);a=evaluate(s,(p,),virial=True);b=evaluate(s,(table,),virial=True);reference=evaluate(s,(replace(p,special_bonds=None),),virial=True);self.assertAlmostEqual(a.energy,.3*reference.energy,delta=3e-16);self.assertAlmostEqual(a.energy,b.energy,delta=3e-16)
            for row,target,unweighted in zip(a.forces,b.forces,reference.forces):
                for x,y,z in zip(row,target,unweighted):self.assertAlmostEqual(x,y,delta=3e-16);self.assertAlmostEqual(x,.3*z,delta=3e-16)
        s=system();p=SoftCoreLennardJones(cutoff=2.);mixture=RadialMixture(tuple((a,b,p) for a,b in ((1,1),(1,2),(1,3),(1,4),(2,2),(2,3),(2,4),(3,3),(3,4),(4,4))));self.assertAlmostEqual(evaluate(s,(mixture,)).energy,evaluate(s,(p,)).energy,delta=3e-16)
        for model in (p,mixture,PeriodicImages(p)):
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)


@skipUnless(np is not None,'NumPy is optional')
class SoftCoreDynamics(TestCase):
    def test_point_sphere_body_full_phase_and_baths(self):
        from matterweave.array_md import periodic_md
        from matterweave import NoseHoover,Langevin,IsotropicNPT
        s=system();p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5)
        for shape,bath in product(('point','sphere','body'),('nve','nvt','npt','langevin')):
            geometry=dict(radii=(.1,)*4,angular_velocities=((.01,.02,.03),)*4) if shape=='sphere' else dict(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4) if shape=='body' else {};control=dict(nvt=NoseHoover(.01,.3)) if bath=='nvt' else dict(npt=IsotropicNPT(.01,.001,.3,1.)) if bath=='npt' else dict(thermostat=Langevin(.01,.3,719)) if bath=='langevin' else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.001,steps=6,pressure=True,**geometry,**control))
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=2)

    def test_deleted_protocol_input_and_both_json_forms(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        s=system()
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                params=dict(epsilon=.2,sigma=1.1,activation=.3,exponent=2.,softness=.5,cutoff=3.5);entries=dict(softcore_lj=params) if dictionary else [dict(params,style='softcore_lj')];path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=entries,dt=.001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));continuation(Path(tmp)/'phase.npz',frames,mid=2,protocol=True)

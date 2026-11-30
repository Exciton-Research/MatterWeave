"""Screened real-space charge/multipole partitions and stable cancellation limits."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import erfc,exp,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (EwaldReal,DipoleEwaldReal,Ewald,ReciprocalEwald,DipoleEwald,
                         ReciprocalDipoleEwald,Coulomb,DipoleCut,State,Cell,SpecialBonds,evaluate)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_reciprocal_dipoles import fixture,cross

try:
    import numpy as np
except ImportError:
    np=None


def decimal_pi():
    a=Decimal(1);b=1/Decimal(2).sqrt();t=Decimal(1)/4;p=Decimal(1)
    for _ in range(12):
        mean=(a+b)/2;b=(a*b).sqrt();t-=p*(a-mean)**2;a=mean;p*=2
    return (a+b)**2/(4*t)


def erfc_reference(x):
    term=x;total=x
    for n in range(1,7000):
        term*=-x*x/n;addition=term/(2*n+1);total+=addition
        if abs(addition)<Decimal('1e-1000'):break
    else:raise AssertionError('independent entire error-function series did not converge')
    return 1-2*total/decimal_pi().sqrt()


def point(distance=1.,charges=(.3,-.4),periodic=True):return State((0,1),(1.,2.),((0.,0.,0.),(distance,0.,0.)),((0.,)*3,)*2,Cell((8.,)*3,periodic=(periodic,)*3),charges=charges)


class ScreenedRealPhysics(TestCase):
    def test_public_settings_factories_and_bounds(self):
        import matterweave
        for model in (EwaldReal(2.5,alpha=.6),DipoleEwaldReal(2.5,((1,.2,.3,.4),(2,.3,-.1,.2)),alpha=.6)):
            self.assertIn(type(model).__name__,matterweave.__all__);self.assertEqual(potential_from_spec(potential_spec(model)),model)
            for options in (dict(alpha=-1),dict(dielectric=0),dict(max_pairs=0),dict(search='bad')):
                with self.assertRaises(ValueError):replace(model,**options)
        with self.assertRaises(ValueError):evaluate(point(0.),(EwaldReal(2.5),))

    def test_analytic_screened_charge_pair_source_weight_and_no_self_term(self):
        s=point(1.4);a=.6;d=1.7;r=1.4;product=s.charges[0]*s.charges[1]/d
        for weight in (0.,.25,1.):
            p=EwaldReal(2.5,alpha=a,dielectric=d,special_bonds=SpecialBonds(((0,1),),lj=(1.,)*3,coul=(weight,1.,1.)));actual=evaluate(s,(p,),virial=True);value=erfc(a*r);energy=product*(value-(1-weight))/r;radial=product*(value+2*a*r/sqrt(pi)*exp(-(a*r)**2)-(1-weight))/r**2;self.assertAlmostEqual(actual.energy,energy,delta=2e-16);self.assertAlmostEqual(actual.forces[0][0],-radial,delta=2e-16);self.assertAlmostEqual(actual.virial[0],r*radial,delta=2e-16)
        single=State((9,),(1.,),((1.,2.,3.),),((0.,)*3,),charges=(1.,));self.assertEqual(evaluate(single,(EwaldReal(2.5),)).energy,0.)

    def test_zero_alpha_is_weighted_bare_charge_and_dipole_law(self):
        s=fixture()
        for weight in (0.,.25,1.):
            graph=SpecialBonds(((0,1),),lj=(1.,)*3,coul=(weight,1.,1.));pairs=((EwaldReal(2.5,alpha=0.,special_bonds=graph),Coulomb(cutoff=2.5,special_bonds=graph)),(DipoleEwaldReal(2.5,((1,.2,.3,.4),(2,.3,-.1,.2)),alpha=0.,special_bonds=graph),DipoleCut(2.5,((1,.2,.3,.4),(2,.3,-.1,.2)),special_bonds=graph)))
            for p,q in pairs:
                actual=evaluate(s,(p,),virial=True);expected=evaluate(s,(q,),virial=True);self.assertAlmostEqual(actual.energy,expected.energy,delta=3e-15)
                for rows in ((actual.forces,expected.forces),(actual.torques or (),expected.torques or ())):
                    for a,b in zip(*rows):
                        for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-15)

    def test_real_plus_reciprocal_recomposes_full_charge_and_body_energy(self):
        for weight,charged,include in product((0.,.3,1.),(False,True),(False,True)):
            s=fixture(charged=charged);graph=SpecialBonds(((0,1),),lj=(1.,)*3,coul=(weight,1.,1.));options=dict(cutoff=2.5,alpha=.6,kmax=4,dielectric=1.7,neutralizing_background=charged);full=evaluate(s,(Ewald(special_bonds=graph,**options),),virial=True);split=evaluate(s,(EwaldReal(2.5,alpha=.6,dielectric=1.7,special_bonds=graph),ReciprocalEwald(**options)),virial=True);self.assertAlmostEqual(full.energy,split.energy,delta=3e-15)
            mu=((1,.2,.3,.4),(2,.3,-.1,.2));full=evaluate(s,(DipoleEwald(dipoles=mu,include_charge_charge=include,special_bonds=graph,**options),),virial=True);split=evaluate(s,(DipoleEwaldReal(2.5,mu,alpha=.6,dielectric=1.7,include_charge_charge=include,special_bonds=graph),ReciprocalDipoleEwald(dipoles=mu,include_charge_charge=include,**options)),virial=True);self.assertAlmostEqual(full.energy,split.energy,delta=3e-15)
            for a,b in zip((*full.forces,*full.torques),(*split.forces,*split.torques)):
                for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-15)
            for a,b in zip((*full.virial,*full.virial_lower),(*split.virial,*split.virial_lower)):self.assertAlmostEqual(a,b,delta=3e-15)

    def test_coincident_fully_corrected_charge_and_multipole_limits(self):
        graph=SpecialBonds(((0,1),),lj=(0.,)*3,coul=(0.,)*3);s=point(0.);a=.6;p=EwaldReal(2.5,alpha=a,special_bonds=graph);actual=evaluate(s,(p,),virial=True);self.assertAlmostEqual(actual.energy,-2*a*s.charges[0]*s.charges[1]/sqrt(pi),delta=2e-16);self.assertEqual(actual.forces,((0.,)*3,)*2);self.assertEqual(actual.virial,(0.,)*6)
        body=replace(fixture(),positions=((0.,)*3,)*2,quaternions=((1.,0.,0.,0.),)*2);mu=((1,.2,.3,.4),(2,.3,-.1,.2));p=DipoleEwaldReal(2.5,mu,alpha=a,special_bonds=graph);actual=evaluate(body,(p,),virial=True);first,second=mu[0][1:],mu[1][1:];b0=-2*a/sqrt(pi);b1=-4*a**3/(3*sqrt(pi));energy=body.charges[0]*body.charges[1]*b0+sum(x*y for x,y in zip(first,second))*b1;force=tuple(-b1*(body.charges[0]*y-body.charges[1]*x) for x,y in zip(first,second));torque=tuple(-b1*v for v in cross(first,second));self.assertAlmostEqual(actual.energy,energy,delta=2e-16)
        for a,b in zip(actual.forces[0],force):self.assertAlmostEqual(a,b,delta=2e-16)
        for a,b in zip(actual.torques[0],torque):self.assertAlmostEqual(a,b,delta=2e-16)

    def test_small_argument_dimensional_charge_force_survives_cancellation(self):
        graph=SpecialBonds(((0,1),),lj=(0.,)*3,coul=(0.,)*3);s=point(1e-100,charges=(1e150,1e150));p=EwaldReal(2.5,alpha=1e-100,special_bonds=graph);actual=evaluate(s,(p,),virial=True)
        with localcontext() as context:
            context.prec=100;D=Decimal;root=decimal_pi().sqrt();charge=D(1e150)**2;energy=-2*D(1e-100)*charge/root;force=4*D(1e-100)**3*D(1e-100)*charge/(3*root)
        self.assertLess(abs(actual.energy/float(energy)-1),4e-15);self.assertLess(abs(actual.forces[0][0]/float(force)-1),4e-15)

    def test_high_bias_screening_tail_retains_finite_dimensional_result(self):
        s=point(1.,charges=(1e150,1e150));p=EwaldReal(2.5,alpha=30.,dielectric=1e-300);actual=evaluate(s,(p,),virial=True)
        with localcontext() as context:
            context.prec=1250;D=Decimal;screen=erfc_reference(D(30));gaussian=D(-900).exp()/decimal_pi().sqrt();charge=D(1e150)**2/D(1e-300);energy=charge*screen;force=-charge*(screen+60*gaussian)
        self.assertLess(abs(actual.energy/float(energy)-1),4e-14);self.assertLess(abs(actual.forces[0][0]/float(force)-1),4e-14)

    def test_strict_cutoff_open_geometry_and_outside_bare_correction_scope(self):
        p=EwaldReal(1.,alpha=.6);s=point(1.,periodic=False);self.assertEqual(evaluate(s,(p,)).energy,0.);self.assertNotEqual(evaluate(point(.9,periodic=False),(p,)).energy,0.);s=point(3.);graph=SpecialBonds(((0,1),),lj=(0.,)*3,coul=(0.,)*3);p=EwaldReal(2.5,alpha=.6,special_bonds=graph);self.assertEqual(evaluate(s,(p,)).energy,0.)


@skipUnless(np is not None,'NumPy is optional')
class ScreenedRealDynamics(TestCase):
    def test_cartesian_body_orientation_and_shear_derivatives(self):
        from math import cos,sin
        from matterweave.rotation import multiply
        s=fixture();p=DipoleEwaldReal(2.5,((1,.2,.3,.4),(2,.3,-.1,.2)),alpha=.6,special_bonds=SpecialBonds(((0,1),),lj=(1.,)*3,coul=(.25,1.,1.)));actual=evaluate(s,(p,),virial=True);h=1e-5
        for axis in range(3):
            energy=[];rotation=[]
            for sign in (-1,1):
                x=np.asarray(s.positions).copy();x[0,axis]+=sign*h;energy.append(evaluate(replace(s,positions=x),(p,)).energy);q=[cos(h/2),0.,0.,0.];q[axis+1]=sign*sin(h/2);quaternions=list(s.quaternions);quaternions[0]=multiply(q,quaternions[0]);rotation.append(evaluate(replace(s,quaternions=quaternions),(p,)).energy)
            self.assertAlmostEqual(actual.forces[0][axis],-(energy[1]-energy[0])/(2*h),delta=3e-10);self.assertAlmostEqual(actual.torques[0][axis],-(rotation[1]-rotation[0])/(2*h),delta=3e-10)
        for i,j in ((0,0),(1,1),(2,2),(1,0),(2,0),(2,1)):
            values=[]
            for sign in (-1,1):
                transform=np.eye(3);transform[i,j]+=sign*h;vectors=np.asarray(s.cell.vectors)@transform;cell=Cell(vectors.diagonal(),(vectors[1,0],vectors[2,0],vectors[2,1]));values.append(evaluate(replace(s,positions=np.asarray(s.positions)@transform,cell=cell),(p,)).energy)
            expected=actual.virial[i] if i==j else actual.virial_lower[((1,0),(2,0),(2,1)).index((i,j))];self.assertAlmostEqual(expected,-(values[1]-values[0])/(2*h),delta=3e-10)

    def test_complete_body_and_velocity_dependent_point_checkpoints(self):
        from matterweave import ViscousDrag
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        for body in (False,True):
            s=fixture();model=DipoleEwaldReal(2.5,((1,.2,.3,.4),(2,.3,-.1,.2)),alpha=.6) if body else EwaldReal(2.5,alpha=.6);terms=[model] if body else [model,ViscousDrag(.03)];options=dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta) if body else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=.0001,steps=6,pressure=True,**options))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=4,pressure=True))
                for a,b in zip(tail,frames[2:]):
                    for key in ('positions','velocities','forces','charges','quaternions','angular_momenta','torques'):
                        if getattr(b,key) is not None:np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_runfile_attaches_top_level_source_weights(self):
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=((0.,0.,0.),(1.,0.,0.)),velocities=((0.,)*3,)*2,masses=(1.,1.),charges=(.3,-.4),box=(8.,)*3,potentials=[dict(style='zero_bonds',bonds=((0,1,1),),coefficients=((1,),)),dict(style='ewald_real',cutoff=2.5,alpha=.6)],special_bonds=dict(lj=(0.,)*3,coul=(.25,1.,1.)),dt=.0001,steps=2)));run=read_run(path);self.assertEqual(run.potentials[-1].special_bonds.coul,(.25,1.,1.));self.assertEqual(len(run.potentials[-1].special_bonds.bonds),1)

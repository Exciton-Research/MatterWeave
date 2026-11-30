"""Reciprocal multipoles: self terms, omitted real forces/torques and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import erfc,exp,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (ReciprocalDipoleEwald,ReciprocalDipolePPPM,ReciprocalEwald,ReciprocalPPPM,
                         DipoleEwald,DipolePPPM,State,Cell,SpecialBonds,evaluate)
from matterweave.native import potential_spec,potential_from_spec
from matterweave.rotation import multiply

try:
    import numpy as np
except ImportError:
    np=None


PI='3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679'


def fixture(slab=False,charged=False):return State((0,1),(1.,2.),((1.,1.8,.3),(2.2,1.1,1.5)),((.01,0.,0.),(0.,.01,0.)),Cell((8.,9.,3. if slab else 8.),(.3,0.,0.),(True,True,not slab)),types=(1,2),charges=(.3,-.2 if charged else -.3),semiaxes=((.4,.5,.6),(.5,.6,.7)),quaternions=((.9,.2,.3,.1),(.8,-.1,.2,.3)),angular_momenta=((.1,.2,.3),(-.1,.3,.1)))


def model_for(cls=ReciprocalDipoleEwald,slab=False,charged=False,include=True):
    options=dict(cutoff=2.5,dipoles=((1,.2,.3,.4),(2,.3,-.1,.2)),alpha=.6,dielectric=1.7,include_charge_charge=include,neutralizing_background=charged,slab_factor=3. if slab else None)
    return cls(kmax=4,**options) if cls in (DipoleEwald,ReciprocalDipoleEwald) else cls(mesh=(16,)*3,order=4,**options)


def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def real_terms(state,model):
    delta=state.displacement(0,1);r2=sum(v*v for v in delta);r=sqrt(r2);a=model.alpha;gaussian=exp(-(a*r)**2)/sqrt(pi);b0=erfc(a*r)/r;b1=(b0+2*a*gaussian)/r2;b2=(3*b1+4*a**3*gaussian)/r2;b3=(5*b2+8*a**5*gaussian)/r2;first,second=model.space_dipoles(state);qi,qj=state.charges;di=sum(v*w for v,w in zip(first,delta));dj=sum(v*w for v,w in zip(second,delta));angular=sum(v*w for v,w in zip(first,second))+qi*dj-qj*di;qq=qi*qj if model.include_charge_charge else 0.;energy=(qq*b0+angular*b1-di*dj*b2)/model.dielectric;force=tuple(((qq*b1+angular*b2-di*dj*b3)*d-b1*(qi*v-qj*u)+b2*(dj*u+di*v))/model.dielectric for d,u,v in zip(delta,first,second));field_i=tuple(((qj*b1+b2*dj)*d-b1*v)/model.dielectric for d,v in zip(delta,second));field_j=tuple(((-qi*b1+b2*di)*d-b1*v)/model.dielectric for d,v in zip(delta,first));torques=(cross(first,field_i),cross(second,field_j));components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1));virial=tuple(delta[i]*force[j] for i,j in components);return energy,(force,tuple(-v for v in force)),torques,virial


class ReciprocalPolarPhysics(TestCase):
    def test_public_factory_roundtrip_and_pair_correction_rejection(self):
        import matterweave
        for cls in (ReciprocalDipoleEwald,ReciprocalDipolePPPM):
            self.assertIn(cls.__name__,matterweave.__all__);model=model_for(cls);self.assertEqual(potential_from_spec(potential_spec(model)),model)
            with self.assertRaises(ValueError):replace(model,special_bonds=SpecialBonds(((0,1),),lj=(0.,)*3,coul=(0.,)*3))

    def test_closed_100_digit_single_site_dipole_charge_shells(self):
        for charged,include in product((False,True),repeat=2):
            q=.4 if charged else 0.;moment=(.2,.3,.4);state=State((0,),(1.,),((.7,1.2,2.3),),((0.,)*3,),Cell((8.,)*3),charges=(q,),semiaxes=((.5,.5,.5),));model=ReciprocalDipoleEwald(2.5,((1,*moment),),alpha=.6,kmax=1,dielectric=1.7,neutralizing_background=charged,include_charge_charge=include);actual=evaluate(state,(model,),virial=True)
            with localcontext() as context:
                context.prec=100;D=Decimal;p=D(PI);length=D(8);a=D(.6);dielectric=D(1.7);mu2=sum(D(v)**2 for v in moment);lam=(2*p/length)**2/(4*a*a);shell=[(-lam*s).exp() for s in (1,2,3)];wanted=4*p*mu2/(3*length**3*dielectric)*(3*shell[0]+6*shell[1]+4*shell[2])-2*a**3*mu2/(3*p.sqrt()*dielectric)
                if include:wanted+=D(q)**2/(p*length*dielectric)*(3*shell[0]+3*shell[1]+D(4)/3*shell[2])-a*D(q)**2/(p.sqrt()*dielectric)-p*D(q)**2/(2*a*a*length**3*dielectric)
            self.assertAlmostEqual(actual.energy,float(wanted),delta=3e-15);self.assertLess(max(abs(v) for row in actual.forces+actual.torques for v in row),2e-16)

    def test_full_minus_reciprocal_real_energy_force_torque_and_all_nine_virials(self):
        for slab,charged,include in product((False,True),repeat=3):
            state=fixture(slab,charged);model=model_for(slab=slab,charged=charged,include=include);settings=potential_spec(model);settings.pop('style');full=evaluate(state,(DipoleEwald(**settings),),virial=True);partial=evaluate(state,(model,),virial=True);energy,forces,torques,virial=real_terms(state,model);self.assertAlmostEqual(full.energy-partial.energy,energy,delta=4e-15)
            for first,second,expected in (*zip(full.forces,partial.forces,forces),*zip(full.torques,partial.torques,torques)):
                for a,b,c in zip(first,second,expected):self.assertAlmostEqual(a-b,c,delta=4e-15)
            for a,b,c in zip((*full.virial,*full.virial_lower),(*partial.virial,*partial.virial_lower),virial):self.assertAlmostEqual(a-b,c,delta=4e-15)
            self.assertEqual(evaluate(state,(replace(model,cutoff=.1),),virial=True),partial)

    def test_charge_only_limit_and_mixed_only_recomposition(self):
        for slab,charged in product((False,True),repeat=2):
            state=fixture(slab,charged);model=model_for(slab=slab,charged=charged);charge=ReciprocalEwald(model.cutoff,model.alpha,model.kmax,model.dielectric,charged,slab_factor=model.slab_factor);actual=evaluate(state,(replace(model,dipoles=((1,0.,0.,0.),(2,0.,0.,0.))),),virial=True);expected=evaluate(state,(charge,),virial=True);self.assertAlmostEqual(actual.energy,expected.energy,delta=2e-15)
            for a,b in zip(actual.forces,expected.forces):
                for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=2e-15)
            full=evaluate(state,(model,),virial=True);mixed=evaluate(state,(replace(model,include_charge_charge=False),charge),virial=True);self.assertAlmostEqual(full.energy,mixed.energy,delta=2e-15)
            for a,b in zip((*full.forces,*full.torques),(*mixed.forces,*mixed.torques)):
                for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=2e-15)

    def test_coincident_opposite_moments_and_charges_keep_finite_self_terms(self):
        state=replace(fixture(),positions=((1.,2.,1.),)*2,quaternions=((1.,0.,0.,0.),)*2,charges=(.3,-.3));model=ReciprocalDipoleEwald(2.5,((1,.2,.3,.4),(2,-.2,-.3,-.4)),alpha=.6,kmax=3);actual=evaluate(state,(model,),virial=True);expected=-4*.6**3*(.2**2+.3**2+.4**2)/(3*sqrt(pi))-2*.6*.3**2/sqrt(pi);self.assertAlmostEqual(actual.energy,expected,delta=2e-16);self.assertEqual(actual.forces,((0.,)*3,)*2);self.assertEqual(actual.torques,((0.,)*3,)*2);self.assertEqual(actual.virial,(0.,)*6)

    def test_cartesian_and_orientation_energy_derivatives_including_charged_slabs(self):
        h=1e-5
        from math import cos,sin
        for slab,charged in product((False,True),repeat=2):
            state=fixture(slab,charged);model=model_for(slab=slab,charged=charged);actual=evaluate(state,(model,),virial=True)
            for axis in range(3):
                energy=[];rotation=[]
                for sign in (-1,1):
                    positions=[list(row) for row in state.positions];positions[0][axis]+=sign*h;energy.append(evaluate(replace(state,positions=positions),(model,)).energy);q=[cos(h/2),0.,0.,0.];q[axis+1]=sign*sin(h/2);quaternions=list(state.quaternions);quaternions[0]=multiply(q,quaternions[0]);rotation.append(evaluate(replace(state,quaternions=quaternions),(model,)).energy)
                self.assertAlmostEqual(actual.forces[0][axis],-(energy[1]-energy[0])/(2*h),delta=3e-10);self.assertAlmostEqual(actual.torques[0][axis],-(rotation[1]-rotation[0])/(2*h),delta=3e-10)


@skipUnless(np is not None,'NumPy is optional')
class ReciprocalPolarArrays(TestCase):
    def test_mesh_real_pair_decomposition_and_mixed_recomposition(self):
        for slab,charged,include in product((False,True),repeat=3):
            state=fixture(slab,charged);model=model_for(ReciprocalDipolePPPM,slab,charged,include);settings=potential_spec(model);settings.pop('style');full=evaluate(state,(DipolePPPM(**settings),),virial=True);partial=evaluate(state,(model,),virial=True);energy,forces,torques,virial=real_terms(state,model);self.assertAlmostEqual(full.energy-partial.energy,energy,delta=4e-15);np.testing.assert_allclose(np.asarray(full.forces)-partial.forces,forces,atol=4e-15,rtol=0);np.testing.assert_allclose(np.asarray(full.torques)-partial.torques,torques,atol=4e-15,rtol=0);np.testing.assert_allclose(np.asarray((*full.virial,*full.virial_lower))-(*partial.virial,*partial.virial_lower),virial,atol=4e-15,rtol=0);self.assertEqual(evaluate(state,(replace(model,cutoff=.1),),virial=True),partial)
            if not include:
                charge=ReciprocalPPPM(cutoff=model.cutoff,alpha=model.alpha,mesh=model.mesh,order=model.order,dielectric=model.dielectric,neutralizing_background=charged,slab_factor=model.slab_factor);composed=evaluate(state,(model,charge),virial=True);combined=evaluate(state,(replace(model,include_charge_charge=True),),virial=True);self.assertAlmostEqual(composed.energy,combined.energy,delta=2e-15);np.testing.assert_allclose(composed.forces,combined.forces,atol=2e-15,rtol=0)

    def test_mesh_direct_convergence_force_and_orientation_gradients(self):
        from math import cos,sin
        state=fixture();model=model_for(ReciprocalDipolePPPM)
        # Match the direct resolution before testing fine-mesh convergence.
        direct=evaluate(state,(replace(model_for(),kmax=12),),virial=True)
        for diff in ('analytic','ik'):
            actual=evaluate(state,(replace(model,mesh=(32,)*3,order=8,differentiation=diff),),virial=True);self.assertAlmostEqual(actual.energy,direct.energy,delta=3e-8);np.testing.assert_allclose(actual.forces,direct.forces,atol=3e-8,rtol=0);np.testing.assert_allclose(actual.torques,direct.torques,atol=3e-8,rtol=0)
            if diff=='ik':np.testing.assert_allclose(np.sum(actual.forces,axis=0),0.,atol=2e-15,rtol=0)
        h=1e-5;actual=evaluate(state,(model,),virial=True)
        for axis in range(3):
            energy=[];rotation=[]
            for sign in (-1,1):
                positions=np.asarray(state.positions).copy();positions[0,axis]+=sign*h;energy.append(evaluate(replace(state,positions=positions),(model,)).energy);q=[cos(h/2),0.,0.,0.];q[axis+1]=sign*sin(h/2);quaternions=list(state.quaternions);quaternions[0]=multiply(q,quaternions[0]);rotation.append(evaluate(replace(state,quaternions=quaternions),(model,)).energy)
            self.assertAlmostEqual(actual.forces[0][axis],-(energy[1]-energy[0])/(2*h),delta=3e-10);self.assertAlmostEqual(actual.torques[0][axis],-(rotation[1]-rotation[0])/(2*h),delta=3e-10)

    def test_complete_translational_rotational_torque_checkpoint_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        for cls,slab in product((ReciprocalDipoleEwald,ReciprocalDipolePPPM),(False,True)):
            state=fixture(slab,True);model=model_for(cls,slab,True);frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=[model],dt=.0001,steps=6,pressure=True))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=4,pressure=True))
                for a,b in zip(tail,frames[2:]):
                    for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

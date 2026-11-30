"""Reciprocal-only self/background sums, omitted real pairs and complete restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import combinations,product
import json
from math import erfc,exp,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Ewald,PPPM,ReciprocalEwald,ReciprocalPPPM,State,Cell,SpecialBonds,ZeroBonds,ZeroPair,evaluate
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


PI='3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679'


def fixture(slab=False,charged=False,skew=False):
    return State(range(4),(1.,2.,1.,1.5),((1.,1.8,.3),(1.1,1.,1.),(2.2,1.1,1.5),(2.4,1.9,2.7)),((.01,0.,0.),(0.,.01,0.),(0.,0.,.01),(-.01,0.,0.)),Cell((8.,7.,3. if slab else 8.),(.6 if skew else 0.,0.,0.),(True,True,not slab)),types=(1,2,1,3),charges=(1.,-1.,.5,.25 if charged else -.5))


def real_terms(state,model):
    energy=0.;forces=[[0.]*3 for _ in state.ids];virial=[0.]*6
    for i,j in combinations(range(len(state.ids)),2):
        delta=state.displacement(i,j);r=sqrt(sum(v*v for v in delta))
        if r>=model.cutoff:continue
        charge=state.charges[i]*state.charges[j]/model.dielectric;screen=erfc(model.alpha*r);energy+=charge*screen/r;factor=charge*(screen+2*model.alpha*r/sqrt(pi)*exp(-(model.alpha*r)**2))/r**3;force=tuple(factor*v for v in delta)
        for k,value in enumerate(force):forces[i][k]+=value;forces[j][k]-=value
        for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):virial[k]+=delta[a]*force[b]
    return energy,forces,virial


class ReciprocalOnlyPhysics(TestCase):
    def test_public_settings_roundtrip_and_exclusion_rejection(self):
        import matterweave
        for cls in (ReciprocalEwald,ReciprocalPPPM):
            self.assertIn(cls.__name__,matterweave.__all__);model=cls(cutoff=.1,alpha=.7,dielectric=1.7,neutralizing_background=True);self.assertEqual(potential_from_spec(potential_spec(model)),model)
            with self.assertRaises(ValueError):cls(special_bonds=SpecialBonds(((0,1),),lj=(0.,)*3,coul=(0.,)*3))
        from matterweave import LongRangeQEq
        with self.assertRaises(ValueError):LongRangeQEq(((1,0.,3.),),electrostatics=ReciprocalEwald())

    def test_two_opposite_sites_closed_100_digit_fourier_shells(self):
        state=State((0,1),(1.,1.),((0.,0.,0.),(4.,0.,0.)),((0.,)*3,)*2,Cell((8.,)*3),charges=(1.,-1.));model=ReciprocalEwald(alpha=.7,kmax=1,dielectric=1.7);actual=evaluate(state,(model,),virial=True)
        with localcontext() as context:
            context.prec=100;D=Decimal;p=D(PI);length=D(8);alpha=D(.7);dielectric=D(1.7);lam=(2*p/length)**2/(4*alpha*alpha);coefficient=4/(p*length*dielectric);shell=[(-lam*s).exp()/s for s in (1,2,3)];wanted=coefficient*(shell[0]+4*shell[1]+4*shell[2])-2*alpha/(p.sqrt()*dielectric);wx=coefficient*sum(n*w*(1-2*(D(1)/s+lam)) for s,n,w in zip((1,2,3),(1,4,4),shell));wy=coefficient*(shell[0]+shell[1]*(2-4*lam)+shell[2]*(D(4)/3-8*lam))
        self.assertAlmostEqual(actual.energy,float(wanted),delta=3e-15)
        for a,b in zip(actual.virial,(float(wx),float(wy),float(wy),0.,0.,0.)):self.assertAlmostEqual(a,b,delta=3e-15)
        self.assertLess(max(abs(v) for row in actual.forces for v in row),2e-16)

    def test_single_charge_closed_self_background_and_virial(self):
        state=State((0,),(1.,),((.7,1.2,2.3),),((0.,)*3,),Cell((8.,)*3),charges=(1.,));model=ReciprocalEwald(alpha=.7,kmax=1,neutralizing_background=True);actual=evaluate(state,(model,),virial=True)
        with localcontext() as context:
            context.prec=100;D=Decimal;p=D(PI);length=D(8);alpha=D(.7);lam=(2*p/length)**2/(4*alpha*alpha);coefficient=1/(p*length);shell=[(-lam*s).exp()/s for s in (1,2,3)];background=-p/(2*alpha*alpha*length**3);wanted=coefficient*(3*shell[0]+6*shell[1]+4*shell[2])-alpha/p.sqrt()+background;virial=coefficient*sum(n*w*(1-D(2)/3*(1+lam*s)) for s,n,w in zip((1,2,3),(3,6,4),shell))+background
        self.assertAlmostEqual(actual.energy,float(wanted),delta=3e-15)
        for v in actual.virial[:3]:self.assertAlmostEqual(v,float(virial),delta=3e-15)
        self.assertLess(max(abs(v) for row in actual.forces for v in row),2e-16)
        with self.assertRaises(ValueError):evaluate(state,(replace(model,neutralizing_background=False),))

    def test_coincident_opposite_charges_have_finite_self_only_energy(self):
        state=State((0,1),(1.,1.),((1.,2.,3.),)*2,((0.,)*3,)*2,Cell((8.,)*3),charges=(1.,-1.));actual=evaluate(state,(ReciprocalEwald(alpha=.7,kmax=3),),virial=True);self.assertAlmostEqual(actual.energy,-1.4/sqrt(pi),delta=2e-16);self.assertEqual(actual.forces,((0.,)*3,)*2);self.assertEqual(actual.virial,(0.,)*6)

    def test_real_pair_decomposition_including_charged_tilted_slabs(self):
        for slab,charged,skew in product((False,True),repeat=3):
            state=fixture(slab,charged,skew);options=dict(cutoff=2.5,alpha=.7,kmax=4,dielectric=1.7,neutralizing_background=charged,slab_factor=3. if slab else None);full=evaluate(state,(Ewald(**options),),virial=True);partial=evaluate(state,(ReciprocalEwald(**options),),virial=True);energy,forces,virial=real_terms(state,ReciprocalEwald(**options));self.assertAlmostEqual(full.energy-partial.energy,energy,delta=3e-15)
            for first,second,expected in zip(full.forces,partial.forces,forces):
                for a,b,c in zip(first,second,expected):self.assertAlmostEqual(a-b,c,delta=3e-15)
            for a,b,c in zip(full.virial,partial.virial,virial):self.assertAlmostEqual(a-b,c,delta=3e-15)

    def test_pair_cutoff_and_zero_force_exclusion_graph_do_not_change_reciprocal_sum(self):
        state=fixture();model=ReciprocalEwald(cutoff=.1,alpha=.7,kmax=4);expected=evaluate(state,(model,),virial=True);self.assertEqual(expected,evaluate(state,(replace(model,cutoff=1e100),),virial=True));bonds=ZeroBonds(((0,1,1),(1,2,1),(2,3,1)),((1,),))
        for weights in ((0.,)*3,(1.,)*3):
            graph=SpecialBonds(tuple(row[:-1] for row in bonds.bonds),lj=weights,coul=weights);actual=evaluate(state,(bonds,ZeroPair(2.5,special_bonds=graph),model),virial=True);self.assertEqual(actual.energy,expected.energy);self.assertEqual(actual.forces,expected.forces);self.assertEqual(actual.virial,expected.virial)


@skipUnless(np is not None,'NumPy is optional')
class ReciprocalOnlyArrays(TestCase):
    def test_mesh_real_pair_decomposition_and_cutoff_independence(self):
        for slab,skew,diff in product((False,True),(False,True),('analytic','ik')):
            state=fixture(slab,True,skew);options=dict(cutoff=2.5,alpha=.7,mesh=(16,)*3,order=4,neutralizing_background=True,slab_factor=3. if slab else None,differentiation=diff);full=evaluate(state,(PPPM(**options),),virial=True);model=ReciprocalPPPM(**options);partial=evaluate(state,(model,),virial=True);energy,forces,virial=real_terms(state,model);self.assertAlmostEqual(full.energy-partial.energy,energy,delta=3e-15);np.testing.assert_allclose(np.asarray(full.forces)-partial.forces,forces,atol=3e-15,rtol=0);np.testing.assert_allclose(np.asarray(full.virial)-partial.virial,virial,atol=3e-15,rtol=0);changed=evaluate(state,(replace(model,cutoff=.1),),virial=True);self.assertEqual(changed,partial)

    def test_mesh_gradient_cell_work_momentum_and_direct_convergence(self):
        state=fixture(skew=True);model=ReciprocalPPPM(alpha=.7,mesh=(24,)*3,order=6);actual=evaluate(state,(model,),virial=True);h=1e-5
        for i,k in ((0,0),(1,1),(3,2)):
            energy=[]
            for sign in (-1,1):
                positions=np.array(state.positions);positions[i,k]+=sign*h;energy.append(evaluate(replace(state,positions=positions),(model,)).energy)
            self.assertAlmostEqual(actual.forces[i][k],-(energy[1]-energy[0])/(2*h),delta=2e-9)
        basis=np.asarray(state.cell.vectors)
        for index,(i,j) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energy=[]
            for sign in (-1,1):
                transform=np.eye(3);transform[j,i]+=sign*h;vectors=basis@transform;cell=Cell(vectors.diagonal(),(vectors[1,0],vectors[2,0],vectors[2,1]));energy.append(evaluate(replace(state,positions=np.asarray(state.positions)@transform,cell=cell),(model,)).energy)
            self.assertAlmostEqual(actual.virial[index],-(energy[1]-energy[0])/(2*h),delta=2e-9)
        direct=evaluate(state,(ReciprocalEwald(alpha=.7,kmax=12),),virial=True)
        for diff in ('analytic','ik'):
            fine=evaluate(state,(replace(model,mesh=(32,)*3,order=8,differentiation=diff),),virial=True);self.assertAlmostEqual(fine.energy,direct.energy,delta=2e-8);np.testing.assert_allclose(fine.forces,direct.forces,atol=3e-8,rtol=0)
            if diff=='ik':np.testing.assert_allclose(np.sum(fine.forces,axis=0),0.,atol=2e-15,rtol=0)

    def test_mesh_coincident_charge_cancellation(self):
        state=State((0,1),(1.,1.),((1.,2.,3.),)*2,((0.,)*3,)*2,Cell((8.,)*3),charges=(1.,-1.))
        for diff in ('analytic','ik'):
            actual=evaluate(state,(ReciprocalPPPM(alpha=.7,mesh=(16,)*3,order=4,differentiation=diff),),virial=True);self.assertAlmostEqual(actual.energy,-1.4/sqrt(pi),delta=2e-16);np.testing.assert_array_equal(actual.forces,np.zeros((2,3)));self.assertEqual(actual.virial,(0.,)*6)

    def test_complete_mesh_direct_and_slab_checkpoints(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        for solver,slab in product(('direct','analytic','ik'),(False,True)):
            state=fixture(slab,True,True);options=dict(alpha=.7,neutralizing_background=True,slab_factor=3. if slab else None);model=ReciprocalEwald(kmax=4,**options) if solver=='direct' else ReciprocalPPPM(mesh=(16,)*3,order=4,differentiation=solver,**options);frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,potentials=[model],dt=.0001,steps=6,pressure=True))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=4,pressure=True))
                for a,b in zip(tail,frames[2:]):
                    for key in ('positions','velocities','forces','charges'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_deleted_input_protocol_retains_reciprocal_parameters(self):
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        from matterweave.checkpoint import save_checkpoint,restart
        state=fixture();model=ReciprocalPPPM(alpha=.7,mesh=(16,)*3,order=4)
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'run.json';path.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,charges=state.charges,box=state.cell.lengths,potentials=[potential_spec(model)],dt=.0001,stages=[dict(name='first',steps=3),dict(name='second',steps=4,dt=.0002)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True))
            for mid in (2,3,4,6):
                checkpoint=root/'phase.npz';save_checkpoint(checkpoint,frames[mid]);tail=list(restart(checkpoint,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[mid:]))
                for a,b in zip(tail,frames[mid:]):np.testing.assert_array_equal(a.positions,b.positions);self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.settings.potentials,b.settings.potentials)

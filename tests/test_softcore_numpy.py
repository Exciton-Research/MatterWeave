#!/usr/bin/env python3
"""Independent float64 laws, reference range fallback and physical restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
from unittest.mock import patch

from matterweave import (ActivationSchedule,Cell,NumpySoftCoreLennardJones,
    PeriodicImages,RadialMixture,SoftCoreLennardJones,SpecialBonds,State,evaluate)
from matterweave.native import potential_from_spec,potential_spec

try:import numpy as np
except ImportError:np=None


class NumpySoftCoreRegistration(TestCase):
    def test_unsupported_typed_and_image_compositions_fail_at_construction(self):
        pair=NumpySoftCoreLennardJones()
        with self.assertRaises(ValueError):PeriodicImages(pair)
        with self.assertRaises(ValueError):RadialMixture(((1,1,pair),))

    def test_explicit_style_keeps_existing_reference_specs_unchanged(self):
        reference=SoftCoreLennardJones(.3,1.1,.7)
        accelerated=NumpySoftCoreLennardJones(.3,1.1,.7)
        old=potential_spec(reference);new=potential_spec(accelerated)
        self.assertEqual(old['style'],'softcore_lj');self.assertEqual(new['style'],'softcore_lj_numpy')
        self.assertEqual({k:v for k,v in old.items() if k!='style'},{k:v for k,v in new.items() if k!='style'})
        self.assertEqual(potential_from_spec(json.loads(json.dumps(new))),accelerated)
        self.assertEqual(accelerated.radial(1.3),reference.radial(1.3))
        self.assertEqual(accelerated.activation_derivative(1.3),reference.activation_derivative(1.3))


@skipUnless(np is not None,'NumPy is optional')
class NumpySoftCorePhysics(TestCase):
    def state(self):
        return State((7,19,2),(1.,)*3,((.2,.3,.1),(1.4,.7,.5),(3.9,4.1,4.3)),((0.,)*3,)*3,Cell((6.,)*3))

    def test_pair_energy_force_and_virial_against_100_digit_law(self):
        state=State((7,19),(1.,1.),((.2,.3,.1),(1.4,.7,.5)),((0.,)*3,)*2,Cell((6.,)*3))
        for activation,exponent,softness,mode in product((0.,.2,.7,1.),(.5,2.3),(0.,.5),('none','energy_shift','force_shift')):
            pair=NumpySoftCoreLennardJones(.3,1.1,activation,exponent,softness,cutoff=2.5,cutoff_mode=mode)
            with localcontext() as context:
                context.prec=100;D=Decimal;delta=tuple(D(float(a))-D(float(b)) for a,b in zip(*state.positions));r=sum(v*v for v in delta).sqrt();lam=D(activation);sigma=D(pair.sigma);alpha=D(softness);eps=D(pair.epsilon)
                scale=lam**D(exponent) if lam else D(0)
                def law(radius):
                    q=(radius/sigma)**6;den=alpha*(1-lam)**2+q
                    return 4*eps*scale*(1/den**2-1/den),24*eps*scale*q*(2-den)/(radius*den**3)
                energy,radial=law(r)
                if mode!='none':
                    edge,force=law(D(pair.cutoff));energy-=edge
                    if mode=='force_shift':energy+=(r-D(pair.cutoff))*force;radial-=force
                forces=np.asarray([float(radial*v/r) for v in delta]);work=[float(delta[a]*radial*delta[b]/r) for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
            actual=evaluate(state,[pair],virial=True)
            np.testing.assert_allclose(actual.energy,float(energy),rtol=8e-13,atol=2e-14)
            np.testing.assert_allclose(actual.forces,(forces,-forces),rtol=8e-13,atol=2e-14)
            np.testing.assert_allclose(actual.virial,work,rtol=8e-13,atol=2e-14)

    def test_periodic_many_owner_results_and_newton_balance(self):
        rng=np.random.default_rng(192);positions=np.indices((6,)*3).reshape(3,-1).T*1.3+rng.uniform(-.04,.04,(216,3))
        state=State(range(216),(1.,)*216,positions,np.zeros_like(positions),Cell((7.8,)*3))
        for mode in ('none','energy_shift','force_shift'):
            slow=SoftCoreLennardJones(.2,1.1,.63,cutoff=2.5,cutoff_mode=mode)
            fast=NumpySoftCoreLennardJones(**{k:v for k,v in potential_spec(slow).items() if k!='style'})
            first=evaluate(state,[slow],virial=True);last=evaluate(state,[fast],virial=True)
            np.testing.assert_allclose(last.forces,first.forces,rtol=3e-12,atol=2e-13)
            np.testing.assert_allclose(last.energy,first.energy,rtol=3e-12,atol=2e-13)
            np.testing.assert_allclose(last.virial,first.virial,rtol=3e-12,atol=2e-13)
            np.testing.assert_allclose(np.sum(last.forces,axis=0),0.,rtol=0,atol=2e-12)

    def test_coordinate_and_affine_energy_derivatives(self):
        state=self.state();pair=NumpySoftCoreLennardJones(.3,1.1,.61,cutoff=2.5,cutoff_mode='force_shift');actual=evaluate(state,[pair],virial=True);h=1e-5
        for axis in range(3):
            values=[]
            for sign in (-1,1):
                positions=np.array(state.positions);positions[0,axis]+=sign*h
                values.append(evaluate(replace(state,positions=positions),[pair]).energy)
            self.assertAlmostEqual(-(values[1]-values[0])/(2*h),actual.forces[0][axis],delta=2e-8)
        values=[]
        for sign in (-1,1):
            lengths=list(state.cell.lengths);lengths[0]*=1+sign*h
            positions=np.array(state.positions);positions[:,0]*=1+sign*h
            values.append(evaluate(replace(state,positions=positions,cell=Cell(lengths)),[pair]).energy)
        self.assertAlmostEqual(-(values[1]-values[0])/(2*h),actual.virial[0],delta=2e-8)

    def test_guarded_fallback_handles_dimensions_weights_and_cutoff_shell(self):
        from matterweave.softcore_accumulation import _evaluate_softcore
        base=self.state();pair=NumpySoftCoreLennardJones(.3,1.1,.7,cutoff=2.5)
        cases=[(replace(base,cell=None),pair),(replace(base,cell=Cell((6.,)*3,(.2,.1,.3))),pair),
               (replace(base,positions=np.asarray(base.positions,dtype=np.float32)),pair),
               (base,replace(pair,special_bonds=SpecialBonds(((7,19),),lj=(.5,1.,1.)))),
               (replace(base,positions=((0.,0.,0.),(2.5,0.,0.),(4.,4.,4.))),pair)]
        r=1e150;extreme=State((0,1),(1.,1.),((0.,)*3,(r,0.,0.)),((0.,)*3,)*2,Cell((4*r,1e-100,1e-100),periodic=(False,)*3))
        cases.append((extreme,NumpySoftCoreLennardJones(1.,1e100,1.,cutoff=1.5*r)))
        cases.append((replace(extreme,cell=Cell((4*r,)*3)),cases[-1][1]))
        for state,model in cases:
            with patch('matterweave.softcore_accumulation._evaluate_softcore',wraps=_evaluate_softcore) as fallback:
                actual=evaluate(state,[model],virial=True)
            self.assertTrue(fallback.called)
            reference=potential_from_spec(dict(potential_spec(model),style='softcore_lj'))
            self.assertEqual(actual,evaluate(state,[reference],virial=True))
        self.assertNotEqual(evaluate(extreme,[cases[-1][1]],virial=True).virial[0],0.)

    def test_late_fallback_does_not_partially_update_incoming_virial(self):
        from matterweave.softcore_accumulation import _evaluate_softcore
        positions=np.indices((8,8,4)).reshape(3,-1).T*1.3
        positions[-2:]=((7.,7.,7.),(9.5,7.,7.))
        state=State(range(256),(1.,)*256,positions,np.zeros_like(positions),Cell((10.4,)*3))
        pair=NumpySoftCoreLennardJones(.2,1.1,.7,cutoff=2.5)
        first=[1.,2.,3.,4.,5.,6.];last=first.copy()
        expected=_evaluate_softcore(pair,state,first)
        actual=pair._evaluate(state,last)
        self.assertEqual(actual,expected);self.assertEqual(first,last)

    def test_overlap_and_resource_bounds_match_reference(self):
        state=replace(self.state(),positions=((.2,.3,.1),)*3)
        for activation in (0.,.7,1.):
            model=NumpySoftCoreLennardJones(activation=activation)
            if activation==1:
                with self.assertRaises(ValueError):evaluate(state,[model])
            else:
                actual=evaluate(state,[model]);self.assertEqual(actual.forces,((0.,)*3,)*3)
            with self.assertRaises(ValueError):evaluate(state,[replace(model,max_pairs=1)])
        with self.assertRaises(ValueError):evaluate(self.state(),[NumpySoftCoreLennardJones(max_atoms=2)])

    def test_checkpoint_and_activation_schedule_preserve_fast_kernel_exactly(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        state=self.state();base=NumpySoftCoreLennardJones(.3,1.1,.7,cutoff=2.5,cutoff_mode='force_shift')
        for model in (base,ActivationSchedule(base,((0,.3),(7,.8),(20,.6)),every=2)):
            frames=list(periodic_md(state.positions,state.velocities,state.cell,potentials=[model],dt=.002,steps=12,pressure=True))
            with TemporaryDirectory() as temporary:
                path=Path(temporary)/'phase.npz';save_checkpoint(path,frames[5]);tail=list(restart(path,steps=7,pressure=True))
            for first,last in zip(frames[5:],tail):
                for name in ('positions','velocities','forces'):
                    self.assertEqual(getattr(first,name).tobytes(),getattr(last,name).tobytes())
                self.assertEqual(first.potential_energy,last.potential_energy);self.assertEqual(first.pressure_tensor,last.pressure_tensor)
            restored=tail[-1].settings.potentials[0]
            self.assertIs(type(restored.model if isinstance(restored,ActivationSchedule) else restored),NumpySoftCoreLennardJones)

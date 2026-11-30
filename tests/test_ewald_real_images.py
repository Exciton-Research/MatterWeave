"""Screened lattice-image sums, physical-image exclusions and complete restart."""

from dataclasses import replace
from itertools import product
from math import erfc,exp,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (EwaldReal,DipoleEwaldReal,PeriodicImages,ImageSpecialBonds,SpecialBonds,
                         Ewald,DipoleEwald,ReciprocalEwald,ReciprocalDipoleEwald,State,Cell,evaluate)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def system(skew=False):return State((0,1),(1.,2.),((.1,.2,.3),(.7,.5,.8)),((.01,0.,0.),(0.,.01,0.)),Cell((1.4,1.5,1.6),(.2,-.1,.15) if skew else (0.,)*3),types=(1,2),charges=(.2,-.2),semiaxes=((.08,.1,.12),(.1,.12,.14)),quaternions=((.9,.2,.3,.1),(.8,-.1,.2,.3)),angular_momenta=((.001,.002,.003),(-.001,.003,.001)))


def model(body):return DipoleEwaldReal(2.1,((1,.02,.03,.04),(2,.03,-.01,.02)),alpha=.6) if body else EwaldReal(2.1,alpha=.6)


def dot(a,b):return sum(x*y for x,y in zip(a,b))


def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def oracle(s,p,body,weights=None):
    weights={} if weights is None else weights;forces=[[0.]*3 for _ in s.ids];torques=[[0.]*3 for _ in s.ids];energy=0.;virial=[0.]*9;moments=p.space_dipoles(s) if body else ((0.,)*3,)*len(s.ids)
    for i,j in product(range(len(s.ids)),repeat=2):
        for shift in product(*(range(-4,5) if periodic else (0,) for periodic in s.cell.periodic)):
            if i==j and shift==(0,0,0):continue
            translation=s.cell.cartesian(shift);delta=tuple(x-y-v for x,y,v in zip(s.positions[i],s.positions[j],translation));squared=dot(delta,delta);radius=sqrt(squared)
            if not radius<p.cutoff:continue
            a=p.alpha;gaussian=exp(-(a*radius)**2)/sqrt(pi);b0=erfc(a*radius)/radius;b1=(b0+2*a*gaussian)/squared;b2=(3*b1+4*a**3*gaussian)/squared;b3=(5*b2+8*a**5*gaussian)/squared;missing=1-weights.get((s.ids[i],s.ids[j],*shift),1.);b0-=missing/radius;b1-=missing/radius**3;b2-=3*missing/radius**5;b3-=15*missing/radius**7;qi,qj=s.charges[i],s.charges[j];mi,mj=moments[i],moments[j];first,second=dot(mi,delta),dot(mj,delta);angular=dot(mi,mj)+qi*second-qj*first;value=(qi*qj*b0+angular*b1-first*second*b2)/p.dielectric;radial=qi*qj*b1+angular*b2-first*second*b3;force=tuple((radial*d-b1*(qi*v-qj*u)+b2*(second*u+first*v))/p.dielectric for d,u,v in zip(delta,mi,mj));field=tuple(((qj*b1+b2*second)*d-b1*v)/p.dielectric for d,v in zip(delta,mj));torque=cross(mi,field);energy+=value/2
            for k,v in enumerate(force):forces[i][k]+=v;torques[i][k]+=torque[k]
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):virial[k]+=delta[a]*force[b]/2
    return energy,forces,torques,virial


class ScreenedImagePhysics(TestCase):
    def test_explicit_double_neighbor_lattice_sum_and_self_images(self):
        for body,skew,periodic in product((False,True),(False,True),((True,True,True),(True,True,False),(True,False,False))):
            s=system(skew);s=replace(s,cell=replace(s.cell,periodic=periodic));p=model(body);actual=evaluate(s,(PeriodicImages(p),),virial=True);energy,forces,torques,virial=oracle(s,p,body);self.assertAlmostEqual(actual.energy,energy,delta=3e-13)
            for a,b in zip(actual.forces,forces):
                for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-13)
            for a,b in zip(actual.torques or ((0.,)*3,)*2,torques):
                for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-13)
            for a,b in zip((*actual.virial,*(actual.virial_lower if body else (actual.virial[3],actual.virial[4],actual.virial[5]))),virial):self.assertAlmostEqual(a,b,delta=3e-13)
            single=replace(s,ids=(0,),masses=(1.,),positions=(s.positions[0],),velocities=(s.velocities[0],),types=(1,),charges=(.2,),semiaxes=(s.semiaxes[0],),quaternions=(s.quaternions[0],),angular_momenta=(s.angular_momenta[0],));result=evaluate(single,(PeriodicImages(p),),virial=True);self.assertEqual(result.forces,((0.,)*3,));self.assertNotEqual(result.energy,0.)

    def test_lifted_pair_and_self_bond_weights_affect_only_selected_images(self):
        for body,self_edge in product((False,True),repeat=2):
            s=system(True);p=model(body);edges=((0,0,1,0,0),) if self_edge else ((0,1,1,0,0),);special=ImageSpecialBonds(edges,lj=(1.,)*3,coul=(.3,1.,1.));weights={(0,0,1,0,0):.3,(0,0,-1,0,0):.3} if self_edge else {(0,1,1,0,0):.3,(1,0,-1,0,0):.3};actual=evaluate(s,(PeriodicImages(p,image_special_bonds=special),),virial=True);energy,forces,torques,virial=oracle(s,p,body,weights);self.assertAlmostEqual(actual.energy,energy,delta=3e-13)
            for a,b in zip(actual.forces,forces):
                for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-13)
            if body:
                for a,b in zip(actual.torques,torques):
                    for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=3e-13)

    def test_periodic_full_real_reciprocal_partition_and_metadata(self):
        for body in (False,True):
            s=system(True);p=model(body);special=ImageSpecialBonds(((0,1,1,0,0),),lj=(1.,)*3,coul=(.3,1.,1.));real=PeriodicImages(p,image_special_bonds=special);common=dict(cutoff=p.cutoff,alpha=p.alpha,kmax=5,dielectric=p.dielectric);full=PeriodicImages(DipoleEwald(dipoles=p.dipoles,**common) if body else Ewald(**common),image_special_bonds=special);reciprocal=ReciprocalDipoleEwald(dipoles=p.dipoles,**common) if body else ReciprocalEwald(**common);a=evaluate(s,(full,),virial=True);b=evaluate(s,(real,reciprocal),virial=True);self.assertAlmostEqual(a.energy,b.energy,delta=3e-14)
            for first,second in zip(a.forces,b.forces):
                for x,y in zip(first,second):self.assertAlmostEqual(x,y,delta=3e-14)
            if body:
                for first,second in zip(a.torques,b.torques):
                    for x,y in zip(first,second):self.assertAlmostEqual(x,y,delta=3e-14)
            self.assertEqual(potential_from_spec(potential_spec(real)),real)

    def test_limits_ordinary_exclusion_guard_and_open_system_fallback(self):
        s=system()
        with self.assertRaises(ValueError):PeriodicImages(replace(model(False),special_bonds=SpecialBonds(((0,1),),lj=(0.,)*3)))
        for p in (PeriodicImages(model(False),max_images=1),PeriodicImages(replace(model(False),max_pairs=1))):
            with self.assertRaises(ValueError):evaluate(s,(p,))
        open_state=replace(s,cell=None);p=model(False);self.assertEqual(evaluate(open_state,(PeriodicImages(p),),virial=True),evaluate(open_state,(p,),virial=True))
        tiny=replace(s,cell=None,positions=((0.,)*3,(1e-200,0.,0.)),charges=(1e-200,1e-200));p=EwaldReal(2e-200,alpha=0.);self.assertEqual(evaluate(tiny,(PeriodicImages(p),)).energy,evaluate(tiny,(p,)).energy)


@skipUnless(np is not None,'NumPy is optional')
class ScreenedImageDynamics(TestCase):
    def test_complete_primitive_cell_force_and_body_torque_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        for body in (False,True):
            s=system(True);p=PeriodicImages(model(body));geometry=dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta) if body else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[p],dt=.0001,steps=6,pressure=True,**geometry))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[2]);tail=list(restart(path,steps=4,pressure=True))
                for a,b in zip(tail,frames[2:]):
                    for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                        if getattr(b,key) is not None:np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

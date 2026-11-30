"""Charged-group corrections, unwrapped dipoles and implicit charge geometry."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product,repeat
from math import cos,hypot,pi,sin
from random import Random
from unittest import TestCase,skipUnless

from matterweave import State,Cell,DipoleMoment,dipole_moment,NMPair
from tests.test_charge_sites import system,model

try:
    import numpy as np
except ImportError:
    np=None


def oracle(state,ids=None,center='mass',moments=None,sites=None):
    """100-digit raw charge moment minus total charge times atomic center."""
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;indices=tuple(i for i,pid in enumerate(state.ids) if ids is None or pid in ids)
        if not indices:return (0.,)*3
        masses=tuple(D(state.masses[i]) if center=='mass' else D(1) for i in indices);total=sum(masses);origin=tuple(sum(m*D(state.positions[i][k]) for i,m in zip(indices,masses))/total for k in range(3));charge=sum(D(state.charges[i]) for i in indices);sites=state.positions if sites is None else sites;moments=((0.,)*3,)*len(state.ids) if moments is None else moments
        return tuple(float(sum(D(state.charges[i])*D(sites[i][k])+D(moments[i][k]) for i in indices)-charge*origin[k]) for k in range(3))


class DipoleAnalysisPhysics(TestCase):
    def test_closed_neutral_charged_and_singleton_moments(self):
        s=State((91,-7),(1.,3.),((0.,)*3,(1.,0.,0.)),((0.,)*3,)*2,charges=(1.,-1.));r=dipole_moment(s);self.assertIsInstance(r,DipoleMoment);self.assertEqual(r.vector,(-1.,0.,0.));self.assertEqual(r.magnitude,1.)
        s=replace(s,charges=(1.,2.));self.assertEqual(dipole_moment(s).vector,(-.25,0.,0.));self.assertEqual(dipole_moment(s,center='geometry').vector,(.5,0.,0.));self.assertEqual(dipole_moment(s).center,(.75,0.,0.));self.assertEqual(dipole_moment(s).charge,3.)
        r=dipole_moment(s,ids=(91,),dipoles=((.1,.2,.3),(0.,)*3));self.assertEqual(r.vector,(.1,.2,.3));self.assertEqual(r.ids,(91,));self.assertEqual(dipole_moment(s,ids=()).magnitude,0.)

    def test_100_digit_literal_moments_and_charged_groups(self):
        rng=Random(913)
        for case in range(20):
            s=State(range(7),tuple(rng.uniform(.5,3) for i in range(7)),tuple(tuple(rng.uniform(-3,3) for k in range(3)) for i in range(7)),((0.,)*3,)*7,charges=tuple(rng.uniform(-1,1) for i in range(7)));moments=tuple(tuple(rng.uniform(-.3,.3) for k in range(3)) for i in range(7))
            for center,ids in product(('mass','geometry'),(None,(0,2,5))):
                expected=oracle(s,ids,center,moments);actual=dipole_moment(s,ids=ids,center=center,dipoles=moments)
                for a,b in zip(actual.vector,expected):self.assertAlmostEqual(a,b,delta=2e-15)
                self.assertEqual(actual.magnitude,hypot(*actual.vector))

    def test_large_translation_storage_order_and_unwrapped_positions(self):
        s=State((0,4,9),(1.,2.,1.),((0.,1.,2.),(2.,3.,4.),(4.,1.,0.)),((0.,)*3,)*3,Cell((8.,9.,10.),(.3,-.2,.4)),charges=(.5,.25,-.125));shift=2.**45
        moved=replace(s,positions=tuple(tuple(v+shift for v in row) for row in s.positions))
        for center in ('mass','geometry'):
            r=dipole_moment(s,center=center);actual=dipole_moment(moved,center=center)
            for a,b in zip(actual.vector,r.vector):self.assertAlmostEqual(a,b,delta=3e-16)
            order=(2,0,1);permuted=replace(s,ids=tuple(s.ids[i] for i in order),masses=tuple(s.masses[i] for i in order),positions=tuple(s.positions[i] for i in order),charges=tuple(s.charges[i] for i in order));actual=dipole_moment(permuted,center=center)
            for a,b in zip(actual.vector,r.vector):self.assertAlmostEqual(a,b,delta=4e-16)
        unwrapped=replace(s,positions=(s.positions[0],s.cell.cartesian((2,-1,3)),s.positions[2]));self.assertNotEqual(dipole_moment(unwrapped).vector,dipole_moment(s).vector)

    def test_body_axes_and_laboratory_moments_add_to_charges(self):
        s=State((0,1),(1.,1.),((0.,)*3,(1.,0.,0.)),((0.,)*3,)*2,charges=(1.,-1.),types=(1,2),semiaxes=((.2,.3,.4),(0.,)*3),quaternions=((cos(pi/4),0.,0.,sin(pi/4)),(1.,0.,0.,0.)))
        r=dipole_moment(s,body_dipoles=((1,1.,0.,0.),(2,0.,0.,0.)));expected=(-1.,1.,0.)
        for a,b in zip(r.vector,expected):self.assertAlmostEqual(a,b,delta=3e-16)
        lab=dipole_moment(s,dipoles=((0.,1.,0.),(0.,)*3))
        for a,b in zip(r.vector,lab.vector):self.assertAlmostEqual(a,b,delta=3e-16)
        with self.assertRaises(ValueError):dipole_moment(s,body_dipoles=((1,1.,0.,0.),(2,1.,0.,0.)))

    def test_tip4p_atomic_center_and_hydrogens_outside_selected_group(self):
        s=system();m=model();sites=m.site_positions(s)
        for center,ids in product(('mass','geometry'),(None,(0,),(0,1,2),(0,3,6),())):
            actual=dipole_moment(s,ids=ids,center=center,charge_sites=m);expected=oracle(s,ids,center,sites=sites)
            for a,b in zip(actual.vector,expected):self.assertAlmostEqual(a,b,delta=8e-16)
        oxygen=dipole_moment(s,ids=(0,),charge_sites=m);expected=tuple(s.charges[0]*(site-x) for site,x in zip(sites[0],s.positions[0]))
        for a,b in zip(oxygen.vector,expected):self.assertAlmostEqual(a,b,delta=3e-16)
        # Changing a hydrogen's unwrap flag leaves its closest-image M shift
        # unchanged, while its own unwrapped charge contribution changes.
        moved=replace(s,positions=(s.positions[0],tuple(a+b for a,b in zip(s.positions[1],s.cell.cartesian((2,-1,3)))),*s.positions[2:]));a=dipole_moment(moved,ids=(0,),charge_sites=m)
        for first,second in zip(a.vector,oxygen.vector):self.assertAlmostEqual(first,second,delta=1e-15)

    def test_extreme_units_and_stable_norm(self):
        for length,charge in ((1e-200,1e200),(1e200,1e-200),(1e-200,1.),(1e200,1.)):
            s=State((0,1),(1.,1.),((0.,)*3,(length,length,length)),((0.,)*3,)*2,charges=(charge,-charge));r=dipole_moment(s);expected=-length*charge
            for value in r.vector:self.assertAlmostEqual(value/expected,1.,delta=3e-16)
            self.assertAlmostEqual(r.magnitude/abs(expected),3**.5,delta=3e-16)
        s=State((0,1),(1e308,1e308),((0.,)*3,(1.,0.,0.)),((0.,)*3,)*2,charges=(1.,-1.));self.assertEqual(dipole_moment(s).vector,(-1.,0.,0.))
        s=State((0,1),(1e-300,1e300),((1e300,0.,0.),(0.,)*3),((0.,)*3,)*2,charges=(0.,1e300));r=dipole_moment(s);self.assertAlmostEqual(r.center[0]/1e-300,1.,delta=3e-16);self.assertAlmostEqual(r.vector[0],oracle(s)[0],delta=3e-16)

    def test_invalid_inputs_and_empty_group(self):
        s=system()
        for kwargs in (dict(center='wrong'),dict(ids=(999,)),dict(ids=(0,0)),dict(max_atoms=1),dict(max_atoms=True),dict(dipoles=((0.,)*3,)),dict(dipoles=((float('nan'),0.,0.),)*8),dict(dipoles=(),body_dipoles=()),dict(charge_sites=object()),dict(body_dipoles=((1,1.,0.,0.),))):
            with self.assertRaises(ValueError):dipole_moment(s,**kwargs)
        self.assertEqual(dipole_moment(s,ids=()),DipoleMoment((),(0.,)*3,0.,(0.,)*3,0.))
        with self.assertRaises(ValueError):dipole_moment(s,dipoles=repeat((0.,)*3))


@skipUnless(np is not None,'requires arrays extra')
class DipoleAnalysisContinuation(TestCase):
    def test_group_moments_after_exact_ensemble_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_mofff import system as four_sites
        s=replace(four_sites(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return tuple(dipole_moment(current,ids=ids,center=center,body_dipoles=((1,.1,.2,.3),(2,.2,-.1,.3)) if current.semiaxes is not None else None) for ids,center in product((None,(0,2)),('mass','geometry')))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

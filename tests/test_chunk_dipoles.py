"""Chunk charge corrections, body moments and implicit charge geometry."""

from dataclasses import replace
from itertools import product,repeat
from math import cos,pi,sin
from unittest import TestCase,skipUnless

from matterweave import State,Cell,chunk_dipoles
from tests.test_dipole_analysis import oracle
from tests.test_charge_sites import system as water_system,model as water_model
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    return State(range(4),(1.,3.,2.,4.),((0.,0.,0.),(1.,0.,0.),(0.,2.,0.),(0.,3.,0.)),((0.,)*3,)*4,charges=(1.,2.,-.5,.25))


class ChunkDipolePhysics(TestCase):
    def test_closed_charged_corrections_and_empty_chunks(self):
        s=fixture();r=chunk_dipoles(s,(1,1,2,2),chunks=(1,2,3));first,second,empty=r.chunks;self.assertEqual(first.label,1);self.assertEqual(first.ids,(0,1));self.assertEqual(first.charge,3.);self.assertEqual(first.center,(.75,0.,0.));self.assertEqual(first.vector,(-.25,0.,0.));self.assertEqual(chunk_dipoles(s,(1,1,2,2),center='geometry').chunks[0].vector,(.5,0.,0.));self.assertEqual(empty.vector,(0.,)*3);self.assertEqual(empty.magnitude,0.);self.assertEqual(r.ids,(0,1,2,3));self.assertEqual(second.charge,-.25)

    def test_100_digit_per_chunk_lab_moments_and_groups(self):
        s=fixture();moments=((.1,.2,.3),(-.2,.3,.1),(.2,-.1,.4),(-.3,.2,-.1));labels=(1,3,3,0)
        for ids,center in product((None,(0,2),()),('mass','geometry')):
            r=chunk_dipoles(s,labels,ids=ids,center=center,dipoles=moments,chunks=(1,2,3))
            for chunk in r.chunks:
                expected=oracle(s,chunk.ids,center,moments)
                for a,b in zip(chunk.vector,expected):self.assertAlmostEqual(a,b,delta=4e-16)

    def test_body_orientation_and_permanent_moments(self):
        q=(cos(pi/4),0.,0.,sin(pi/4));s=replace(fixture(),semiaxes=((.2,.3,.4),)*4,quaternions=(q,)*4);r=chunk_dipoles(s,(1,1,2,2),body_dipoles=((1,1.,0.,0.),));expected=chunk_dipoles(s,(1,1,2,2),dipoles=((0.,1.,0.),)*4)
        for a,b in zip(r.chunks,expected.chunks):
            for x,y in zip(a.vector,b.vector):self.assertAlmostEqual(x,y,delta=5e-16)

    def test_tip4p_hydrogens_outside_owner_chunk_and_group(self):
        s=water_system();model=water_model();labels=(1,2,2,1,3,3,0,0);sites=model.site_positions(s)
        for ids,center in product((None,(0,3),()),('mass','geometry')):
            r=chunk_dipoles(s,labels,ids=ids,center=center,charge_sites=model)
            for chunk in r.chunks:
                expected=oracle(s,chunk.ids,center,sites=sites)
                for a,b in zip(chunk.vector,expected):self.assertAlmostEqual(a,b,delta=2e-15)

    def test_translation_permutation_and_extreme_mass_ratio(self):
        s=fixture();labels=(1,1,2,2);a=chunk_dipoles(s,labels);moved=replace(s,positions=tuple(tuple(v+2**40 for v in row) for row in s.positions));b=chunk_dipoles(moved,labels)
        for first,second in zip(a.chunks,b.chunks):
            for x,y in zip(first.vector,second.vector):self.assertAlmostEqual(x,y,delta=5e-16)
        order=(2,0,3,1);other=chunk_dipoles(permuted(s,order),tuple(labels[i] for i in order));self.assertEqual(tuple(c.vector for c in other.chunks),tuple(c.vector for c in a.chunks));s=State((0,1),(1e-300,1e300),((1e300,1e300,-1e300),(0.,)*3),((0.,)*3,)*2,charges=(0.,1e300));r=chunk_dipoles(s,(1,1))
        for value,sign in zip(r.chunks[0].center,(1.,1.,-1.)):self.assertAlmostEqual(value/1e-300,sign,delta=3e-16)
        for value,sign in zip(r.chunks[0].vector,(-1.,-1.,1.)):self.assertAlmostEqual(value,sign,delta=3e-16)
        tiny=replace(s,positions=((1e280,1e280,-1e280),(0.,)*3),charges=(0.,0.));self.assertEqual(chunk_dipoles(tiny,(1,1)).chunks[0].center,(1e-320,1e-320,-1e-320))

    def test_invalid_inputs_and_bounded_lab_fields(self):
        s=fixture()
        for labels,options in (((),{}),((1,1,2,2),dict(center='wrong')),((1,1,2,2),dict(max_atoms=1)),((1,1,2,2),dict(dipoles=repeat((0.,)*3))),((1,1,2,2),dict(dipoles=(),body_dipoles=())),((1,1,2,2),dict(charge_sites=object()))):
            with self.assertRaises(ValueError):chunk_dipoles(s,labels,**options)


@skipUnless(np is not None,'requires arrays extra')
class ChunkDipoleContinuation(TestCase):
    def test_chunk_moments_after_exact_body_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(fixture(),cell=Cell((8.,9.,10.)),positions=tuple(tuple(v+2. for v in row) for row in fixture().positions));p=NMPair(epsilon=.03);geometry=dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,charges=s.charges,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry))
        def observe(frame):return chunk_dipoles(replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta),(1,1,2,2),body_dipoles=((1,.1,.2,.3),))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);self.assertEqual([observe(frame) for frame in restart(path,steps=5,pressure=True)],[observe(frame) for frame in frames[3:]])

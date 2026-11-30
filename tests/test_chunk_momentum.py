"""Chunk momentum projections, independent energy rescaling and preserved state."""

from dataclasses import fields,replace
from itertools import product,repeat
from unittest import TestCase,skipUnless

from matterweave import (Cell,State,chunk_momentum_correction,remove_chunk_momentum,
    center_of_mass_velocity,angular_momentum)
from tests.test_momentum import oracle,disparate_rotation
from tests.test_mofff import system
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    s=system();return State(range(8),(1.,2.,3.,4.)*2,s.positions+tuple(tuple(v+d for v,d in zip(row,(2.,3.,1.))) for row in s.positions),s.velocities+tuple(tuple(v+d for v,d in zip(row,(.1,-.2,.3))) for row in s.velocities),Cell((16.,)*3),types=s.types*2,charges=s.charges*2)


def subset(s,ids):
    indices=tuple(s.ids.index(pid) for pid in ids);return State(ids,tuple(s.masses[i] for i in indices),tuple(s.positions[i] for i in indices),tuple(s.velocities[i] for i in indices))


class ChunkMomentumPhysics(TestCase):
    def test_100_digit_independent_chunk_projections(self):
        s=fixture();labels=(1,)*4+(2,)*4
        for flags,angular,rescale in product(((1,1,1),(1,0,1),(0,0,0)),(False,True),(False,True)):
            result=chunk_momentum_correction(s,labels,linear=flags,angular=angular,rescale=rescale)
            for chunk in result.chunks:
                expected,omega,factor=oracle(subset(s,chunk.ids),flags,angular,rescale)
                for row,target in zip(subset(result.state,chunk.ids).velocities,expected):
                    for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=1e-15)
                for a,b in zip(chunk.removed_angular_velocity,omega):self.assertAlmostEqual(a,b,delta=3e-16)
                self.assertAlmostEqual(chunk.rescale_factor/factor,1.,delta=5e-15)

    def test_each_chunk_zero_momentum_and_energy_conservation(self):
        s=fixture();result=chunk_momentum_correction(s,(1,)*4+(2,)*4,angular=True,rescale=True)
        for chunk in result.chunks:
            self.assertAlmostEqual(chunk.kinetic_after/chunk.kinetic_before,1.,delta=5e-16)
            for value in center_of_mass_velocity(result.state,ids=chunk.ids):self.assertAlmostEqual(value,0.,delta=3e-16)
            for value in angular_momentum(result.state,ids=chunk.ids,intrinsic=False):self.assertAlmostEqual(value,0.,delta=2e-15)
        twice=remove_chunk_momentum(result.state,(1,)*4+(2,)*4,angular=True)
        for row,other in zip(twice.velocities,result.state.velocities):
            for a,b in zip(row,other):self.assertAlmostEqual(a,b,delta=3e-16)

    def test_empty_first_and_zero_remaining_chunks_rescale_independently(self):
        s=fixture();result=chunk_momentum_correction(s,(2,)*4+(3,)*4,chunks=(1,2,3),rescale=True);self.assertEqual(result.chunks[0].rescale_factor,1.)
        for chunk in result.chunks[1:]:self.assertAlmostEqual(chunk.kinetic_after/chunk.kinetic_before,1.,delta=5e-16)
        s=State(range(3),(1.,)*3,((0.,)*3,)*3,((1.,0.,0.),(-1.,0.,0.),(2.,0.,0.)));result=chunk_momentum_correction(s,(1,1,2),rescale=True);self.assertEqual(result.state.velocities,s.velocities[:2]+((0.,)*3,));self.assertEqual(result.chunks[1].kinetic_after,0.);self.assertEqual(result.chunks[1].rescale_factor,1.)

    def test_selected_owners_zero_labels_spin_and_other_fields_preserved(self):
        base=fixture();labels=(0,1,1,2,2,2,3,3);chosen=(0,1,2,4,6)
        for geometry in ({},dict(radii=(.2,)*8,angular_velocities=((.1,.2,.3),)*8),dict(semiaxes=((.2,.3,.4),)*8,angular_momenta=((.01,.02,.03),)*8)):
            s=replace(base,removed_dof=1,**geometry);result=chunk_momentum_correction(s,labels,ids=chosen,linear=(1,0,1));self.assertEqual(result.ids,(1,2,4,6))
            for i in (0,3,5,7):self.assertEqual(result.state.velocities[i],s.velocities[i])
            for i in range(8):self.assertEqual(result.state.velocities[i][1],s.velocities[i][1])
            for field in fields(s):
                if field.name!='velocities':self.assertEqual(getattr(result.state,field.name),getattr(s,field.name))
        self.assertIs(remove_chunk_momentum(base,labels,ids=()),base);self.assertIs(remove_chunk_momentum(base,labels,linear=(0,0,0)),base)

    def test_permutation_large_boost_and_disparate_energy_ratio(self):
        s=fixture();labels=(1,)*4+(2,)*4;order=(7,2,0,5,1,6,4,3);other=remove_chunk_momentum(permuted(s,order),tuple(labels[i] for i in order),angular=True);expected=remove_chunk_momentum(s,labels,angular=True)
        for i,row in zip(order,other.velocities):
            for a,b in zip(row,expected.velocities[i]):self.assertAlmostEqual(a,b,delta=4e-16)
        exact=State(range(4),(1.,)*4,((0.,)*3,)*4,((1.,2.,3.),(3.,4.,5.),(2.,4.,6.),(4.,6.,8.)));shifted=replace(exact,velocities=tuple(tuple(v+2**45 for v in row) for row in exact.velocities));self.assertEqual(remove_chunk_momentum(exact,(1,1,2,2)).velocities,remove_chunk_momentum(shifted,(1,1,2,2)).velocities)
        s=disparate_rotation();result=chunk_momentum_correction(s,(2,)*8,chunks=(1,2),angular=True,rescale=True);chunk=result.chunks[1];self.assertGreater(chunk.rescale_factor,1e299);self.assertAlmostEqual(chunk.kinetic_after/chunk.kinetic_before,1.,delta=4e-16)

    def test_invalid_options_even_for_empty_chunks(self):
        s=fixture()
        for labels,options in ((repeat(1),{}),((0,)*8,dict(linear=(1,2,0))),((0,)*8,dict(angular=1)),((0,)*8,dict(rescale=1)),((0,)*8,dict(eigen_tolerance=1)),((1,)*8,dict(max_atoms=1)),((1,)*8,dict(chunks=(2,))),((1,)*8,dict(chunks=(1,2),max_chunks=1))):
            with self.assertRaises(ValueError):chunk_momentum_correction(s,labels,**options)


@skipUnless(np is not None,'requires arrays extra')
class ChunkMomentumContinuation(TestCase):
    def test_same_chunk_correction_after_body_checkpoint(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();p=NMPair(epsilon=.03);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=6,pressure=True,semiaxes=((.2,.3,.4),)*8,angular_momenta=((.01,.02,.03),)*8))
        def observe(frame):return chunk_momentum_correction(replace(s,positions=frame.positions,velocities=frame.velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta),(1,)*4+(2,)*4,angular=True,rescale=True)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);self.assertEqual([observe(frame) for frame in restart(path,steps=3,pressure=True)],[observe(frame) for frame in frames[3:]])

"""Chunk thermal normalization, energy decomposition and empty labels."""

from dataclasses import replace
from itertools import repeat
from unittest import TestCase

from matterweave import State,chunk_kinetics


def fixture():
    return State(range(5),(1.,3.,2.,4.,5.),((0.,)*3,)*5,((1.,0.,0.),(3.,0.,0.),(0.,2.,0.),(0.,4.,0.),(100.,100.,100.)))


class ChunkKineticPhysics(TestCase):
    def test_closed_two_chunk_energy_and_com_decomposition(self):
        s=fixture();r=chunk_kinetics(s,(1,1,2,2,0));self.assertEqual(r.ids,(0,1,2,3));self.assertEqual(r.energy,50.);self.assertEqual(r.degrees_of_freedom,12.);self.assertEqual(r.temperature,100/12);first,second=r.chunks;self.assertEqual(first.mass,4.);self.assertEqual(first.center_velocity,(2.5,0.,0.));self.assertEqual(first.lab_energy,14.);self.assertEqual(first.com_energy,12.5);self.assertEqual(first.internal_energy,1.5);self.assertAlmostEqual(second.internal_energy,8/3,delta=5e-16)
        centered=chunk_kinetics(s,(1,1,2,2,0),remove_com=True);self.assertAlmostEqual(centered.energy,25/6,delta=9e-16);self.assertAlmostEqual(centered.temperature,25/36,delta=2e-16)
        for record in r.chunks:self.assertAlmostEqual(record.lab_energy,record.com_energy+record.internal_energy,delta=8e-15)

    def test_empty_chunks_and_group_filtered_denominator(self):
        s=fixture();r=chunk_kinetics(s,(1,1,2,2,0),chunks=(1,2,3),ids=iter((0,1)),chunk_dof=2.);self.assertEqual(tuple(c.count for c in r.chunks),(2,0,0));self.assertEqual(r.degrees_of_freedom,12.);self.assertEqual(r.chunks[2].temperature,0.);self.assertEqual(r.chunks[2].degrees_of_freedom,2.)
        default=chunk_kinetics(s,(1,1,7,7,0),ids=(0,1));self.assertEqual(tuple(c.label for c in default.chunks),(1,7));self.assertEqual(chunk_kinetics(s,(0,)*5).chunks,())

    def test_nonpositive_per_chunk_dof_keeps_energy(self):
        s=fixture();r=chunk_kinetics(s,(1,2,2,2,2),atom_dof=3.,chunk_dof=-4.);self.assertEqual(r.chunks[0].degrees_of_freedom,-1.);self.assertEqual(r.chunks[0].temperature,0.);self.assertEqual(r.chunks[0].energy,.5);self.assertEqual(r.degrees_of_freedom,7.)
        empty=chunk_kinetics(s,(1,1,2,2,0),ids=(),chunk_dof=-3.);self.assertEqual(empty.degrees_of_freedom,-6.);self.assertEqual(empty.temperature,0.)
        with self.assertRaises(ValueError):chunk_kinetics(s,(1,1,2,2,0),chunk_dof=-10.)

    def test_bias_axes_constraint_counts_and_intrinsic_spin(self):
        s=fixture();base=chunk_kinetics(s,(1,1,2,2,0),remove_com=True);boost=(10.,20.,30.);boosted=replace(s,velocities=tuple(tuple(a+b for a,b in zip(row,boost)) for row in s.velocities),removed_dof=2);self.assertAlmostEqual(chunk_kinetics(boosted,(1,1,2,2,0),remove_com=True).energy,base.energy,delta=2e-14);self.assertEqual(chunk_kinetics(boosted,(1,1,2,2,0),bias=(boost,)*5).energy,50.)
        partial=chunk_kinetics(s,(1,1,2,2,0),axes=(1,0,0));self.assertEqual(partial.energy,14.);self.assertEqual(partial.degrees_of_freedom,12.);self.assertEqual(chunk_kinetics(s,(1,1,2,2,0),axes=(1,0,0),atom_dof=1.).degrees_of_freedom,4.)
        self.assertEqual(chunk_kinetics(replace(s,radii=(1.,)*5,angular_velocities=((100.,)*3,)*5),(1,1,2,2,0)).energy,50.)

    def test_extreme_factored_moments_and_wide_labels(self):
        s=State((0,1),(1e-200,)*2,((0.,)*3,)*2,((1e100,0.,0.),(-1e100,0.,0.)));r=chunk_kinetics(s,(2**100,)*2,remove_com=True);self.assertEqual(r.chunks[0].label,2**100);self.assertAlmostEqual(r.energy,1.,delta=3e-16);self.assertEqual(r.chunks[0].com_energy,0.)
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((2**40+.125,0.,0.),(2**40-.125,0.,0.)));self.assertEqual(chunk_kinetics(s,(1,1),remove_com=True).energy,.015625)

    def test_invalid_labels_fields_and_resource_limits(self):
        s=fixture()
        for labels,options in (((),{}),((-1,)*5,{}),((True,)*5,{}),((1,1,2,2,0),dict(chunks=(1,))),((1,1,2,2,0),dict(chunks=(1,1,2))),((1,1,2,2,0),dict(max_chunks=1)),((1,)*5,dict(max_atoms=1)),((1,)*5,dict(dimension=True)),((1,)*5,dict(axes=(1,2,0))),((1,)*5,dict(bias=())),((1,)*5,dict(boltzmann=0)),((1,)*5,dict(chunks=repeat(1),max_chunks=2))):
            with self.assertRaises(ValueError):chunk_kinetics(s,labels,**options)

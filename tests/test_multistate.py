"""Analytic multistate partitions, two-state reduction and immutable observations."""

from dataclasses import replace
from math import log
from unittest import TestCase

from matterweave import SoftCoreLennardJones,SoftCoreCoulomb,SoftCoreMorse,multistate_energies,multistate_free_energy,bennett_free_energy,energy_perturbation
from tests.test_berendsen_pressure import system


def finite_partition(counts):
    samples=tuple(x for row in counts for x,count in enumerate(row) for _ in range(count));matrix=tuple(tuple(-log(row[x]) for x in samples) for row in counts);return matrix,tuple(sum(row) for row in counts)


class MultistateLaw(TestCase):
    def test_exact_finite_partition_functions(self):
        for counts in (((1,1),(1,3)),((1,2,1),(2,1,3),(3,3,1)),((1,1,1),(2,3,1),(1,4,2),(2,2,3))):
            matrix,samples=finite_partition(counts);result=multistate_free_energy(matrix,samples,temperature=.7)
            for actual,count in zip(result.reduced_free_energies,samples):self.assertAlmostEqual(actual,-log(count/samples[0]),delta=3e-10)
            self.assertEqual(result.reduced_free_energies[0],0.);self.assertLessEqual(result.residual,1e-10)

    def test_two_state_bennett_reduction_and_reference_changes(self):
        matrix,samples=finite_partition(((1,2,1),(2,1,3)));first=tuple(matrix[1][j]-matrix[0][j] for j in range(samples[0]));second=tuple(matrix[0][j]-matrix[1][j] for j in range(samples[0],sum(samples)));bar=bennett_free_energy(first,second,1.);a=multistate_free_energy(matrix,samples);b=multistate_free_energy(matrix,samples,reference=1);self.assertAlmostEqual(a.reduced_free_energies[1],bar,delta=3e-10);self.assertAlmostEqual(b.reduced_free_energies[0],-bar,delta=3e-10)

    def test_common_column_offsets_unsampled_targets_and_extreme_constants(self):
        matrix,samples=finite_partition(((1,2,1),(2,1,3)));shifted=tuple(tuple(value+1000*(j+1) for j,value in enumerate(row)) for row in matrix);a=multistate_free_energy(matrix,samples);b=multistate_free_energy(shifted,samples)
        for x,y in zip(a.reduced_free_energies,b.reduced_free_energies):self.assertAlmostEqual(x,y,delta=3e-10)
        a=multistate_free_energy(((0.,0.),(1000.,1000.),(-1000.,-1000.)),(2,0,0));self.assertEqual(a.reduced_free_energies,(0.,1000.,-1000.))
        a=multistate_free_energy(((0.,),(1e300,)),(1,0),temperature=1e-300);self.assertAlmostEqual(a.free_energies[1],1.,delta=2e-16)

    def test_fixed_models_charges_and_centered_large_backgrounds(self):
        s=replace(system(),charges=(.3,-.2,.1,-.4));p=SoftCoreCoulomb(activation=.3);models=((p,),(replace(p,activation=.7),));before=repr(s);charges=(s.charges,(.6,-.2,.1,-.4));a=multistate_energies(s,models,.7,charges_by_state=charges);b=multistate_energies(s,models,.7,charges_by_state=charges,reference=0);self.assertEqual(repr(s),before)
        for x,y in zip(a.energies,a.reduced_potentials):self.assertAlmostEqual(x/.7,y,delta=1e-16)
        delta=energy_perturbation(s,models[0],models[1],.7,perturbed_charges=charges[1]);self.assertEqual(b.reduced_potentials[1],-delta.log_factor)
        mixed=multistate_energies(s,models,.7,charges_by_state=(charges[1],None),reference=0);expected=energy_perturbation(replace(s,charges=charges[1]),models[0],models[1],.7,perturbed_charges=s.charges);self.assertEqual(mixed.reduced_potentials[1],-expected.log_factor)
        p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5);constant=SoftCoreMorse(1e300,0.);models=((constant,p),(constant,replace(p,activation=.7)));a=multistate_energies(s,models,1.,reference=0);self.assertNotEqual(a.reduced_potentials[1],0.);self.assertEqual(a.energies[0],a.energies[1])

    def test_invalid_inputs_and_limits(self):
        s=system();p=SoftCoreLennardJones()
        for models,options in ((([p],),{}),(([p],[p]),dict(reference=2)),(([p],[p]),dict(charges_by_state=(s.charges,))),(([p],[p]),dict(max_states=1))):
            with self.assertRaises(ValueError):multistate_energies(s,models,1.,**options)
        for rows,counts,options in ((((0.,),),(1,),{}),(((0.,),(1.,)),(0,0),{}),(((0.,),(1.,)),(1.,0),{}),(((0.,),(1.,)),(1,0),dict(reference=2)),(((0.,),(1.,)),(1,0),dict(max_values=1)),(((0.,),(float('nan'),)),(1,0),{})):
            with self.assertRaises(ValueError):multistate_free_energy(rows,counts,**options)
        matrix,samples=finite_partition(((1,2,1),(2,1,3)))
        with self.assertRaisesRegex(ValueError,'converge'):multistate_free_energy(matrix,samples,max_iterations=1)

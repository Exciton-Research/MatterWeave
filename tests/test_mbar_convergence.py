"""Independent weak-overlap roots and resolved multistate convergence."""

from math import log
from unittest import TestCase

from matterweave import multistate_free_energy,bennett_free_energy


class MBARConvergence(TestCase):
    def test_two_state_logarithmic_balance_and_column_order(self):
        for a,b in ((1000.,-800.),(50.,-10.),(40.,-20.),(10.,-2.)):
            for row in ((a,b),(b,a)):
                result=multistate_free_energy(((0.,0.),row),(1,1));expected=(a+b)/2
                self.assertAlmostEqual(result.reduced_free_energies[1],expected,delta=1e-10);self.assertLessEqual(result.residual,1e-10)
                self.assertAlmostEqual(result.reduced_free_energies[1],bennett_free_energy((a,),(-b,),1.),delta=1e-10)
        result=multistate_free_energy(((0.,0.),(1000.,-800.),(0.,0.)),(1,1,0),reference=2);self.assertEqual(result.reduced_free_energies,(0.,100.,0.))

    def test_weakly_connected_three_state_block_and_constant_offsets(self):
        result=multistate_free_energy(((0.,0.,0.),(0.,0.,0.),(1000.,1000.,-800.)),(1,1,1));self.assertAlmostEqual(result.reduced_free_energies[1],0.,delta=1e-10);self.assertAlmostEqual(result.reduced_free_energies[2],100.+log(2.)/2,delta=1e-10);self.assertLessEqual(result.residual,1e-10)
        result=multistate_free_energy(((0.,0.,0.),(1000.,1000.,1000.),(-800.,-800.,-800.)),(1,1,1));self.assertEqual(result.reduced_free_energies,(0.,1000.,-800.))
        with self.assertRaisesRegex(ValueError,'overlap'):
            multistate_free_energy(((0.,0.,0.),(0.,0.,0.),(1e5,1e5,-8e4)),(1,1,1))

    def test_unequal_counts_and_iteration_budget(self):
        # The two-state MBAR equation is one monotone logistic count root.
        # At this symmetric occupancy, all energy offsets equal c exactly.
        result=multistate_free_energy(((0.,)*4,(7.,)*4),(1,3));self.assertEqual(result.reduced_free_energies,(0.,7.))
        with self.assertRaisesRegex(ValueError,'converge'):
            multistate_free_energy(((0.,0.,0.),(2.,4.,-1.)),(1,2),max_iterations=1)

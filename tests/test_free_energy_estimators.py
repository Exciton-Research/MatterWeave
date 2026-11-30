"""Analytic partition functions, Bennett counts and trapezoidal integration."""

from fractions import Fraction
from math import exp,log
from unittest import TestCase

from matterweave import bennett_free_energy,thermodynamic_integration,finite_difference_integration,free_energy_path


class FreeEnergyEstimators(TestCase):
    def test_bennett_exact_partition_and_unequal_ensemble_counts(self):
        for temperature in (.1,1.,3.):
            for boltzmann in (.7,1.,2.):
                for forward_count,reverse_count in ((1,1),(2,5),(5,2)):
                    kt=temperature*boltzmann;x=kt*log(3.);forward=(0.,-x)*forward_count;reverse=(0.,x,x,x)*reverse_count;actual=bennett_free_energy(forward,reverse,temperature,boltzmann=boltzmann);self.assertAlmostEqual(actual,-kt*log(2.),delta=3e-12*kt);self.assertAlmostEqual(bennett_free_energy(reverse,forward,temperature,boltzmann=boltzmann),-actual,delta=3e-12*kt)

    def test_bennett_count_corrected_residual(self):
        first=(.1,.3,1.2);second=(-.2,.7);value=bennett_free_energy(first,second,.7);ratio=len(first)/len(second);left=sum(1/(1+ratio*exp((work-value)/.7)) for work in first);right=sum(1/(1+exp((work+value)/.7)/ratio) for work in second);self.assertAlmostEqual(left,right,delta=2e-12)

    def test_bennett_constant_and_extreme_limits(self):
        for shift in (-1e300,-1000.,0.,1000.,1e300):self.assertEqual(bennett_free_energy((shift,)*2,(-shift,)*3,1e-300),shift)
        self.assertEqual(bennett_free_energy((1e300,),(1e300,),1e-300),0.)

    def test_irregular_grid_and_exact_dimensional_contractions(self):
        grid=(0.,.1,.4,1.);derivatives=tuple(4*x+3 for x in grid);self.assertEqual(thermodynamic_integration(grid,derivatives),5.)
        expected=float(Fraction(1e-308)*Fraction(1e308));self.assertEqual(thermodynamic_integration((0.,1e-308),(1e308,1e308)),expected)
        self.assertEqual(thermodynamic_integration((0.,.5,1.),(1e300,0.,-1e300)),0.)

    def test_finite_difference_integration_both_directions_and_volume_weights(self):
        grid=(0.,.1,.4,1.)
        for h in (.001,-.001):
            work=tuple((2*(x+h)**2+3*(x+h))-(2*x*x+3*x) for x in grid);samples=tuple((value,)*3 for value in work);weights=((.1,10.,1000.),)*len(grid);expected=5.+2*h;self.assertAlmostEqual(finite_difference_integration(grid,samples,.7,h,weights=weights),expected,delta=2e-12)
        self.assertEqual(finite_difference_integration((0.,1e-300),((1e300,),(1e300,)),1.,1e-300),1e300)

    def test_path_averages_and_preserves_small_residuals(self):
        self.assertEqual(free_energy_path(((1.,1.),(2.,),(3.,3.,3.)),.7),6.)
        self.assertEqual(free_energy_path(((1e300,),(1.,),(-1e300,)),1.),1.)
        self.assertEqual(free_energy_path(((1.,1.),(2.,)),.7,weights=((1.,2.),(3.,))),3.)

    def test_invalid_inputs_and_convergence_budget(self):
        for first,second,temp,options in (((),(1.,),1.,{}),((1.,),(),1.,{}),((1.,),(1.,),0.,{}),((float('inf'),),(1.,),1.,{}),((1.,),(1.,),1.,dict(tolerance=0.)),((1.,),(1.,),1.,dict(max_iterations=0))):
            with self.assertRaises(ValueError):bennett_free_energy(first,second,temp,**options)
        with self.assertRaisesRegex(ValueError,'converge'):bennett_free_energy((.1,.3,1.2),(-.2,.7),.7,max_iterations=1)
        for grid,values in (((0.,),(1.,)),((0.,1.),(1.,)),((1.,0.),(1.,2.)),((0.,0.),(1.,2.)),((0.,1.),(1.,float('nan')))):
            with self.assertRaises(ValueError):thermodynamic_integration(grid,values)
        with self.assertRaises(ValueError):free_energy_path((),1.)
        with self.assertRaises(ValueError):free_energy_path(((1.,),),1.,weights=())
        with self.assertRaises(ValueError):finite_difference_integration((0.,1.),((1.,),(1.,)),1.,0.)
        with self.assertRaises(ValueError):finite_difference_integration((0.,1.),((1.,),(1.,)),1.,.1,weights=())

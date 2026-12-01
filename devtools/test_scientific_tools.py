#!/usr/bin/env python3
"""Analytic controls for correlation and MBAR overlap diagnostics."""

import unittest

try:import numpy as np
except ImportError:np=None

from benchmarks.fluid_free_energy import analyze_windows,inefficiency,initial,overlap


@unittest.skipUnless(np is not None,'NumPy is optional')
class ScientificDiagnostics(unittest.TestCase):
    def test_nonzero_free_energy_uses_declared_particle_count(self):
        windows=[dict(energy=[[0.,54.,108.] for _ in range(20)],kinetic=list(range(20)),structure=[1.]*20) for _ in range(3)]
        result=analyze_windows(windows,dict(temperature=1.5,particles=108),fixed_strides=[2,3,4])
        self.assertAlmostEqual(result['bar_per_particle'],1.,places=12)
        self.assertAlmostEqual(result['mbar_per_particle'],1.,places=12)

    def test_fcc_size_and_unchanged_original_initial_conditions(self):
        rng=np.random.default_rng(9);box=(32/.2)**(1/3)
        basis=np.asarray(((0.,0.,0.),(0.,.5,.5),(.5,0.,.5),(.5,.5,0.)))
        old=np.concatenate([(basis+cell)*box/2 for cell in np.ndindex((2,)*3)])
        old+=rng.uniform(-.02,.02,old.shape);velocity=rng.normal(0,np.sqrt(1.5),old.shape)
        positions,velocities,_=initial(9,1.5,.2)
        self.assertEqual(positions.tobytes(),old.tobytes());self.assertEqual(velocities.tobytes(),velocity.tobytes())
        for n in (32,108,256):
            positions,velocities,box=initial(9,1.5,.2,n)
            self.assertEqual(positions.shape,(n,3));self.assertEqual(velocities.shape,(n,3))
            self.assertAlmostEqual(n/np.prod(box),.2,places=12);self.assertGreater(min(box),5.)
        with self.assertRaises(ValueError):initial(9,1.5,.2,33)

    def test_confirmation_seed_streams_are_disjoint_from_pilot(self):
        from benchmarks.fluid_confirmation import settings_for
        old={310001+10000*t+100*r+w+offset for t in range(2) for r in range(8) for w in range(8) for offset in (0,1000000)}
        new=[]
        for n in (32,108,256):
            settings=settings_for(n)
            new.extend(settings['seed_base']+100*r+w+offset for r in range(8) for w in settings['window_seed_offsets'] for offset in (0,settings['thermostat_seed_offset']))
        self.assertEqual(len(new),len(set(new)));self.assertFalse(old.intersection(new))

    def test_identical_state_free_energy_and_fixed_common_sample_selection(self):
        windows=[dict(energy=[[0.,0.,0.] for _ in range(20)],kinetic=list(range(20)),structure=[1.]*20) for _ in range(3)]
        result=analyze_windows(windows,dict(temperature=1.),fixed_strides=[2,3,4])
        self.assertEqual(result['selected_counts'],[10,7,5])
        self.assertEqual(result['selected_strides'],[2,3,4])
        self.assertEqual(result['bar_per_particle'],0.)
        self.assertEqual(result['mbar_per_particle'],0.)

    def test_identical_ensembles_have_maximal_overlap(self):
        result=overlap(np.zeros((2,20)),(10,10),(0.,0.))
        np.testing.assert_allclose(result['matrix'],.5,atol=1e-14)
        self.assertAlmostEqual(result['spectral_gap'],1.,places=14)

    def test_disjoint_ensembles_have_zero_overlap(self):
        reduced=np.asarray([[0.]*10+[10000.]*10,[10000.]*10+[0.]*10])
        result=overlap(reduced,(10,10),(0.,0.))
        np.testing.assert_allclose(result['matrix'],np.eye(2),atol=1e-14)
        self.assertAlmostEqual(result['spectral_gap'],0.,places=14)

    def test_ar1_correlation_estimate_resolves_known_inefficiency(self):
        rng=np.random.default_rng(11);values=np.zeros(12000)
        for i in range(1,len(values)):values[i]=.8*values[i-1]+rng.normal()
        result=inefficiency(values[1000:]);expected=(1+.8)/(1-.8)
        self.assertLess(abs(result['g']/expected-1),.3)
        self.assertTrue(inefficiency([2.]*20)['constant'])
        self.assertEqual(inefficiency([1.,-1.]*20)['g'],1.)


if __name__=='__main__':unittest.main()

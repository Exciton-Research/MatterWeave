#!/usr/bin/env python3
"""Analytic controls for correlation and MBAR overlap diagnostics."""

import unittest
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

try:import numpy as np
except ImportError:np=None

from benchmarks.fluid_free_energy import analyze_windows,inefficiency,initial,overlap


@unittest.skipUnless(np is not None,'NumPy is optional')
class ScientificDiagnostics(unittest.TestCase):
    def test_cost_ratio_has_known_variance_scaling_and_requires_every_replica(self):
        from benchmarks.fluid_sensitivity import paired_cost
        settings=dict(replicas=8,activations=list(range(8)),burn_time=8.,production_time=32.,timesteps=[.002],sample_interval=.1)
        old=list(range(8));new=[2*value+1 for value in old];result=paired_cost(old,new,settings)
        expected=4*result['refined_evaluator_calls']/result['coarse_evaluator_calls']
        self.assertAlmostEqual(result['ratio'],expected,places=12)
        np.testing.assert_allclose(result['paired_bootstrap_interval'],expected,atol=1e-12)
        self.assertEqual(paired_cost(old[:-1],new,settings)['status'],'incomplete')
        self.assertEqual(paired_cost([1.]*8,new,settings)['status'],'undefined')

    @unittest.skipUnless(importlib.util.find_spec('pymbar') is not None,'independent analysis requires PyMBAR')
    def test_independent_analysis_matches_exact_constant_ensembles(self):
        from benchmarks.fluid_independent import compare
        windows=[dict(energy=[[0.,1.5,3.] for _ in range(20)]) for _ in range(3)]
        counts=[10,7,5]
        reference=dict(selected_strides=[2,3,4],selected_counts=counts,
                       mbar_profile_per_particle=[0.,1.5/108,3/108],bar_per_particle=3/108,
                       overlap=dict(matrix=np.tile(np.asarray(counts)/sum(counts),(3,1)).tolist()))
        result=compare(windows,reference,dict(temperature=1.5,particles=108))
        self.assertLess(result['maximum_profile_error'],1e-12)
        self.assertLess(result['maximum_overlap_error'],1e-12)
        self.assertLess(result['bar_endpoint_error'],1e-12)

    def test_replica_recovery_rejects_data_or_physical_input_changes(self):
        from benchmarks.fluid_confirmation import collection_identity,verify_replica
        environment=dict(protocol_sha256='plan',program_sha256='driver',collector_sha256='collector',replica=0,
                         settings=dict(particles=108,temperature=1.5),environment=dict(module_sha256={'model.py':'digest'},python='3.14',numpy='2',threads={'OMP_NUM_THREADS':'1'},cpu_model='cpu',platform='linux',affinity=[0]))
        identity=collection_identity(environment)
        environment['environment']['affinity']=[2];self.assertEqual(collection_identity(environment),identity)
        environment['settings']['particles']=256;self.assertNotEqual(collection_identity(environment),identity)
        environment['settings']['particles']=108
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);(folder/'environment.json').write_text(json.dumps(environment))
            for name in ('samples.csv','structure.csv'):(folder/name).write_text('record\n')
            receipt=dict(collection_identity=identity,**{name+'_sha256':hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in ('samples.csv','structure.csv')})
            (folder/'complete.json').write_text(json.dumps(receipt));verify_replica(folder,identity)
            (folder/'samples.csv').write_text('changed\n')
            with self.assertRaisesRegex(ValueError,'digest'):verify_replica(folder,identity)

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

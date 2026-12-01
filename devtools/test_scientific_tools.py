#!/usr/bin/env python3
"""Analytic controls for correlation and MBAR overlap diagnostics."""

import unittest
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

try:import numpy as np
except ImportError:np=None

from benchmarks.fluid_free_energy import analyze_windows,inefficiency,initial,overlap


@unittest.skipUnless(np is not None,'NumPy is optional')
class ScientificDiagnostics(unittest.TestCase):
    def test_published_csv_compression_preserves_bytes_and_uses_fixed_timestamp(self):
        import gzip
        from benchmarks.publish_research import compress
        with tempfile.TemporaryDirectory() as temporary:
            source=Path(temporary)/'samples.csv';target=Path(temporary)/'samples.csv.gz'
            payload=b'step,total,stage\n0,1,"heat, slowly"\n'
            source.write_bytes(payload);compress(source,target)
            self.assertEqual(gzip.decompress(target.read_bytes()),payload)
            self.assertEqual(target.read_bytes()[4:8],b'\0'*4)

    def test_published_bridge_reanalysis_rejects_changed_observations(self):
        from benchmarks.followup_analysis import bridge_analysis
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary)
            (folder/'environment.json').write_text(json.dumps(dict(settings=dict(activations=[0.,1.],replicas=2))))
            (folder/'collection.json').write_text(json.dumps(dict(failed=0)))
            (folder/'published.json').write_text(json.dumps(dict(samples_sha256='original',structure_sha256='original')))
            (folder/'samples.csv').write_text('changed observations\n')
            with self.assertRaisesRegex(ValueError,'digest'):
                bridge_analysis(folder)

    @unittest.skipUnless(importlib.util.find_spec('pymbar') is not None and importlib.util.find_spec('scipy') is not None,'published independent analysis needs research dependencies')
    def test_published_harmonic_archive_has_known_endpoint_free_energy(self):
        import csv
        from benchmarks.followup_analysis import bridge_analysis
        from benchmarks.research_followup import digest
        with tempfile.TemporaryDirectory() as temporary:
            folder=Path(temporary);grid=[0.,.5,1.]
            settings=dict(activations=grid,retained_eight=grid,retained_seven=grid,particles=108,
                          temperature=1.5,replicas=2,production_time=32.,sample_interval=.1)
            (folder/'environment.json').write_text(json.dumps(dict(settings=settings,protocol_sha256='analytic-toy')))
            (folder/'collection.json').write_text(json.dumps(dict(failed=0)))
            with (folder/'samples.csv').open('w',newline='') as stream:
                writer=csv.writer(stream);writer.writerow(['timestep_index','replica','window','step','kinetic','pressure','structure','coordination','energy_0','energy_1','energy_2'])
                rng=np.random.default_rng(9183)
                for r in range(2):
                    # Endpoints differ by exactly 3 energy units; the shifted
                    # middle well gives BAR nonconstant work observations.
                    for w,center in enumerate((0.,1.,0.)):
                        for i,x in enumerate(rng.normal(center,1.,320)):
                            energies=[.75*x*x,.75*(x-1.)**2+1.5,.75*x*x+3.]
                            writer.writerow([0,r,w,i,1.,.3,1.,.5,*energies])
            (folder/'structure.csv').write_text('analytic shifted-harmonic control\n')
            (folder/'published.json').write_text(json.dumps(dict(samples_sha256=digest(folder/'samples.csv'),structure_sha256=digest(folder/'structure.csv'))))
            result=bridge_analysis(folder)
            for label in ('eleven','eight','seven'):
                self.assertEqual(result['summary'][label]['independent_matches'],2)
                self.assertAlmostEqual(result['summary'][label]['endpoints']['mean'],3/108,places=12)

    def test_elastic_curvatures_and_engineering_shear_match_isotropic_hooke_solid(self):
        from benchmarks.copper_elasticity import elastic_constants,young_modulus,GPA
        lam,mu=100/GPA,60/GPA
        amplitude=.001;volume=7.
        values={'base':(-30.,np.zeros(6))}
        for name in ('isotropic','uniaxial_x','simple_xy_shear'):
            for sign in (-1,1):
                strain=np.zeros((3,3));e=sign*amplitude
                if name=='isotropic':strain=np.eye(3)*e
                elif name=='uniaxial_x':strain[0,0]=e
                else:strain[0,1]=strain[1,0]=e/2
                stress=lam*np.trace(strain)*np.eye(3)+2*mu*strain
                energy=-30+volume*(lam/2*np.trace(strain)**2+mu*np.sum(strain**2))
                pressure=-np.array([stress[0,0],stress[1,1],stress[2,2],stress[0,1],stress[0,2],stress[1,2]])
                values[name,sign]=(energy,pressure)
        result=elastic_constants(values,volume,amplitude)
        for kind in ('stress_GPa','energy_GPa'):
            for name,expected in dict(C11=220.,C12=100.,C44=60.,B=140.).items():
                self.assertAlmostEqual(result[kind][name],expected,places=6)
        for vector in ((1,0,0),(1,1,0),(1,1,1)):
            self.assertAlmostEqual(young_modulus(result['stress_GPa'],vector),9*140*60/(3*140+60),places=10)

    def test_replica_interval_uses_replica_count_and_preserves_known_center(self):
        from benchmarks.followup_analysis import replica_interval
        result=replica_interval([1.,2.,3.,4.,5.,6.])
        self.assertEqual(result['n'],6)
        self.assertEqual(result['mean'],3.5)
        self.assertAlmostEqual(result['upper']-3.5,2.570581836*np.std(np.arange(1,7),ddof=1)/np.sqrt(6),places=10)
        self.assertIsNone(replica_interval([3.])['lower'])

    def test_confirmation_replica_analysis_preserves_nonzero_finite_n_offsets(self):
        from benchmarks.fluid_confirmation_analysis import analyze_replica
        settings=dict(particles=108,temperature=1.5,activations=[0.,.2,.3,.4,.6,.8,.9,1.],sample_interval=.1)
        windows=[dict(energy=[[1.5*i for i in range(8)] for _ in range(20)],kinetic=[1.]*20,structure=[1.]*20,pressure=[.3]*20,coordination=[.5]*20) for _ in range(8)]
        with patch('os.sched_getaffinity',return_value={0},create=True):result=analyze_replica(0,windows,settings)
        self.assertEqual(result['status'],'complete')
        self.assertAlmostEqual(result['mbar_per_particle'],10.5/108,places=12)
        self.assertAlmostEqual(result['paired_coarse']['mbar_per_particle'],10.5/108,places=12)
        self.assertLess(result['unsampled_midpoint_endpoint_difference'],1e-12)

    @unittest.skipUnless(importlib.util.find_spec('scipy') is not None,'cut-flow diagnostics require SciPy')
    def test_log_cut_flow_resolves_wrong_offset_in_nearly_disjoint_states(self):
        from benchmarks.fluid_independent import cut_flow_certificate
        reduced=np.asarray([[0.]*10+[100.]*10,[100.]*10+[0.]*10])
        good=cut_flow_certificate(reduced,[10,10],[0.,0.])
        bad=cut_flow_certificate(reduced,[10,10],[0.,20.])
        self.assertLess(good['maximum_absolute_log_flow_imbalance'],1e-12)
        self.assertAlmostEqual(bad['cuts'][0]['log_flow_imbalance'],-40.,places=10)

    def test_conditioned_reference_restores_known_state_constants_and_unsampled_targets(self):
        from benchmarks.fluid_conditioning import conditioned_estimate
        values=np.asarray([[0.]*12,[30.]*12,[-20.]*12])
        result=conditioned_estimate(values,[5,0,7],temperature=1.5)
        np.testing.assert_allclose(result.reduced_free_energies,[0.,30.,-20.],atol=1e-10)
        np.testing.assert_allclose(result.free_energies,[0.,45.,-30.],atol=1e-10)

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
        wrong=dict(reference,mbar_profile_per_particle=[0.,1.,2.])
        mismatch=compare(windows,wrong,dict(temperature=1.5,particles=108))
        self.assertFalse(mismatch['passed']);self.assertGreater(mismatch['maximum_profile_error'],1.)
        json.dumps(mismatch)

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

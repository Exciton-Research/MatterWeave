#!/usr/bin/env python3
"""Prospective companion design and exact paired covariance controls."""

import json
import unittest

try:
    import numpy as np
except ImportError:
    np=None
if np is not None:
    from benchmarks import copper_native_precision as study
    from benchmarks.copper_native_precision_analysis import summarize


@unittest.skipUnless(np is not None,'requires arrays extra')
class NativePrecision(unittest.TestCase):
    def setUp(self): self.p=json.loads(study.PROTOCOL.read_text())

    def test_fixed_design_reuses_sixteen_parents_without_mutating_main(self):
        cases=study.cases(self.p); s=study.settings(self.p)
        self.assertEqual(len(cases),32); self.assertEqual(len({c['parent'] for c in cases}),16)
        self.assertEqual(self.p['counts']['new_independent_parents'],0)
        self.assertEqual(s['dt_ps'],.002); self.assertEqual(s['nvt']['duration_ps'],1600.)
        self.assertEqual(self.p['main_protocol_snapshot']['dt_ps'],.001)
        self.assertEqual(self.p['main_protocol_snapshot']['nvt']['duration_ps'],2400.)
        for r in range(16):
            pair=[c for c in cases if c['replica']==r]
            self.assertEqual({c['engine'] for c in pair},{'native','lammps'})
            states=[study.main.initial(c,s,3.65) for c in pair]
            np.testing.assert_array_equal(states[0].positions,states[1].positions)
            np.testing.assert_array_equal(states[0].velocities,states[1].velocities)
        for lo,hi in self.p['windows_ps'].values():
            self.assertEqual((hi-lo)/self.p['configuration_ps'],round((hi-lo)/self.p['configuration_ps']))
        self.assertEqual(round(1600/.05)+1,32001)

    def test_shared_parent_noise_cancels_in_engine_and_half_contrasts(self):
        records=[]
        for case in study.cases(self.p):
            value=49.+case['replica']*3.+(case['engine']=='native')*.04
            windows={}
            for name in ('primary','early','late'):
                total=value+(name=='late')*.01
                entry=dict(nonlinear_density_GPa=.3,remaining_regular_GPa=total+.2,
                    fluctuation_GPa=-.5,analytic=dict(boundary_GPa=0.),
                    energy=dict(total_GPa=total),virial=dict(total_GPa=total))
                windows[name]={str(c):entry for c in (.05,.2,1.,2.)}
            records.append(dict(case=case,windows=windows))
        report=summarize(records)
        for d in report['diagnostics']:
            expected=.04 if d['kind']=='native_minus_source' else .01 if d['kind']=='late_minus_early' else 0.
            self.assertAlmostEqual(d['result']['estimate']['mean'],expected)
            self.assertEqual(d['result']['comparison'],'within_margin')
        self.assertLess(np.asarray(report['paired_components']['covariance_of_component_changes']).sum(),1e-12)
        with self.assertRaises(ValueError): summarize(records[:-1])

    def test_population_variance_and_physical_half_window_counts(self):
        from benchmarks.copper_sampling_analysis import curvature_window
        s=study.settings(self.p); s['units']=dict(GPa_per_eV_per_A3=1.,kb_eV_per_K=1.)
        times=np.arange(32001)*.05
        rows=dict(elapsed_ps=times,volume=np.full(len(times),2.),wxy=np.cos(2*np.pi*times/4),pyy=np.zeros(len(times)))
        observations=[dict(elapsed_ps=float(t),energy_curvature_eV={'0.0001':2.},virial_curvature_eV={'0.0001':2.},
            regular_eV=2.,nonlinear_density=.2,remaining_regular=1.8,cutoff_shell_eV={'0.003':.1}) for t in np.arange(321)*5.]
        for lo,hi in self.p['windows_ps'].values():
            result=curvature_window(rows,observations,lo,hi,.05,s,600.)
            self.assertEqual(result['virial_samples'],round((hi-lo)/.05))
            self.assertEqual(result['configurations'],round((hi-lo)/5.))
            self.assertAlmostEqual(result['fluctuation_GPa'],-.5/(2*600))
            self.assertAlmostEqual(result['analytic']['total_GPa'],1.05-.5/(2*600))


if __name__=='__main__': unittest.main()

"""Sampling and paired-parent controls independent of the MD trajectories."""

import json
from unittest import TestCase, skipUnless

try:
    import numpy as np
except ImportError:
    np = None
if np is not None:
    from benchmarks import copper_sampling as study
    from benchmarks.copper_sampling_analysis import curvature_window, summarize, WINDOWS


@skipUnless(np is not None, 'requires arrays extra')
class CopperSamplingAnalysis(TestCase):
    def test_population_variance_endpoint_and_cadence_on_known_signal(self):
        p = dict(scalar_ps=.05, units=dict(GPa_per_eV_per_A3=10., kb_eV_per_K=1.))
        times = np.arange(21)*.05
        w = np.resize(np.array((0., 1., 0., -1.)), 21)
        rows = dict(elapsed_ps=times, volume=np.full(21, 10.), wxy=w, pyy=np.full(21, 3.))
        def observation(t, curvature):
            return dict(elapsed_ps=t, energy_curvature_eV={'0.0001': curvature},
                virial_curvature_eV={'0.0001': curvature}, regular_eV=curvature,
                nonlinear_density=.75*curvature, remaining_regular=.25*curvature,
                cutoff_shell_eV={'0.003': 0.})
        observations = [observation(0., 2.), observation(.5, 2.), observation(1., 1e6)]
        result = curvature_window(rows, observations, 0., 1., .05, p, 1.)
        self.assertEqual(result['configurations'], 2); self.assertEqual(result['virial_samples'], 20)
        self.assertEqual(result['energy']['total_GPa'], 1.5)
        self.assertEqual(result['energy']['green_GPa'], 4.5)
        rows['wxy'] = w+5.
        self.assertEqual(curvature_window(rows, observations, 0., 1., .05, p, 1.)['energy'], result['energy'])
        coarse = curvature_window(rows, observations, 0., 1., .1, p, 1.)
        self.assertEqual(coarse['energy']['total_GPa'], 2.)
        with self.assertRaises(ValueError):
            curvature_window(rows, observations, 0., 1., .075, p, 1.)

    def test_factorial_pairing_cancels_shared_parent_noise(self):
        p = json.loads(study.PROTOCOL.read_text()); records = []
        for case in study.cases(p):
            value = 70.-7.*(case['state'] == 'C')+.1*case['replica']
            scalar = {window: dict(means=dict(pxy=-case['gamma']*(value-.05), pyy=3.,
                temperature=p['states'][case['state']]['temperature_K'], kinetic=1.), kinetic_variance_ratio=1.) for window in WINDOWS}
            windows = {window: {str(c): {route: dict(total_GPa=value)
                for route in ('energy', 'virial', 'analytic')} for c in (.05, .2, 1., 2.)} for window in WINDOWS}
            records.append(dict(case=case, scalar=scalar, windows=windows))
        report = summarize(records)
        self.assertEqual(len(report['conditions']), 9); self.assertEqual(len(report['strain_conditions']), 5)
        residuals = [r for r in report['diagnostics'] if r['name'] == 'source energy curvature minus source strain']
        self.assertEqual(len(residuals), 5)
        for row in residuals:
            self.assertAlmostEqual(row['estimate']['mean'], .05, places=12)
            self.assertLess(row['estimate']['standard_error'], 1e-12)
        self.assertEqual(len(report['thermal_changes']), 3)
        for row in report['thermal_changes']:
            estimate = row['estimates']['energy']
            self.assertAlmostEqual(estimate['mean'], -7., places=12)
            self.assertGreater(estimate['standard_error'], .1)

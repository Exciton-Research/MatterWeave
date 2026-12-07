#!/usr/bin/env python3
"""Analytic mixed derivative and FCC local-symmetry controls."""

import json
import math
import unittest

try:
    import numpy as np
except ImportError:
    np=None
if np is not None:
    from benchmarks import copper_precision as cohort
    from benchmarks.reference_paths import lammps_potentials
    from benchmarks.copper_density_symmetry import DensityQuadratic, density_shear_gradient
    from benchmarks.copper_ensemble_curvature import FrozenShear
    from benchmarks.copper_mechanism import split_regular
    from benchmarks.copper_density_response import guarded_ratio, summarize


@unittest.skipUnless(np is not None,'requires arrays extra')
class DensitySymmetry(unittest.TestCase):
    def test_thermal_summary_retains_reference_blocks_and_ratio_covariance(self):
        p=json.loads(cohort.PROTOCOL.read_text()); records=[]
        for case in cohort.branches(p):
            if case['gamma'] or case['sampler']!='langevin': continue
            scale=1+.05*case['replica']; coefficient=.0001*(1.2 if case['state'] in 'CD' else 1.)
            exact=coefficient*case['target']*scale
            records.append(dict(case=case,primary_means=dict(exact_density_GPa=exact,quadratic_density_GPa=.9*exact,
                mean_square_displacement_A2=case['target']*.0001*scale),maximum_primary_site_displacement_A=.3))
        report=summarize(records)
        for row in report:
            expected=.006*np.mean(1+.05*np.arange(16))
            self.assertAlmostEqual(row['interactions']['exact_density_GPa']['mean'],expected)
            variance=(.03**2+.036**2)*np.var(1+.05*np.arange(16),ddof=1)/16
            self.assertAlmostEqual(row['interactions']['exact_density_GPa']['standard_error']**2,variance)
            for state in 'ABCD':
                self.assertAlmostEqual(row['states'][state]['quadratic_over_exact']['mean'],.9)
                self.assertLess(row['states'][state]['quadratic_over_exact']['standard_error'],1e-7)
            for metric,residual in row['temperature_doubling_residuals'].items():
                self.assertAlmostEqual(residual['cold_reference']['mean'],0.)
                self.assertAlmostEqual(residual['warm_reference']['mean'],0.)
        self.assertIsNone(guarded_ratio(np.ones(16),np.linspace(-1.,1.,16)))
        with self.assertRaises(ValueError): summarize(records[:-1])

    def test_mixed_gradient_matches_analytic_radial_density(self):
        d=np.asarray([[1.2,.7,-.1],[.2,-1.1,.8]]); r=np.linalg.norm(d,axis=1)
        direction=np.asarray([[.3,-.2,.1],[-.4,.1,.6]])
        q=density_shear_gradient(d,-np.exp(-r),np.exp(-r))
        def derivative(x):
            radius=np.linalg.norm(x,axis=1)
            return -np.exp(-radius)*x[:,0]*x[:,1]/radius
        h=1e-5; actual=(derivative(d+h*direction)-derivative(d-h*direction))/(2*h)
        np.testing.assert_allclose(np.sum(q*direction,axis=1),actual,atol=1e-10,rtol=1e-8)

    def test_cubic_zero_quadratic_limit_translation_and_density_gauge(self):
        p=json.loads(cohort.PROTOCOL.read_text())
        if not all((lammps_potentials()/spec['file']).is_file() for spec in p['models'].values()):
            self.skipTest('set LAMMPS_SOURCE to run this control with the registered copper potentials')
        for name in p['models']:
            model=cohort.potential(next(c for c in cohort.parents(p) if c['model']==name),p)
            approximation=DensityQuadratic(model,4,3.615)
            self.assertLess(abs(approximation.ideal_density_curvature_eV),1e-20)
            rng=np.random.default_rng(92311); u=rng.normal(size=approximation.positions.shape)
            u-=u.mean(axis=0); u/=np.sqrt(np.mean(np.sum(u*u,axis=1)))
            h=1e-5; exact=np.mean([split_regular(FrozenShear(model,approximation.positions+sign*h*u,
                approximation.cell))['nonlinear_density'] for sign in (-1,1)])
            predicted=approximation.quadratic(h*u)
            self.assertLess(abs(exact-predicted)/abs(predicted),.01)
            self.assertAlmostEqual(approximation.quadratic(2*h*u)/predicted,4.,places=12)
            for scale in (.25,1.,4.): self.assertAlmostEqual(approximation.quadratic(h*u,scale),predicted,places=18)
            self.assertLess(abs(approximation.observables(approximation.positions+[.3,.2,-.1])['quadratic_density_eV']),1e-20)


if __name__=='__main__': unittest.main()

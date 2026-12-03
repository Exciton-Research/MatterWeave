#!/usr/bin/env python3
"""Design, preparation symmetry and covariance checks for fresh confirmation."""

import json
import unittest

try:
    import numpy as np
except ImportError:
    np=None
if np is not None:
    from benchmarks import copper_precision as study
    from benchmarks.copper_precision_statistics import decision, interval, paths


@unittest.skipUnless(np is not None,'requires arrays extra')
class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.p=json.loads(study.PROTOCOL.read_text())

    def test_complete_balanced_design(self):
        parents=study.parents(self.p); branches=study.branches(self.p)
        self.assertEqual(len(parents),64); self.assertEqual(len(branches),576)
        self.assertEqual(sum(c['gamma']==0 for c in branches),320)
        self.assertEqual(len({c['name'] for c in parents+branches}),640)
        for model in self.p['models']:
            for state in 'ABCD':
                for side in (6,8):
                    group=[c for c in branches if c['model']==model and c['state']==state and
                        c['side']==side and c['sampler']=='langevin' and c['gamma']==0]
                    self.assertEqual([c['replica'] for c in group],list(range(16)))
        self.assertEqual(len({c['seed'] for c in parents}),64)
        self.assertTrue({c['seed'] for c in parents}.isdisjoint(c['seed'] for c in branches))

    def test_fresh_initialization_and_common_signs(self):
        group=[c for c in study.branches(self.p) if c['model']=='mishin' and c['state']=='C'
            and c['side']==6 and c['replica']==3 and c['sampler']=='langevin']
        states={c['gamma']:study.initial(c,self.p,3.65) for c in group}
        base=states[0.]; mass=np.asarray(base.masses)
        np.testing.assert_allclose(np.sum(mass[:,None]*base.velocities,axis=0),0.,atol=1e-12)
        for gamma,state in states.items():
            expected=np.asarray(base.positions).copy(); expected[:,0]+=gamma*expected[:,1]
            np.testing.assert_array_equal(state.positions,expected)
            np.testing.assert_array_equal(state.velocities,base.velocities)
            self.assertAlmostEqual(state.cell.volume,base.cell.volume)

    def test_independent_blocks_and_component_covariance(self):
        rng=np.random.default_rng(1987); a=rng.normal(size=(4,3,16))
        # Strong cancellation must survive within-parent component covariance.
        a[:,1]=-a[:,0]+rng.normal(scale=.01,size=(4,16))
        result=paths(a,['D','R','fluctuation'])
        cov=np.asarray(result['covariance_of_state_component_means'])
        np.testing.assert_array_equal(cov[:6,6:],0.)
        for name,g in (('interaction',(1,-1,1,-1)),('total',(-1,0,1,0))):
            cold=sum(g[k]*a[k].sum(axis=0) for k in (0,1))
            warm=sum(g[k]*a[k].sum(axis=0) for k in (2,3))
            expected=(cold.var(ddof=1)+warm.var(ddof=1))/16
            got=result['contrasts'][name]['total']['estimate']
            self.assertAlmostEqual(got['standard_error']**2,expected)

    def test_equivalence_is_distinct_from_zero_and_precision(self):
        small=decision(interval(np.linspace(-.03,.03,16)))
        self.assertEqual(small['comparison'],'within_margin')
        self.assertEqual(small['interaction'],'practically_small')
        difference=decision(interval(np.linspace(.4,.5,16)))
        self.assertEqual(difference['comparison'],'resolved_difference')
        self.assertEqual(difference['interaction'],'resolved_nonzero')
        wide=decision(interval(np.linspace(-3.,3.,16)))
        self.assertEqual(wide['comparison'],'inconclusive')
        self.assertFalse(wide['meets_precision_goal'])
        with self.assertRaises(ValueError): interval(np.zeros(8))

    def test_full_cohort_known_interaction_size_sampler_and_strain(self):
        from benchmarks.copper_precision_analysis import summarize
        records=[]; truth=dict(zip('ABCD',(50.,46.,42.,46.5)))
        for c in study.branches(self.p):
            # Common parent noise cancels from paired AB/CD interaction blocks.
            response=truth[c['state']]+c['replica']*.3+(c['side']==8)*.05+(c['sampler']=='nose_hoover')*.04
            windows={}; scalar={}
            for name in ('primary','early','late'):
                value=dict(nonlinear_density_GPa=.3,remaining_regular_GPa=response+.2,
                    fluctuation_GPa=-.5,analytic=dict(boundary_GPa=0.),
                    energy=dict(total_GPa=response),virial=dict(total_GPa=response))
                windows[name]={str(cadence):value for cadence in (.05,.2,1.,2.)}
                scalar[name]=dict(means=dict(pxy=-c['gamma']*response,pyy=.1))
            records.append(dict(case=c,windows=windows,scalar=scalar))
        result=summarize(records,self.p)
        for path in result['paths']:
            interaction=path['microscopic']['contrasts']['interaction']['total']
            self.assertAlmostEqual(interaction['estimate']['mean'],-.5)
            self.assertLess(interaction['estimate']['halfwidth'],1e-6)
            self.assertEqual(interaction['interaction'],'resolved_nonzero')
            if 'microscopic_minus_finite_strain' in path:
                residual=path['microscopic_minus_finite_strain']['contrasts']['interaction']['total']
                self.assertEqual(residual['comparison'],'within_margin')
        for item in result['diagnostics']:
            expected=.05 if item['kind'].startswith('size') else 0.
            self.assertAlmostEqual(item['result']['estimate']['mean'],expected)
            self.assertEqual(item['result']['comparison'],'within_margin')
        missing=records[:-1]
        with self.assertRaises(ValueError): summarize(missing,self.p)


if __name__=='__main__': unittest.main()

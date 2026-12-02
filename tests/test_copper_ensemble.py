"""Design and recording controls for the independent copper cohort."""

from dataclasses import replace
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

try:
    import numpy as np
except ImportError:
    np=None

if np is not None:
    from benchmarks import copper_ensemble as cohort
    from benchmarks.copper_confirmation import initial
    from benchmarks.copper_response import cases as old_cases,PROTOCOL as OLD_PROTOCOL


@skipUnless(np is not None,'requires arrays extra')
class CopperEnsemble(TestCase):
    def test_new_parent_and_stream_ids_are_independent_of_old_cohort(self):
        p=json.loads(cohort.PROTOCOL.read_text());parents=cohort.parents(p);plan=cohort.cases(p)
        self.assertEqual(len(parents),32);self.assertEqual(len(plan),224)
        self.assertEqual(len({c['name'] for c in plan}),224)
        self.assertEqual(len({c['seed'] for c in parents}),32)
        previous=old_cases(json.loads(OLD_PROTOCOL.read_text()))
        prior=cohort.prior.cases(json.loads(cohort.prior.PROTOCOL.read_text()))
        historical_seeds={r['seed'] for r in (*previous,*prior)}
        self.assertFalse(historical_seeds & {c['seed'] for c in parents})
        old_streams={c['bath_seed'] for c in (*previous,*prior) if 'bath_seed' in c}
        self.assertFalse(old_streams & {c['bath_seed'] for c in plan if 'bath_seed' in c})

    def test_complete_four_corners_and_parent_pairing(self):
        p=json.loads(cohort.PROTOCOL.read_text());plan=cohort.cases(p)
        self.assertEqual(sum(c['ensemble']=='NPT' for c in plan),32)
        self.assertEqual(sum(c.get('response')=='fluctuation' for c in plan),64)
        for model in p['models']:
            for t in p['temperatures_K']:
                for v in p['temperatures_K']:
                    for amount in (-p['strain'],0.,p['strain']):
                        rows=[c for c in plan if c['model']==model and c['ensemble']=='NVT' and c['target']==t and c['reference_temperature']==v and c['amount']==amount]
                        self.assertEqual(sorted(c['replica'] for c in rows),list(range(8)))
        for parent in cohort.parents(p):
            rows=cohort.children(parent,p)
            self.assertEqual({c['root_name'] for c in rows},{parent['name']})
            for target in p['temperatures_K']:
                self.assertEqual(len({c['bath_seed'] for c in rows if c['target']==target}),1)

    def test_time_grid_retains_exact_primary_and_half_windows(self):
        p=json.loads(cohort.PROTOCOL.read_text());dt=p['settings']['dt_ps']
        for ensemble in ('npt','nvt'):
            self.assertEqual(p['settings'][ensemble]['duration_ps'],160.)
            self.assertEqual(p['settings'][ensemble]['discard_ps'],64.)
        time=np.arange(0,160.001,p['configuration_ps'])
        self.assertEqual(np.count_nonzero((time>=64)&(time<160)),48)
        self.assertEqual(np.count_nonzero((time>=64)&(time<112)),24)
        for value in (64.,112.,160.,p['configuration_ps'],p['virial_ps'],p['settings']['observation_ps']):
            self.assertEqual(value/dt,round(value/dt))

    def test_extra_recording_preserves_original_native_trajectory(self):
        p=json.loads(cohort.PROTOCOL.read_text());p=json.loads(json.dumps(p))
        # Short physical control, not a member of the registered production cohort.
        s=p['settings'];s['npt']['duration_ps']=s['nvt']['duration_ps']=.01
        s['observation_ps']=.002;p['configuration_ps']=p['virial_ps']=.002
        parent=cohort.parents(p)[0];case=cohort.children(parent,p)[2]
        case=dict(case,side=3,particles=108)
        state=initial(case,s);spec=p['models'][case['model']]
        potential=cohort.ROOT.parent/'potentials'/spec['file']
        # Analytic synthetic potential keeps the test runnable from a source archive.
        from matterweave import EAM
        radial=np.arange(51)*.1
        model=EAM(('X',),(tuple((np.arange(101)*.1)**2*.01),),(tuple((5-radial)**2*.01),),((0.,)*51,),.1,.1,5.,array_backend='numpy')
        with TemporaryDirectory() as temporary:
            first=Path(temporary)/'new';second=Path(temporary)/'original';first.mkdir();second.mkdir()
            final,_=cohort.native(first,state,model,case,s,p)
            old,_=cohort.prior.native(second,state,model,case,s,'synthetic')
            np.testing.assert_array_equal(final.positions,old.positions)
            np.testing.assert_array_equal(final.velocities,old.velocities)
            self.assertEqual(gzip.decompress((first/'energies.csv.gz').read_bytes()),gzip.decompress((second/'energies.csv.gz').read_bytes()))
            with np.load(first/'configurations.npz') as data:
                self.assertEqual(data['positions'].shape,(6,108,3))
                self.assertEqual(data['virials'].shape,(6,4))
                from matterweave.array_eam import _ArrayEAM
                evaluate=_ArrayEAM(model,state.types)
                for x,values in zip(data['positions'],data['virials']):
                    result=evaluate(x,state.cell,True)
                    self.assertAlmostEqual(values[2],result.virial[3],delta=1e-8)
                    self.assertAlmostEqual(values[3],result.virial[1],delta=1e-8)

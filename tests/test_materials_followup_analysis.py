"""Seed counts, paired sensitivity and uncertainty scope in the follow-up."""

from unittest import TestCase, skipUnless
import json
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import numpy as np
except ImportError:
    np=None

if np is not None:
    from benchmarks.analyze_materials_followup import interval,independent,size_contrast,read_parent
    from benchmarks.materials_followup import SALT
    from benchmarks.system_studies import digest


@skipUnless(np is not None,'requires NumPy')
class FollowupIntervals(TestCase):
    def test_student_width_uses_actual_fixed_group_count(self):
        for n,t in ((4,3.182446305284263),(16,2.131449545559323)):
            x=np.arange(n,dtype=float)
            result=interval(x)
            expected=t*x.std(ddof=1)/np.sqrt(n)
            self.assertAlmostEqual(result['high']-result['mean'],expected)
            self.assertEqual(result['groups'],n)

    def test_incomplete_and_nonfinite_groups_are_rejected(self):
        for x in ([1,2,3],np.arange(15),[1,2,3,np.nan]):
            with self.assertRaises(ValueError):interval(x)
            with self.assertRaises(ValueError):independent(x,[1,2,3,4])

    def test_size_envelope_covers_both_dependence_assumptions(self):
        a=np.arange(16,dtype=float)
        for b in (a+2,2-a):
            result=size_contrast(a,b)
            for key in ('registered_interval','paired_sensitivity_interval'):
                self.assertLessEqual(result['low'],result[key]['low'])
                self.assertGreaterEqual(result['high'],result[key]['high'])

    def test_distinct_native_source_groups_are_not_paired(self):
        result=independent([1,2,3,4],[4,3,2,1])
        self.assertAlmostEqual(result['mean'],0)
        self.assertAlmostEqual(result['standard_error'],np.sqrt(5/6))
        self.assertEqual(result['groups'],[4,4])

    def test_reanalysis_rejects_decimated_but_self_consistent_trace(self):
        # Explicit toy observations exercise the fixed cadence and arithmetic,
        # without running dynamics or supplying scientific measurements.
        with TemporaryDirectory() as temporary:
            folder=Path(temporary)
            for sample,valid in ((.02,True),(.04,False)):
                times=np.arange(round(12/sample)+1)*sample
                values=2*times+3
                np.savetxt(folder/'scalars.csv',np.column_stack((np.rint(times/.002),times,values)),
                    delimiter=',',header='step,time,toy',comments='')
                (folder/'rdf.csv').write_text('r,g\n1,1\n')
                mask=(times>=4)&(times<12);late=times>=8
                note=dict(family='salt',dt=.002,protocol_sha256=digest(SALT),sample_rows=int(mask.sum()),
                    means=dict(toy=float(values[mask].mean())),late_minus_early=dict(toy=float(
                        values[mask&late].mean()-values[mask&~late].mean())),
                    artifacts={p.name:digest(p) for p in folder.glob('*.csv')})
                (folder/'summary.json').write_text(json.dumps(note))
                if valid:
                    self.assertAlmostEqual(read_parent(folder,digest(SALT))['late_minus_early']['toy'],8.)
                else:
                    with self.assertRaisesRegex(ValueError,'cadence'):read_parent(folder,digest(SALT))

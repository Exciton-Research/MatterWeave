"""Complete-cohort gates for the fresh material study."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

try:
    import numpy as np
except ImportError:
    np=None
if np is not None:
    from benchmarks import copper_ensemble as experiment
    from benchmarks.copper_ensemble_analysis import analyze
    from benchmarks.copper_ensemble_case import analyze_case


@skipUnless(np is not None,'requires arrays extra')
class EnsembleAnalysis(TestCase):
    def test_partial_success_does_not_allow_material_inference(self):
        p=json.loads(experiment.PROTOCOL.read_text())
        with TemporaryDirectory() as temporary:
            folder=Path(temporary)
            (folder/'environment.json').write_text(json.dumps(dict(settings=p)))
            (folder/'collection.json').write_text(json.dumps(dict(planned=224,completed=223,failed=0,cases=[])))
            with self.assertRaisesRegex(ValueError,'all 224'):analyze(folder)
            self.assertFalse((folder/'analysis.json').exists())

    def test_unregistered_or_strained_cases_cannot_be_curvature_replicas(self):
        p=json.loads(experiment.PROTOCOL.read_text());parent=experiment.parents(p)[0]
        strained=experiment.children(parent,p)[0]
        with TemporaryDirectory() as temporary:
            folder=Path(temporary)
            for case in ({},parent,strained):
                with self.assertRaisesRegex(ValueError,'declared unstrained'):analyze_case(folder,case)
            self.assertFalse((folder/'curvature-cases').exists())

"""Parent identities and physical-phase controls for diagnostic collection."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None


@skipUnless(np is not None, 'requires arrays extra')
class CopperSampling(TestCase):
    def test_registered_factorial_controls_and_cluster_identities(self):
        from benchmarks import copper_sampling as study
        p = json.loads(study.PROTOCOL.read_text()); plan = study.cases(p)
        self.assertEqual(sum(c['engine']=='native' for c in plan),16)
        self.assertEqual(sum(c['engine']=='lammps' for c in plan),136)
        self.assertEqual(len({(c['engine'],c['name']) for c in plan}),152)
        self.assertEqual(len({study.original_case(c,p) for c in plan}),16)
        self.assertEqual(p['source']['new_independent_parents'],0)
        for c in plan:
            for value in (p['duration_ps'],p['scalar_ps'],p['configuration_ps'],*p['primary_window_ps']):
                self.assertAlmostEqual(value/c['dt_ps'],round(value/c['dt_ps']))
        for state in ('A','C'):
            for r in range(8):
                lang=[c for c in plan if c['engine']=='lammps' and c['state']==state and c['replica']==r and c['sampler']=='langevin']
                self.assertEqual(len({c['seed'] for c in lang}),1)
        self.assertEqual(len(study.gate_cases(p)),13)

    def test_dense_recording_preserves_exact_restart_phase_and_input(self):
        from benchmarks import copper_sampling as study
        from matterweave import Cell, Langevin, LennardJones
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint
        p=json.loads(study.PROTOCOL.read_text());p['scalar_ps']=.002
        frames=periodic_md([[1.,1.,1.],[2.3,1.3,1.1]],[[.01,.02,0.],[-.01,-.02,0.]],Cell((8.,)*3),
            masses=[1.,1.],potentials=[LennardJones(cutoff=2.5)],dt=.002,steps=3,pressure=True,
            thermostat=Langevin(.2,.1,37,zero=True,extra_dof=3))
        for frame in frames: pass
        with TemporaryDirectory() as tmp:
            base=Path(tmp);cp=base/'original.npz';save_checkpoint(cp,frame)
            before=hashlib.sha256(cp.read_bytes()).hexdigest();out=base/'recorded';out.mkdir()
            with patch.object(study,'checkpoint',return_value=cp):
                study.save_native(out,dict(engine='native',dt_ps=.002),p,duration=.01,coordinates=.002)
            recorded=list(restart(out/'checkpoint.npz',steps=0,pressure=True))[0]
            direct=list(restart(cp,steps=5,pressure=True))[-1]
            np.testing.assert_array_equal(recorded.positions,direct.positions)
            np.testing.assert_array_equal(recorded.velocities,direct.velocities)
            np.testing.assert_array_equal(recorded.forces,direct.forces)
            self.assertEqual(recorded.step,direct.step)
            self.assertEqual(recorded.settings.thermostat,direct.settings.thermostat)
            self.assertEqual(hashlib.sha256(cp.read_bytes()).hexdigest(),before)
            with np.load(out/'configurations.npz') as a:
                np.testing.assert_array_equal(a['steps'],np.arange(3,9))
                np.testing.assert_allclose(a['elapsed_ps'],np.arange(6)*.002,atol=0.,rtol=0.)

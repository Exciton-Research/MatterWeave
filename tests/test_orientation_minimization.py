"""Joint position/quaternion relaxation, analytic dipole minima and protocols."""

from dataclasses import replace
import json
from math import dist,hypot,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,DipoleField,HarmonicBonds,MinimizationSettings,State,evaluate,minimize)
from matterweave.native import potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State((0,),(1.,),((1.,2.,3.),),((.1,.2,.3),),Cell((8.,)*3),
                 semiaxes=((.4,.6,.8),),quaternions=((.9,.2,.3,.1),),angular_momenta=((.1,.2,.3),))


class RotationalMinimization(TestCase):
    def test_analytic_uniform_field_and_invariants(self):
        s = system()
        field = DipoleField((0.,0.,1.),((1,.2,.3,.4),))
        for scale in (.3,1.,2.):
            result = minimize(s,[field],MinimizationSettings(ftol=1e-8,rotation_scale=scale))
            self.assertTrue(result.converged)
            self.assertLessEqual(result.force_norm,1e-8)
            self.assertAlmostEqual(result.evaluation.energy,-sqrt(.2**2+.3**2+.4**2),delta=3e-15)
            self.assertEqual(replace(result.state,quaternions=s.quaternions),s)
            self.assertAlmostEqual(hypot(*result.state.quaternions[0]),1.,delta=3e-15)
            self.assertEqual(result.evaluation,evaluate(result.state,[field]))

    def test_simultaneous_translation_rotation_and_step_limits(self):
        s = State((0,1),(1.,2.),((1.,2.,3.),(3.,2.2,3.1)),((.1,.2,.3),)*2,Cell((8.,)*3),
                  semiaxes=((.4,.6,.8),)*2,quaternions=((.9,.2,.3,.1),(.8,-.1,.2,.3)),
                  angular_momenta=((.1,.2,.3),)*2)
        terms = (HarmonicBonds(((0,1),),stiffness=2.,length=1.),DipoleField((0.,0.,1.),((1,.2,.3,.4),)))
        result = minimize(s,terms,MinimizationSettings(ftol=1e-7))
        self.assertTrue(result.converged)
        self.assertAlmostEqual(dist(*result.state.positions),1.,delta=1e-7)
        self.assertAlmostEqual(result.evaluation.energy,-2*sqrt(.2**2+.3**2+.4**2),delta=3e-14)
        settings = MinimizationSettings(maxiter=1,dmax=.01,amax=.02)
        limited = minimize(s,terms,settings)
        self.assertEqual(limited.reason,'iteration limit')
        for a,b in zip(limited.state.positions,s.positions):
            self.assertLessEqual(max(abs(x-y) for x,y in zip(a,b)),.010000000001)
        # Quaternion chord length is at most the rotation angle bound.
        for a,b in zip(limited.state.quaternions,s.quaternions):
            self.assertLessEqual(dist(a,b),.020000000001)
        zero = minimize(s,[],MinimizationSettings(ftol=0.))
        self.assertEqual(zero.reason,'zero force')
        self.assertEqual(zero.state,s)
        for params in (dict(amax=0.),dict(rotation_scale=0.),dict(amax=True),dict(rotation_scale=float('inf'))):
            with self.assertRaises(ValueError):
                MinimizationSettings(**params)


@skipUnless(np is not None,'requires arrays extra')
class OrientationProtocol(TestCase):
    def test_minimize_stage_then_dynamics_continues_without_input(self):
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        from matterweave.checkpoint import save_checkpoint,restart
        s = system()
        field = DipoleField((0.,0.,1.),((1,.2,.3,.4),))
        data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,
            semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
            potentials=[potential_spec(field)],dt=.0001,
            stages=[dict(name='relax',minimize=dict(ftol=1e-7,amax=.1,rotation_scale=.7)),
                    dict(name='free',steps=6)])
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'run.npz'
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            self.assertAlmostEqual(frames[0].potential_energy,-sqrt(.2**2+.3**2+.4**2),delta=2e-14)
            save_checkpoint(path,frames[3])
            source.unlink()
            continued = list(restart(path,steps=None,pressure=True))
        self.assertEqual(len(continued),len(frames)-3)
        for a,b in zip(continued,frames[3:]):
            for name in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
            self.assertEqual(a.potential_energy,b.potential_energy)


if __name__ == '__main__':
    import unittest
    unittest.main()

"""Individual selected-axis pressure ramps, masses and conservative loading."""

from dataclasses import asdict,replace
import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import AxisNPT,Cell
from matterweave.npt import _AxisIntegrator,npt_from_spec

try:
    import numpy as np
except ImportError:
    np = None


class AxisSettings(TestCase):
    def test_controls_targets_coupling_and_validation(self):
        p = AxisNPT(.5,.01,.2,1.,axes=('x','y'),
                    axis_controls=(('x',.02,.04,2.),('y',-.01,.01,1.)),ramp_steps=10)
        self.assertEqual(p.pressure_targets(0),(.02,-.01,.01))
        self.assertEqual(p.pressure_targets(5),(.03,0.,.01))
        self.assertEqual(p.pressure_targets(20),(.04,.01,.01))
        self.assertEqual(npt_from_spec(dict(asdict(p),mode='axes')),p)
        for rows in ((('x',.1,.1,1.),('x',.2,.2,1.)),(('z',.1,.1,1.),),
                     (('x',.1,.1,0.),),(('x',True,.1,1.),),(('x',.1,.1),)):
            with self.assertRaises(ValueError):
                replace(p,axis_controls=rows)
        with self.assertRaises(ValueError):
            replace(p,couple='xy')
        with self.assertRaises(ValueError):
            replace(p,ramp_steps=None)
        with self.assertRaises(ValueError):
            p.pressure_targets(-1)

    def test_analytic_piston_mass_reference_work_and_restart_state(self):
        p = AxisNPT(.5,.01,.2,1.,axes=('x','y'),mtk=False,
                    axis_controls=(('x',.02,.02,2.),('y',-.01,-.01,1.)))
        m = _AxisIntegrator(p,2,.01,None)
        box = (2.,3.,4.)
        kicked = m._piston_kick((0.,0.,0.),(2.,3.,4.),(1.,2.,3.,0.,0.,0.),box)
        self.assertEqual(m.axis_masses[:2],(6.,1.5))
        self.assertAlmostEqual(kicked[0],.005*(3.-.02*prod(box))/6.,delta=1e-16)
        self.assertAlmostEqual(kicked[1],.005*(5.+.01*prod(box))/1.5,delta=1e-16)
        self.assertEqual(kicked[2],0.)
        box2 = (2.2,2.8,4.)
        hydro = (.02-.01)/2
        strain = .5*prod(box)*sum((target-hydro)*(b/a)**2 for target,b,a in zip((.02,-.01,hydro),box2,box))
        self.assertAlmostEqual(m.energy(0.,box2),hydro*prod(box2)+strain,delta=2e-16)
        restored = _AxisIntegrator(p,2,.01,m.rates,chain_state=m.chain_state)
        self.assertEqual(restored.reference_box,box)
        self.assertEqual(restored.energy(0.,box2),m.energy(0.,box2))
        saved = json.loads(m.chain_state)
        saved.pop('axis_reference_box')
        with self.assertRaisesRegex(ValueError,'reference box'):
            _AxisIntegrator(p,2,.01,m.rates,chain_state=json.dumps(saved))


@skipUnless(np is not None,'requires arrays extra')
class AxisRuns(TestCase):
    def test_point_sphere_ellipsoid_ramps_chains_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        positions = np.array([(2.+i,2.+j,2.+k) for i in range(2) for j in range(2) for k in range(2)])
        velocity = np.random.default_rng(17).normal(0.,.1,positions.shape)
        for body in ({},dict(radii=[.1]*8),dict(semiaxes=[(.1,.15,.2)]*8)):
            for ramp in (False,True):
                control = AxisNPT(.1,.001,.2,1.,axes=('x','y'),tchain=3,pchain=2,tloop=2,ploop=2,
                    axis_controls=(('x',.002,.003 if ramp else .002,2.),('y',-.001,-.002 if ramp else -.001,1.)),
                    ramp_steps=8 if ramp else None)
                frames = list(periodic_md(positions,velocity,Cell((8.,9.,10.),periodic=(True,True,False)),
                    npt=control,dt=.0002,steps=8,pressure=True,**body))
                self.assertEqual(frames[-1].settings.box[2],10.)
                self.assertEqual(frames[-1].extended_energy is None,ramp)
                for middle in (0,3):
                    with TemporaryDirectory() as tmp:
                        path = Path(tmp)/'axes.npz'
                        save_checkpoint(path,frames[middle])
                        actual = list(restart(path,steps=8-middle,pressure=True))
                    self.assertEqual(len(actual),9-middle)
                    for a,b in zip(actual,frames[middle:]):
                        for name in ('positions','velocities','forces','npt_rates','quaternions','angular_momenta','angular_velocities'):
                            if getattr(a,name) is not None:
                                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_conservative_external_work_energy_convergence_and_shared_limit(self):
        from matterweave.array_md import periodic_md
        x = np.array([(2.+i,2.+j,2.+k) for i in range(2) for j in range(2) for k in range(2)])
        v = np.random.default_rng(718).normal(0.,.2,x.shape)
        shared = AxisNPT(.2,.001,.2,1.,axes=('x','y'))
        explicit = replace(shared,axis_controls=(('x',.001,.001,1.),('y',.001,.001,1.)))
        for a,b in zip(periodic_md(x,v,(8.,9.,10.),npt=shared,dt=.0002,steps=5),
                       periodic_md(x,v,(8.,9.,10.),npt=explicit,dt=.0002,steps=5)):
            np.testing.assert_array_equal(a.positions,b.positions)
            np.testing.assert_array_equal(a.velocities,b.velocities)
            self.assertEqual(a.extended_energy,b.extended_energy)
        p = replace(shared,axis_controls=(('x',.002,.002,2.),('y',-.001,-.001,1.)),tchain=3,pchain=2)
        drifts = []
        for dt in (.002,.001):
            frames = list(periodic_md(x,v,(8.,9.,10.),npt=p,dt=dt,steps=round(.04/dt)))
            drifts.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
        self.assertLess(drifts[1],drifts[0]/3.5)


if __name__ == '__main__':
    import unittest
    unittest.main()

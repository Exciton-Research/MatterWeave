"""Selected cell generators: work, restricted motion and complete continuation."""

from dataclasses import replace
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,StressNPT,TriclinicNPT
from matterweave.npt import npt_from_spec

try:
    import numpy as np
except ImportError:
    np = None


SUBSETS = tuple(c for n in range(4) for c in combinations(('xy','xz','yz'),n))


class Settings(TestCase):
    def test_selection_validation_and_protocol_spec(self):
        for subset in SUBSETS:
            for mode in ('tri','stress'):
                s = npt_from_spec(dict(mode=mode,temperature=1.,pressure=.01,tdamp=.3,pdamp=1.,shear_axes=list(subset)))
                self.assertEqual(s.shear_axes,subset)
        for bad in (None,True,['x'],['xy','xy'],[False]):
            with self.assertRaises(ValueError):
                TriclinicNPT(1.,.01,.3,1.,shear_axes=bad)


@skipUnless(np is not None,'requires arrays extra')
class Generators(TestCase):
    def test_analytic_selected_shear_acceleration(self):
        from matterweave.array_md import periodic_md
        from matterweave.npt import _TriclinicIntegrator
        x,v = np.array([[.3,.4,.1],[2.,1.,1.]]),np.array([[.1,1.,.7],[-.4,.1,-1.]])
        box,m = np.array((6.,7.,8.)),np.array((1.,2.))
        for subset in SUBSETS:
            settings = TriclinicNPT(1.,.001,.3,1.,shear_axes=subset)
            expected = np.array([(m*v[:,a]*v[:,b]).sum()/3 if name in subset else 0.
                                 for name,(a,b) in zip(('xy','xz','yz'),((0,1),(0,2),(1,2)))])
            errors = []
            for dt in (.001,.0005):
                last = list(periodic_md(x,v,box,masses=m,npt=settings,dt=dt,steps=1))[-1]
                measured = 2*np.array(last.settings.cell.tilts)/(box[[1,2,2]]*dt**2)
                errors.append(np.max(abs(measured-expected)))
                for i,name in enumerate(('xy','xz','yz')):
                    if name not in subset:
                        self.assertEqual(last.npt_rates[4+i],0.)
            if any(expected):
                self.assertLess(errors[1],errors[0]/3)
            self.assertLess(errors[1],2e-6)
            self.assertEqual(_TriclinicIntegrator(settings,2,.001,None,cell=Cell(box)).piston_dof,3+len(subset))
        with self.assertRaisesRegex(ValueError,'inactive shear'):
            next(periodic_md(x,v,box,npt=TriclinicNPT(1.,.01,.3,1.,shear_axes=()),
                             _npt_rates=(0.,0.,0.,0.,.1,0.,0.,0.)))

    def test_selected_generators_preserve_affine_advection(self):
        from matterweave.npt import _TriclinicIntegrator
        cell = Cell((6.,7.,8.),(.5,-.3,.4))
        e = _TriclinicIntegrator(TriclinicNPT(1.,.01,.3,1.,shear_axes=()),2,.02,None,cell=cell)
        x = np.array((cell.cartesian((.2,.3,.4)),))
        y = e._remap(x,(.2,-.1,.3,0.,0.,0.))
        np.testing.assert_allclose(e.cell.tilts,np.array(cell.tilts)*np.exp(.01*np.array((.2,.2,-.1))),rtol=0,atol=1e-15)
        np.testing.assert_allclose(e.cell.fractional(y[0]),(.2,.3,.4),rtol=0,atol=2e-16)

    def test_energy_and_exact_point_sphere_ellipsoid_restarts(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from tests.test_asphere_npt import state,model
        from tests.test_sphere_npt import system
        from matterweave import LennardJones
        for finite in ('point','sphere','ellipsoid'):
            s = state() if finite == 'ellipsoid' else system()
            extra = (dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                          potentials=[model()]) if finite == 'ellipsoid' else
                     dict(model=LennardJones(.2,1.,4.)))
            if finite == 'sphere':
                extra.update(radii=s.radii,angular_velocities=s.angular_velocities)
            for subset in SUBSETS:
                cls = StressNPT if len(subset)%2 else TriclinicNPT
                settings = cls(.1,.00002,.3,2.,tchain=3,pchain=3,shear_axes=subset)
                if cls is StressNPT:
                    settings = replace(settings,deviatoric=(.00001,-.00001,0.,.00002,-.00001,.00001))
                kwargs = dict(masses=s.masses,types=s.types,npt=settings,pressure=True,**extra)
                frames = list(periodic_md(s.positions,s.velocities,Cell(s.cell.lengths,(.3,-.2,.1)),dt=.002,steps=20,**kwargs))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'selected.npz'
                    for split in (0,7):
                        save_checkpoint(path,frames[split])
                        for a,b in zip(restart(path,steps=20-split,pressure=True),frames[split:]):
                            for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                                if getattr(a,name) is not None:
                                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.settings.cell,b.settings.cell)
                            self.assertEqual(a.npt_rates,b.npt_rates)
                            self.assertEqual(a.chain_state,b.chain_state)
                            self.assertEqual(a.extended_energy,b.extended_energy)
                drift = []
                for dt in (.004,.002):
                    trajectory = list(periodic_md(s.positions,s.velocities,s.cell,dt=dt,steps=round(.08/dt),**kwargs))
                    drift.append(max(abs(f.extended_energy-trajectory[0].extended_energy) for f in trajectory))
                self.assertLess(drift[1],.28*drift[0])


if __name__ == '__main__':
    import unittest
    unittest.main()

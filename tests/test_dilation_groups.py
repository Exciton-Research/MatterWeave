"""Selective position remapping across pressure modes and finite particles."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import AxisNPT,AnisotropicNPT,Cell,IsotropicNPT,StressNPT,TriclinicNPT

try:
    import numpy as np
except ImportError:
    np = None


class Selection(TestCase):
    def test_validation(self):
        for bad in (3,False,[0,0],[-1],[True],[.2]):
            with self.assertRaises(ValueError):
                IsotropicNPT(1.,.01,.3,1.,dilate_particles=bad)
        self.assertEqual(IsotropicNPT(1.,.01,.3,1.,dilate_particles=[2,0]).dilate_particles,(0,2))
        self.assertEqual(IsotropicNPT(1.,.01,.3,1.,dilate_particles=[]).dilate_particles,())


@skipUnless(np is not None,'requires arrays extra')
class Dilation(TestCase):
    def test_analytic_zero_velocity_remap_and_all_particles_limit(self):
        from matterweave.array_md import periodic_md
        x,v = np.array(((1.,2.,3.),(3.,2.,1.))),np.zeros((2,3))
        cell = Cell((8.,9.,10.))
        for cls in (IsotropicNPT,AnisotropicNPT,AxisNPT,TriclinicNPT,StressNPT):
            settings = cls(1.,.01,.3,1.,dilate_particles=(0,))
            rates = (0.,.03,0.) if cls is IsotropicNPT else (0.,.03,.02,-.01,0.)
            if issubclass(cls,TriclinicNPT):
                rates = (0.,.03,.02,-.01,.01,-.02,.015,0.)
            f = list(periodic_md(x,v,cell,npt=settings,_npt_rates=rates,dt=.001,steps=1))[-1]
            np.testing.assert_array_equal(f.positions[1],x[1])
            current = f.settings.cell or Cell(f.settings.box)
            np.testing.assert_allclose(current.fractional(f.positions[0]),cell.fractional(x[0]),rtol=0,atol=2e-16)
            self.assertIsNone(f.extended_energy)
            options = dict(npt=replace(settings,dilate_particles=None),steps=10,dt=.001)
            default = list(periodic_md(x,v,cell,**options))
            options['npt'] = replace(settings,dilate_particles=(0,1))
            selected = list(periodic_md(x,v,cell,**options))
            for a,b in zip(default,selected):
                np.testing.assert_array_equal(a.positions,b.positions)
                self.assertEqual(a.settings.cell,b.settings.cell)
                self.assertEqual(a.extended_energy,b.extended_energy)
        with self.assertRaisesRegex(ValueError,'unknown dilate_particles'):
            next(periodic_md(x,v,cell,npt=IsotropicNPT(1.,.01,.3,1.,dilate_particles=(2,))))

    def test_point_sphere_ellipsoid_chains_ramps_and_exact_restarts(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from tests.test_asphere_npt import state,model
        from tests.test_sphere_npt import system
        from matterweave import LennardJones
        for body in ('point','sphere','ellipsoid'):
            s = state() if body == 'ellipsoid' else system()
            extra = (dict(semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                          potentials=[model()]) if body == 'ellipsoid' else dict(model=LennardJones(.2,1.,4.)))
            if body == 'sphere':
                extra.update(radii=s.radii,angular_velocities=s.angular_velocities)
            for cls in (IsotropicNPT,AnisotropicNPT,AxisNPT,TriclinicNPT,StressNPT):
                settings = cls(.1,.00002,.3,2.,dilate_particles=(0,),tchain=3,pchain=3,
                               final_temperature=.2,final_pressure=.00001,ramp_steps=10)
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                              npt=settings,steps=15,dt=.002,pressure=True,**extra))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'dilate.npz'
                    for split in (0,6,11):
                        save_checkpoint(path,frames[split])
                        actual = list(restart(path,steps=15-split,pressure=True))
                        self.assertEqual(len(actual),len(frames[split:]))
                        for a,b in zip(actual,frames[split:]):
                            for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities'):
                                if getattr(a,name) is not None:
                                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.settings.cell,b.settings.cell)
                            self.assertEqual(a.chain_state,b.chain_state)
                            self.assertEqual(a.npt_rates,b.npt_rates)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                            self.assertIsNone(a.extended_energy)


if __name__ == '__main__':
    import unittest
    unittest.main()

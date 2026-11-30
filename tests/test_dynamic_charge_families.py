"""Complete Slater, CTIP, overlap and long-range finite-inertia charge phases."""

from dataclasses import replace
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (ChargeDynamics,LongRangeQEq,QTPIE,RelativeQEq,StreitzMintmire,SlaterQEq,CTIP,
    Ewald,PPPM,DipoleEwald,DipolePPPM,PeriodicImages,SpecialBonds,Cell,State,evaluate,velocity_verlet)
from matterweave.native import potential_from_spec,potential_spec
from tests.test_streitz import model as slater,cluster
from tests.test_ctip import model as ctip

try:
    import numpy as np
except ImportError:
    np=None


def short_models():
    rows=((1,3.,25.,1.,.224),(2,7.,28.,1.2,.5434))
    return (QTPIE(rows,cutoff=8.,field=(.1,-.03,.02),energy_scale=2.3),
        RelativeQEq(rows,cutoff=8.,field=(.1,-.03,.02),field_scale=1.4,energy_scale=2.3),
        *(slater(cls,summation=mode,taper_width=7.,energy_scale=2.3)
            for cls in (StreitzMintmire,SlaterQEq) for mode in cls.summations),
        replace(ctip(energy_scale=2.3),coefficients=((1,-5.84,14.15739,.54929,0.,.1,5.),
            (2,0.,15.655862,1.428571,-.05,0.,7.))))


def system():
    return replace(cluster(),charges=(.16,-.09,.04,-.01),charge_velocities=(.01,-.02,.03,-.02))


class AdditionalChargePhase(TestCase):
    def test_scaled_complete_charge_gradients_and_fixed_selection(self):
        s=system();h=2e-6
        for parent in short_models():
            with self.subTest(model=type(parent).__name__,mode=getattr(parent,'summation',None)):
                p=ChargeDynamics(parent,mass_by_type=((1,.3),(2,.7)),particles=(7,41),total_charge=.2)
                s=replace(s,charge_velocities=(.01,0.,-.01,0.))
                before=evaluate(s,[p],virial=True)
                self.assertEqual(before,replace(parent.evaluate_equilibrated(s,virial=True),charges=None))
                gradient=parent.charge_gradient(s)
                for i in range(4):
                    energies=[]
                    for sign in (-2,-1,1,2):
                        charges=list(s.charges);charges[i]+=sign*h
                        energies.append(parent.evaluate_equilibrated(replace(s,charges=charges)).energy)
                    expected=(energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
                    self.assertAlmostEqual(gradient[i],expected,delta=2e-9)
                end=list(velocity_verlet(s,[p],.0001,4))[-1][0]
                self.assertEqual(end.charges[1::2],s.charges[1::2])
                self.assertEqual(end.charge_velocities[1::2],(0.,0.))
                self.assertAlmostEqual(end.charges[0]+end.charges[2],.2,delta=3e-17)
                self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)

    def test_ctip_penalty_boundary_gradient_and_continuity(self):
        parent=short_models()[-1];s=system();h=1e-7
        for site,bound in ((0,0.),(0,.1),(1,-.05),(1,0.)):
            q=list(s.charges);q[site]=bound;current=replace(s,charges=q)
            gradient=parent.charge_gradient(current)[site]
            values=[]
            for sign in (-1,1):
                trial=q[:];trial[site]+=sign*h
                snapshot=replace(s,charges=trial)
                self.assertLess(abs(parent.charge_gradient(snapshot)[site]-gradient),2e-5)
                values.append(parent.evaluate_equilibrated(snapshot).energy)
            self.assertAlmostEqual((values[1]-values[0])/(2*h),gradient,delta=2e-6)

    def test_longrange_phase_cache_preserves_equilibrium_stability_check(self):
        # A zero-residual saddle has valid instantaneous forces but no
        # stable charge minimum. Preparing a dynamic response cannot mark
        # the separate equilibrium Hessian as already checked.
        s=State((7,19),(1.,1.),((1.,1.,1.),(1.1,1.,1.)),((0.,)*3,)*2,
            Cell((8.,)*3),types=(1,2),charges=(0.,0.))
        parent=LongRangeQEq(((1,0.,1.),(2,0.,1.)),Ewald(cutoff=3.,alpha=.8,kmax=2))
        self.assertEqual(parent.charge_gradient(s),(0.,0.))
        self.assertEqual(parent._cache,None)
        with self.assertRaisesRegex(ValueError,'stable charge minimum'):parent.equilibrate(s)
        shifted=replace(s,charges=(.01,-.01));gradient=parent.charge_gradient(shifted)
        self.assertLess(gradient[0]-gradient[1],0.)


@skipUnless(np is not None,'requires arrays extra')
class AdditionalChargeArrays(TestCase):
    def test_all_models_exact_ensemble_phase_continuation(self):
        from matterweave import NoseHoover,AxisNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        for parent in short_models():
            p=ChargeDynamics(parent,mass=.4,total_charge=.1)
            for bath in ({},dict(nvt=NoseHoover(.1,.3)),
                    dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy'))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    charges=s.charges,charge_velocities=s.charge_velocities,potentials=[p],dt=.0001,steps=6,
                    pressure=True,**bath))
                with TemporaryDirectory() as tmp:
                    path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);actual=list(restart(path,steps=3,pressure=True))
                for a,b in zip(actual,frames[3:]):
                    for name in ('positions','velocities','forces','charges','charge_velocities'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.charge_kinetic_energy,b.charge_kinetic_energy)
                    self.assertEqual(a.extended_energy,b.extended_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_longrange_background_slab_images_and_permanent_dipole_gradients(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),ids=range(4),quaternions=((1.,0.,0.,0.),)*4,semiaxes=((.3,.4,.5),)*4,
            angular_momenta=((.01,.02,.03),)*4)
        special=SpecialBonds(((0,1),(1,2)),(1.,)*3,(0.,.5,1.))
        for cls in (Ewald,PPPM,DipoleEwald,DipolePPPM):
            for slab in (False,True):
                options=dict(cutoff=8.,alpha=.3,dielectric=2.,neutralizing_background=True,slab_factor=3. if slab else None)
                options.update(dict(kmax=2) if cls in (Ewald,DipoleEwald) else dict(mesh=(8,10,12),order=4))
                if cls in (DipoleEwald,DipolePPPM):options['dipoles']=((1,.01,.02,-.01),(2,-.02,.01,.03))
                kernel=cls(**options)
                if not slab:kernel=PeriodicImages(kernel)
                parent=LongRangeQEq(((1,-.4,10.),(2,.2,12.)),kernel,particles=(0,2),total_charge=.2,special_bonds=special)
                current=replace(s,cell=Cell((26.,)*3,(.3,0.,0.),periodic=(True,True,not slab)),
                    charge_velocities=(.01,0.,-.01,0.))
                p=ChargeDynamics(parent,mass=.3)
                gradient=parent.charge_gradient(current);h=2e-6
                for i in range(4):
                    energies=[]
                    for sign in (-1,1):
                        q=list(current.charges);q[i]+=sign*h
                        energies.append(parent.evaluate_equilibrated(replace(current,charges=q)).energy)
                    self.assertAlmostEqual(gradient[i],(energies[1]-energies[0])/(2*h),delta=2e-10)
                # Converged and finite-inertia solves keep independent
                # caches, with a charge-independent linear dipole term.
                parent.equilibrate(current)
                self.assertEqual(parent.charge_gradient(current),gradient)
                frames=list(periodic_md(current.positions,current.velocities,current.cell,masses=current.masses,
                    types=current.types,charges=current.charges,charge_velocities=current.charge_velocities,
                    semiaxes=current.semiaxes,angular_momenta=current.angular_momenta,potentials=[p],
                    dt=.0001,steps=4,pressure=True))
                with TemporaryDirectory() as tmp:
                    path=Path(tmp)/'long.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=2,pressure=True))
                for a,b in zip(actual,frames[2:]):
                    for name in ('positions','charges','charge_velocities','quaternions','torques'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.extended_energy,b.extended_energy)
                self.assertAlmostEqual(fsum(frames[-1].charges[::2]),.2,delta=3e-17)


if __name__=='__main__':
    import unittest
    unittest.main()

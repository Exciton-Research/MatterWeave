"""Noncentral point forces must drive cell work with the full virial tensor."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
import json

from matterweave import (Cell,State,UniformField,PlanarWall,QTPIE,RelativeQEq,
                         TriclinicNPT,StressNPT,evaluate)
from matterweave.native import potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


@skipUnless(np is not None,'requires arrays extra')
class PointCellWork(TestCase):
    def test_nine_component_callback_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        force = np.array((.01,.02,.03))
        def callback(x,box):
            forces = np.broadcast_to(force,x.shape).copy()
            matrix = x.T@forces
            tensor = matrix[(0,1,2,0,0,1,1,2,2),(0,1,2,1,2,2,0,0,1)]
            return -float(np.sum(x*forces)),forces,tensor
        x,v = [(2.,3.,4.),(3.,4.,5.)],[(.2,.1,.1),(-.1,.1,-.2)]
        options = dict(npt=TriclinicNPT(.5,.001,.2,1.),dt=.0001,steps=6,pressure=True)
        expected = list(periodic_md(x,v,(8.,9.,10.),potentials=[UniformField(force=force,virial_mode='position')],**options))
        actual = list(periodic_md(x,v,(8.,9.,10.),extra_potentials={'field':callback},**options))
        for a,b in zip(actual,expected):
            np.testing.assert_allclose(a.positions,b.positions,rtol=0.,atol=2e-15)
            np.testing.assert_allclose(a.npt_rates,b.npt_rates,rtol=0.,atol=2e-15)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'callback.npz'
            save_checkpoint(path,actual[2])
            for a,b in zip(restart(path,steps=4,extra_potentials={'field':callback},pressure=True),actual[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.velocities,b.velocities)
                self.assertEqual(a.integration_virial_lower,b.integration_virial_lower)

    def test_lab_force_does_not_drive_workless_shear(self):
        from matterweave.array_md import periodic_md
        x,v = [(2.,3.,4.),(3.,4.,5.)],np.zeros((2,3))
        cell = Cell((8.,9.,10.))
        bath = TriclinicNPT(.5,0.,.2,1.,mtk=False)
        for term in (UniformField(force=(0.,0.,.05),virial_mode='position'),
                     PlanarWall(face='zhi',position=6.,method='harmonic',epsilon=.1,
                                virial_mode='position',allow_periodic=True)):
            frames = list(periodic_md(x,v,cell,potentials=[term],npt=bath,dt=.0001,steps=5,pressure=True))
            for frame in frames:
                self.assertEqual(frame.npt_rates[4:7],(0.,0.,0.))
                self.assertEqual(frame.settings.cell.tilts,(0.,0.,0.))
        frames = list(periodic_md(x,v,cell,potentials=[UniformField(force=(.05,0.,0.),virial_mode='position')],
                                 npt=bath,dt=.0001,steps=1,pressure=True))
        self.assertGreater(frames[-1].npt_rates[5],0.)

    def models(self):
        pair = ((1,3.,25.,1.,.224),(2,7.,28.,1.2,.5434))
        x = [(5.,5.,5.),(6.2,5.2,5.1),(5.3,6.5,5.7),(6.8,6.7,5.4)]
        s = State(range(4),[1.,2.,1.,2.],x,[(0.,0.,0.)]*4,Cell((26.,)*3),types=[1,2,1,2])
        yield s,QTPIE(pair,cutoff=8.,field=(.2,-.1,.05))
        yield s,RelativeQEq(pair,cutoff=8.,field=(.2,-.1,.05))
        spec = json.loads((Path(__file__).with_name('fixtures')/'reaxff-acks2-water.json').read_text())
        spec.update(charge_method='qtpie',gaussian_exponents=((1,.224),(2,.5434)),field=(.03,-.02,.01))
        yield State(range(3),[16.,1.,1.],[(6.,6.,6.),(6.96,6.,6.),(5.76,6.93,6.)],
                    [(0.,0.,0.)]*3,Cell((26.,)*3),types=[1,2,2]),potential_from_spec(spec)

    def test_charge_and_reactive_models_use_lower_work_and_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        dt = 1e-6
        for state,term in self.models():
            initial = evaluate(state,[term],virial=True)
            self.assertIsNotNone(initial.virial_lower)
            self.assertGreater(max(abs(a-b) for a,b in zip(initial.virial_lower,initial.virial[3:])),1e-6)
            for bath in (TriclinicNPT(.5,0.,.2,1.,mtk=False),
                         StressNPT(.5,0.,.2,1.,mtk=False,deviatoric=(.001,-.001,0.,.0002,0.,0.))):
                frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
                    charges=state.charges,potentials=[term],npt=bath,dt=dt,steps=5,pressure=True))
                if type(bath) is TriclinicNPT:
                    mass = (len(state.ids)+1)*.5
                    for actual,work in zip(frames[1].npt_rates[4:7],initial.virial_lower):
                        self.assertAlmostEqual(actual,dt*work/mass,delta=2e-12)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=3,pressure=True),frames[2:]):
                        for key in ('positions','velocities','forces','charges','npt_rates'):
                            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                        self.assertEqual(a.integration_virial_lower,b.integration_virial_lower)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_noncentral_extended_energy_refines_quadratically(self):
        from matterweave.array_md import periodic_md
        x,v = [(2.,3.,4.),(3.,4.,5.)],[(.2,.1,.1),(-.1,.1,-.2)]
        for term in (UniformField(force=(.01,.02,.03),virial_mode='position'),
                     PlanarWall(face='zhi',position=6.,method='harmonic',epsilon=.1,
                                virial_mode='position',allow_periodic=True)):
            errors = []
            for dt in (.004,.002,.001):
                frames = list(periodic_md(x,v,Cell((8.,9.,10.)),potentials=[term],
                    npt=TriclinicNPT(.5,.001,.2,1.),dt=dt,steps=round(.1/dt)))
                errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
            self.assertGreater(errors[0]/errors[1],3.8)
            self.assertGreater(errors[1]/errors[2],3.8)

"""Sphere pressure control, complete contact virials and exact ensemble state."""

from dataclasses import replace
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,GranularContact,LennardJones,State,evaluate
from matterweave.npt import AnisotropicNPT,IsotropicNPT,StressNPT,TriclinicNPT

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State([0,1],[1.,2.],[[1.,1.,1.],[2.4,1.1,1.2]],[[.1,.02,0.],[-.1,.03,.02]],
        Cell([12.]*3),radii=[.5,.7],angular_velocities=[(.1,.2,.3),(-.1,.3,.1)])


@skipUnless(np is not None,'requires optional NumPy')
class SpherePressure(TestCase):
    modes = IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT

    def settings(self,mode,**extra):
        if mode is StressNPT:
            extra.setdefault('deviatoric',(.00001,-.00001,0.,.00002,-.00001,.00001))
        return mode(.1,.00002,.3,2.,**extra)

    def frames(self,settings,dt=.002,steps=50,initial=None,**extra):
        from matterweave.array_md import periodic_md
        s = initial or system()
        if isinstance(settings,TriclinicNPT) and initial is None:
            s = replace(s,cell=Cell(s.cell.lengths,(.3,-.2,.1)))
        extra.setdefault('model',LennardJones(.2,1.,4.))
        return list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,
            angular_velocities=s.angular_velocities,npt=settings,dt=dt,steps=steps,pressure=True,**extra))

    def test_extended_energy_all_modes_and_fixed_radii(self):
        for mode in self.modes:
            for chain in (1,3):
                for mtk in (False,True):
                    with self.subTest(mode=mode.__name__,chain=chain,mtk=mtk):
                        settings = self.settings(mode,tchain=chain,pchain=chain,mtk=mtk)
                        errors = []
                        for dt in (.004,.002):
                            frames = self.frames(settings,dt=dt,steps=round(.2/dt))
                            errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
                        self.assertLess(errors[1],.27*errors[0])
                        for frame in frames:
                            np.testing.assert_array_equal(frame.radii,system().radii)
                            np.testing.assert_array_equal(frame.settings.box,frame.settings.cell.lengths)
                            self.assertFalse(frame.radii.flags.writeable)

    def test_pressure_uses_translation_and_lower_contact_virial(self):
        from matterweave.finite_npt import _FiniteParticleNPT
        initial = replace(system(),positions=[[1.,1.,1.],[1.85,1.25,1.1]],radii=[.5,.5])
        for method,history in (('hooke',False),('hooke',True),('hertz',True)):
            contacts = GranularContact(100.,normal_damping=1.,tangential_damping=2.,friction=10.,
                                      method=method,history=history)
            result = evaluate(initial,[contacts],virial=True)
            outer = np.outer(initial.displacement(0,1),result.forces[0])
            expected = tuple(outer[a,b] for a,b in ((1,0),(2,0),(2,1)))
            np.testing.assert_allclose(result.virial_lower,expected,rtol=0,atol=2e-15)
            self.assertGreater(max(abs(a-b) for a,b in zip(result.virial[3:],expected)),.001)
            controller = _FiniteParticleNPT(TriclinicNPT(.1,0.,.3,2.,mtk=False),initial,.002)
            v,mass = np.array(initial.velocities),np.array(initial.masses)[:,None]
            actual = controller._kick((0.,)*6,v,mass,result,initial.cell.lengths)
            kinetic = v.T@(mass*v)
            kinetic = tuple(kinetic[a,b] for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)))
            drive = tuple(result.virial[:3])+expected
            target = tuple(.001*(k+w)/((2+1)*.1*2.**2) for k,w in zip(kinetic,drive))
            np.testing.assert_allclose(actual,target,rtol=0,atol=2e-18)
            spinning = replace(initial,angular_velocities=np.array(initial.angular_velocities)*10)
            other = _FiniteParticleNPT(controller.mechanics.settings,spinning,.002)
            self.assertEqual(actual,other._kick((0.,)*6,v,mass,result,initial.cell.lengths))
            self.assertEqual(controller.mechanics.dof,12)

    def test_time_reversal(self):
        from matterweave.array_md import periodic_md
        for mode in self.modes:
            settings = self.settings(mode,tchain=3,pchain=3)
            frames = self.frames(settings)
            first,last = frames[0],frames[-1]
            saved = json.loads(last.chain_state)
            for name in ('particle','piston'):
                saved[name]['rates'] = [-r for r in saved[name]['rates']]
            backward = list(periodic_md(last.positions,-last.velocities,last.settings.cell,masses=last.settings.masses,
                radii=last.radii,angular_velocities=-last.angular_velocities,model=last.settings.model,npt=settings,
                dt=.002,steps=50,_npt_rates=[-r for r in last.npt_rates],_chain_state=json.dumps(saved)))
            for a,b in ((backward[-1].positions,first.positions),(backward[-1].velocities,-first.velocities),
                        (backward[-1].angular_velocities,-first.angular_velocities),
                        (backward[-1].settings.cell.vectors,first.settings.cell.vectors)):
                np.testing.assert_allclose(a,b,rtol=0,atol=3e-13)

    def check_restart(self,frames):
        from matterweave.checkpoint import restart,save_checkpoint
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'restart.npz'
            split = len(frames)//2
            save_checkpoint(path,frames[split])
            with np.load(path) as archive:
                self.assertEqual(json.loads(archive['metadata'].item())['version'],25)
            actual = list(restart(path,steps=len(frames)-split-1,pressure=True))
            self.assertEqual(len(actual),len(frames[split:]))
            for a,b in zip(actual,frames[split:]):
                for name in ('positions','velocities','forces','angular_velocities','torques'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                for name in ('npt_rates','chain_state','extended_energy','integration_virial_lower','contact_history','pressure_tensor'):
                    self.assertEqual(getattr(a,name),getattr(b,name))
                self.assertEqual(a.settings.cell,b.settings.cell)

    def test_ramps_reference_resets_and_history_restart(self):
        for mode in self.modes:
            self.check_restart(self.frames(self.settings(mode,tchain=1,pchain=1),steps=40))
            for ramp in (False,True):
                extra = dict(final_temperature=.13,final_pressure=.00003,ramp_steps=30) if ramp else {}
                if mode is StressNPT and ramp: extra['reference_reset_steps'] = 7
                frames = self.frames(self.settings(mode,tchain=3,pchain=3,tloop=2,ploop=2,**extra),steps=40)
                self.check_restart(frames)
                self.assertEqual(frames[-1].extended_energy is None,ramp)
            initial = replace(system(),positions=[[1.,1.,1.],[1.9,1.,1.]],radii=[.5,.5])
            for method in ('hooke','hertz'):
                contacts = GranularContact(100.,normal_damping=1.,tangential_damping=2.,friction=.5,
                                          method=method,history=True)
                frames = self.frames(self.settings(mode,tchain=3,pchain=3),initial=initial,steps=40,
                                     model=None,potentials=[contacts])
                self.check_restart(frames)
                self.assertTrue(any(f.contact_history for f in frames))
                self.assertTrue(all(f.extended_energy is None for f in frames))

    def test_cli_protocol_and_malformed_archives(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        initial = system()
        settings = dict(mode='tri',temperature=.1,pressure=.00002,tdamp=.3,pdamp=2.,tchain=3,pchain=3)
        data = dict(version=1,positions=initial.positions,velocities=initial.velocities,box=initial.cell.lengths,
            masses=initial.masses,radii=initial.radii,angular_velocities=initial.angular_velocities,
            potentials={},dt=.002,steps=30,npt=settings)
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'restart.npz'
            source.write_text(json.dumps(data))
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args),'--body-temperature',
                    '--pressure','--extended-energy'],capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source)
            before = cli('--input',source,'--steps',13,'--checkpoint',path)
            after = cli('--resume',path,'--steps',17)
            self.assertEqual(before+after[1:],full)
            self.assertNotEqual(full[0]['volume'],full[-1]['volume'])
            with np.load(path) as archive:
                arrays = {key:archive[key] for key in archive.files}
            for mutation in ('downgrade','missing_lower','bad_lower','missing_cell','missing_chain','missing_history','missing_npt'):
                edited = dict(arrays)
                meta = json.loads(edited['metadata'].item())
                if mutation == 'downgrade': meta['version'] = 24
                if mutation == 'missing_lower': edited.pop('integration_virial_lower')
                if mutation == 'bad_lower': edited['integration_virial_lower'] = np.array([0.,float('nan'),0.])
                if mutation == 'missing_cell': meta['cell'] = None
                if mutation == 'missing_chain': meta.pop('chain_state')
                if mutation == 'missing_history': meta.pop('contact_history')
                if mutation == 'missing_npt': meta.pop('npt')
                np.savez(path,**dict(edited,metadata=json.dumps(meta)))
                with self.assertRaises(ValueError): list(restart(path,steps=1))
            data.pop('npt')
            data.pop('steps')
            data['stages'] = [dict(name='heat',steps=8,nvt=dict(temperature=.1,tdamp=.3)),
                             dict(name='pressure',steps=12,npt=settings),dict(name='release',steps=10)]
            source.write_text(json.dumps(data))
            staged = list(run_protocol(read_run(source),pressure=True))
            for split in (5,14,26):
                save_checkpoint(path,staged[split])
                actual = list(restart(path,steps=30-staged[split].step,pressure=True))
                self.assertEqual(len(actual),len(staged[split:]))
                for a,b in zip(actual,staged[split:]):
                    for name in ('positions','velocities','forces','angular_velocities','torques'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.chain_state,b.chain_state)
                    self.assertEqual(a.settings.cell,b.settings.cell)

    def test_native_numpy_chain_energy_matches_json_types(self):
        from matterweave.nhchains import _Chain,_masses
        rates = [-.8335757604598717,-.6870168446913365,-.8730461748771762]
        coordinates = [-.03310777766857293,-.031565233931150335,-.03520500949662795]
        masses = _masses(3,.1,.3,12)
        native = _Chain(3,.1,masses)
        archived = _Chain(3,.1,masses)
        native.rates,native.coordinates = list(map(np.float64,rates)),list(map(np.float64,coordinates))
        archived.rates,archived.coordinates = rates,coordinates
        self.assertEqual(native.energy(.1,masses,12),archived.energy(.1,masses,12))
        self.assertEqual(native.energy(np.float64(.1),list(map(np.float64,masses)),12),
                         archived.energy(.1,masses,12))

    def test_invalid_cells_and_ensemble_state(self):
        from matterweave import Langevin
        from matterweave.checkpoint import save_checkpoint
        with self.assertRaisesRegex(ValueError,'tilted'):
            self.frames(self.settings(IsotropicNPT),initial=replace(system(),cell=Cell([12.]*3,(.2,0.,0.))))
        with self.assertRaisesRegex(ValueError,'periodic'):
            self.frames(self.settings(TriclinicNPT),initial=replace(system(),cell=Cell([12.]*3,periodic=(True,False,True))))
        with self.assertRaisesRegex(ValueError,'exclusive'):
            self.frames(self.settings(IsotropicNPT),thermostat=Langevin(.1,1.,91))
        frame = self.frames(self.settings(StressNPT),steps=1)[-1]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'restart.npz'
            save_checkpoint(path,frame)
            before = path.read_bytes()
            with self.assertRaises(ValueError): save_checkpoint(path,replace(frame,integration_virial_lower=None))
            self.assertEqual(path.read_bytes(),before)

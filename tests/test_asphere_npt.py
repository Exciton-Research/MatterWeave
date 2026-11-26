"""Mechanical work, complete rotor thermostatting and pressure continuation."""

from dataclasses import replace
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,GayBerne,State,evaluate
from matterweave.npt import AnisotropicNPT,IsotropicNPT,StressNPT,TriclinicNPT

try:
    import numpy as np
except ImportError:
    np = None


def state():
    return State([0,1],[1.,2.],[[1.,1.,1.],[3.8,1.6,1.4]],[[.1,0.,0.],[-.1,.03,.02]],
        Cell([16.]*3),types=[1,2],semiaxes=[(.5,.8,1.1),(.7,.6,.9)],
        quaternions=[(.9,.2,.3,.1),(.8,-.1,.2,.3)],angular_momenta=[(.1,.2,.3),(-.1,.3,.1)])


def model():
    return GayBerne([(1,1,.4,1.,6.),(2,2,.5,1.2,6.)],[(1,.8,1.2,.5),(2,1.1,.7,1.3)])


@skipUnless(np is not None,'NumPy is optional')
class EllipsoidPressure(TestCase):
    modes = IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT

    def frames(self,settings,dt=.002,steps=50,initial=None,**extra):
        from matterweave.array_md import periodic_md
        s = initial or state()
        if isinstance(settings,TriclinicNPT) and initial is None:
            s = replace(s,cell=Cell(s.cell.lengths,(.3,-.2,.1)))
        return list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
            semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
            potentials=[model()],npt=settings,dt=dt,steps=steps,pressure=True,**extra))

    def settings(self,mode,**extra):
        if mode is StressNPT:
            extra.setdefault('deviatoric',(.00001,-.00001,0.,.00002,-.00001,.00001))
        return mode(.1,.00002,.3,2.,**extra)

    def test_all_cell_modes_extended_energy_converges(self):
        for mode in self.modes:
            for chain in (1,3):
                for mtk in (False,True):
                    with self.subTest(mode=mode.__name__,chain=chain,mtk=mtk):
                        settings = self.settings(mode,tchain=chain,pchain=chain,mtk=mtk)
                        errors = []
                        for dt in (.004,.002):
                            frames = self.frames(settings,dt=dt,steps=round(.2/dt))
                            errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
                        self.assertLess(errors[0],2e-6)
                        self.assertLess(errors[1],.26*errors[0])

    def test_shear_work_is_the_lower_center_virial(self):
        s = state()
        result = evaluate(s,[model()],virial=True)
        self.assertGreater(max(abs(a-b) for a,b in zip(result.virial[3:],result.virial_lower)),1e-4)
        h = 1e-5
        for index,(a,b) in enumerate(((0,1),(0,2),(1,2))):
            energies = []
            for sign in (-1,1):
                x = np.array(s.positions)
                x[:,a] += sign*h*x[:,b]
                energies.append(evaluate(replace(s,positions=x),[model()]).energy)
            self.assertAlmostEqual(-(energies[1]-energies[0])/(2*h),result.virial_lower[index],delta=2e-11)
        from matterweave.fields import UniformField
        terms = [model(),UniformField(force=(.03,-.01,.02),virial_mode='position')]
        result = evaluate(s,terms,virial=True)
        x = np.array(s.positions)
        plus,minus = x.copy(),x.copy()
        plus[:,0] += h*x[:,1]
        minus[:,0] -= h*x[:,1]
        derivative = -(evaluate(replace(s,positions=plus),terms).energy-
                       evaluate(replace(s,positions=minus),terms).energy)/(2*h)
        self.assertAlmostEqual(derivative,result.virial_lower[0],delta=2e-11)

    def test_spin_is_thermalized_but_does_not_drive_center_pressure(self):
        from matterweave.asphere_npt import _EllipsoidNPT
        s = state()
        empty = evaluate(s,[],virial=True)
        for mode in self.modes:
            settings = self.settings(mode)
            integrator = _EllipsoidNPT(settings,s,.002)
            self.assertEqual(integrator.mechanics.dof,12)
            self.assertEqual(integrator.mechanics.particle_mass,12*.1*.3**2)
            _,piston,_ = integrator._split_rates()
            kick = integrator._kick(piston,np.array(s.velocities),np.array(s.masses)[:,None],empty,s.cell.lengths)
            spinning = replace(s,angular_momenta=np.array(s.angular_momenta)*4)
            other = _EllipsoidNPT(settings,spinning,.002)
            self.assertEqual(kick,other._kick(piston,np.array(s.velocities),np.array(s.masses)[:,None],empty,s.cell.lengths))
            rate,_ = integrator.mechanics._particle_bath(0.,2*s.kinetic_energy)
            spinrate,_ = other.mechanics._particle_bath(0.,2*spinning.kinetic_energy)
            self.assertNotEqual(rate,spinrate)

    def test_time_reversal_includes_rotors_and_cell(self):
        for mode in self.modes:
            for chain in (1,3):
                with self.subTest(mode=mode.__name__,chain=chain):
                    from matterweave.array_md import periodic_md
                    settings = self.settings(mode,tchain=chain,pchain=chain)
                    forward = self.frames(settings)
                    first,last = forward[0],forward[-1]
                    saved = json.loads(last.chain_state)
                    if chain == 3:
                        for name in ('particle','piston'):
                            saved[name]['rates'] = [-r for r in saved[name]['rates']]
                    backward = list(periodic_md(last.positions,-last.velocities,last.settings.cell,
                        masses=last.settings.masses,types=last.types,semiaxes=last.semiaxes,
                        quaternions=last.quaternions,angular_momenta=-last.angular_momenta,potentials=[model()],
                        npt=settings,dt=.002,steps=50,_npt_rates=[-r for r in last.npt_rates],
                        _chain_state=json.dumps(saved)))
                    end = backward[-1]
                    for name in ('positions','quaternions'):
                        np.testing.assert_allclose(getattr(end,name),getattr(first,name),rtol=0,atol=3e-13)
                    for name in ('velocities','angular_momenta'):
                        np.testing.assert_allclose(getattr(end,name),-getattr(first,name),rtol=0,atol=3e-13)
                    np.testing.assert_allclose(end.settings.cell.vectors,first.settings.cell.vectors,rtol=0,atol=4e-13)

    def test_exact_restart_including_ramps_and_reference_resets(self):
        from matterweave.checkpoint import restart,save_checkpoint
        for mode in self.modes:
            for ramp in (False,True):
                extra = dict(final_temperature=.13,final_pressure=.00003,ramp_steps=30) if ramp else {}
                if ramp and mode is StressNPT:
                    extra['reference_reset_steps'] = 7
                settings = self.settings(mode,tchain=3,pchain=3,tloop=2,ploop=2,**extra)
                frames = self.frames(settings,steps=30)
                with self.subTest(mode=mode.__name__,ramp=ramp),TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[13])
                    with np.load(path) as archive:
                        self.assertEqual(json.loads(archive['metadata'].item())['version'],22)
                    actual = list(restart(path,steps=17,pressure=True))
                    self.assertEqual(len(actual),18)
                    for a,b in zip(actual,frames[13:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        for name in ('npt_rates','chain_state','extended_energy','integration_virial_lower','pressure_tensor'):
                            self.assertEqual(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.settings.cell,b.settings.cell)
                    self.assertEqual(frames[-1].extended_energy is None,ramp)

    def test_malformed_archives_and_invalid_ensembles(self):
        from matterweave.checkpoint import restart,save_checkpoint
        frame = self.frames(self.settings(TriclinicNPT),steps=1)[-1]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'restart.npz'
            save_checkpoint(path,frame)
            with np.load(path) as archive:
                arrays = {k:archive[k] for k in archive.files}
            metadata = json.loads(arrays['metadata'].item())
            for mutation in ('downgrade','missing_lower','bad_lower','missing_cell','missing_chain','missing_npt'):
                with self.subTest(mutation=mutation):
                    edited = dict(arrays)
                    meta = dict(metadata)
                    if mutation == 'downgrade': meta['version'] = 21
                    if mutation == 'missing_lower': edited.pop('integration_virial_lower')
                    if mutation == 'bad_lower': edited['integration_virial_lower'] = np.array([0.,float('nan'),0.])
                    if mutation == 'missing_cell': meta['cell'] = None
                    if mutation == 'missing_chain': meta.pop('chain_state')
                    if mutation == 'missing_npt': meta.pop('npt')
                    edited['metadata'] = json.dumps(meta)
                    np.savez(path,**edited)
                    with self.assertRaises(ValueError): list(restart(path,steps=1))
            for bad in (replace(frame,integration_virial_lower=None),replace(frame,chain_state=None)):
                with self.assertRaises(ValueError): save_checkpoint(path,bad)
        with self.assertRaisesRegex(ValueError,'tilted'):
            self.frames(self.settings(IsotropicNPT),initial=replace(state(),cell=Cell([16.]*3,(.2,0.,0.))))
        with self.assertRaisesRegex(ValueError,'periodic'):
            self.frames(self.settings(TriclinicNPT),initial=replace(state(),cell=Cell([16.]*3,periodic=(True,False,True))))
        for value in (1,'yes',None):
            with self.assertRaisesRegex(ValueError,'mtk'): self.settings(IsotropicNPT,mtk=value)

    def test_cli_and_pressure_protocol_transitions(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.native import potential_spec
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = state()
        data = dict(version=1,positions=s.positions,velocities=s.velocities,box=s.cell.lengths,
            masses=s.masses,types=s.types,semiaxes=s.semiaxes,quaternions=s.quaternions,
            angular_momenta=s.angular_momenta,potentials=[potential_spec(model())],dt=.002,steps=30,
            npt=dict(mode='tri',temperature=.1,pressure=.00002,tdamp=.3,pdamp=2.,tchain=3,pchain=3))
        with TemporaryDirectory() as tmp:
            path,source,dump = Path(tmp)/'restart.npz',Path(tmp)/'run.json',Path(tmp)/'dump'
            source.write_text(json.dumps(data))
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args),'--pressure',
                    '--body-temperature','--extended-energy'],capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source,'--dump',dump)
            part = cli('--input',source,'--steps',13,'--checkpoint',path)
            rest = cli('--resume',path,'--steps',17)
            self.assertEqual(part+rest[1:],full)
            self.assertNotEqual(full[0]['volume'],full[-1]['volume'])
            self.assertIn('quatw quati quatj quatk angmomx',dump.read_text())
            npt = data.pop('npt')
            data.pop('steps')
            data['stages'] = [dict(name='heat',steps=8,nvt=dict(temperature=.1,tdamp=.3)),
                dict(name='pressure',steps=12,npt=npt),dict(name='release',steps=10)]
            source.write_text(json.dumps(data))
            staged = list(run_protocol(read_run(source),pressure=True))
            for split in (5,14,26):
                save_checkpoint(path,staged[split])
                remaining = 30-staged[split].step
                actual = list(restart(path,steps=remaining,pressure=True))
                self.assertEqual(len(actual),len(staged[split:]))
                for a,b in zip(actual,staged[split:]):
                    for field in ('positions','velocities','quaternions','angular_momenta'):
                        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.settings.cell,b.settings.cell)
                    self.assertEqual(a.npt_rates,b.npt_rates)
            # Original v21 snapshots predate the lower-virial array. Their
            # completed forces must remain exact, while shear work is recovered.
            first = self.frames(None,steps=2)[-1]
            save_checkpoint(path,first)
            with np.load(path) as archive:
                arrays = {key:archive[key] for key in archive.files if key != 'integration_virial_lower'}
            np.savez(path,**arrays)
            restored = next(restart(path,steps=0))
            np.testing.assert_array_equal(restored.forces,first.forces)
            np.testing.assert_array_equal(restored.integration_virial_lower,first.integration_virial_lower)

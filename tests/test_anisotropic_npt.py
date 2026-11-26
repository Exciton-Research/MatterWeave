"""Independent-axis NPT: conserved energy, reversibility and saved box dynamics."""

import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
from unittest import TestCase, skipUnless

from matterweave import AnisotropicNPT, Cell, LennardJones
from matterweave.npt import npt_from_spec
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None


class Settings(TestCase):
    def test_mode_and_ramp_validation(self):
        settings = npt_from_spec(dict(mode='aniso',temperature=1.,pressure=.1,tdamp=.2,pdamp=1.,
                                     final_temperature=2.,final_pressure=.3,ramp_steps=20))
        self.assertIsInstance(settings,AnisotropicNPT)
        self.assertEqual(settings.targets(10),(1.5,.2))
        for params in (dict(mode='unknown'),dict(mode='aniso',temperature=False),dict(mode='aniso',unknown=1)):
            base = dict(temperature=1.,pressure=.1,tdamp=.2,pdamp=1.)
            with self.assertRaises(ValueError):
                npt_from_spec(dict(base,**params))


@skipUnless(np is not None,'requires arrays extra')
class Ensemble(TestCase):
    def initial(self):
        return np.array([[.3,.4,.1],[2.,1.,1.]]),np.array([[.1,1.,.7],[-.4,.1,-1.]]),np.array([6.,7.,8.])

    def test_independent_lengths_exact_restart_and_ramps(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        x,v,box = self.initial()
        for settings in (AnisotropicNPT(1.,.03,.2,1.),
                         AnisotropicNPT(1.,.03,.2,1.,tchain=3,pchain=3,tloop=2,ploop=2),
                         AnisotropicNPT(1.,.03,.2,1.,final_temperature=.8,final_pressure=.05,ramp_steps=25)):
            frames = list(periodic_md(x,v,box,npt=settings,model=LennardJones(),dt=.002,steps=40,
                                      masses=[1.,2.],pressure=True))
            ratio = frames[-1].settings.box/box
            self.assertGreater(np.ptp(ratio),1e-4)
            self.assertFalse(frames[-1].settings.box.flags.writeable)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'aniso.npz'
                for step in (0,13,25,30):
                    save_checkpoint(path,frames[step])
                    with np.load(path,allow_pickle=False) as archive:
                        metadata = json.loads(archive['metadata'].item())
                        self.assertEqual(metadata['version'],16)
                        self.assertEqual(metadata['npt']['mode'],'aniso')
                    for actual,expected in zip(restart(path,steps=40-step,pressure=True),frames[step:]):
                        np.testing.assert_array_equal(actual.settings.box,expected.settings.box)
                        np.testing.assert_array_equal(actual.positions,expected.positions)
                        np.testing.assert_array_equal(actual.velocities,expected.velocities)
                        np.testing.assert_array_equal(actual.forces,expected.forces)
                        self.assertEqual(actual.npt_rates,expected.npt_rates)
                        self.assertEqual(actual.extended_energy,expected.extended_energy)
                        self.assertEqual(actual.settings.npt,settings)

    def test_ideal_gas_initial_box_acceleration(self):
        from matterweave.array_md import periodic_md
        x,v,box = self.initial()
        settings = AnisotropicNPT(1.,.001,.3,1.)
        diagonal = np.sum(np.array([1.,2.])[:,None]*v*v,axis=0)
        expected = (diagonal+diagonal.sum()/6-settings.pressure*np.prod(box))/(3*settings.pdamp**2)
        errors = []
        for dt in (.001,.0005):
            last = list(periodic_md(x,v,box,masses=[1.,2.],npt=settings,dt=dt,steps=1))[-1]
            measured = 2*np.log(last.settings.box/box)/dt**2
            errors.append(np.max(abs(measured-expected)))
        self.assertLess(errors[1],2e-6)
        self.assertLess(errors[1],errors[0]/3)

    def test_cli_extended_energy_restart(self):
        x,v,box = self.initial()
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'aniso.npz'
            source.write_text(json.dumps(dict(version=1,positions=x.tolist(),velocities=v.tolist(),
                box=box.tolist(),potentials=dict(lennard_jones={}),steps=15,
                npt=dict(mode='aniso',temperature=1.,pressure=.01,tdamp=.3,pdamp=1.))))
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args),
                    '--extended-energy','--pressure'],capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source)
            first = cli('--input',source,'--steps',7,'--checkpoint',path)
            rest = cli('--resume',path,'--steps',8)
            self.assertEqual(first+rest[1:],full)

    def test_energy_convergence_and_time_reversibility(self):
        from matterweave.array_md import periodic_md
        x,v,box = self.initial()
        for options in ({},dict(tchain=3,pchain=3,tloop=2,ploop=2)):
            settings = AnisotropicNPT(1.,.01,.3,1.,**options)
            drift = []
            for dt in (.002,.001):
                frames = list(periodic_md(x,v,box,npt=settings,dt=dt,steps=round(.2/dt),
                    model=LennardJones(cutoff_mode='force_shift'),masses=[1.,2.]))
                energies = [f.extended_energy for f in frames]
                drift.append(max(abs(e-energies[0]) for e in energies))
            self.assertLess(drift[1],drift[0]/3)
            last = frames[-1]
            state = json.loads(last.chain_state)
            if options:
                for group in ('particle','piston'):
                    state[group]['rates'] = [-r for r in state[group]['rates']]
            reverse = list(periodic_md(last.positions,-last.velocities,last.settings.box,npt=settings,
                dt=.001,steps=200,model=LennardJones(cutoff_mode='force_shift'),masses=[1.,2.],
                _npt_rates=[-r for r in last.npt_rates],_chain_state=json.dumps(state)))[-1]
            np.testing.assert_allclose(reverse.positions,x,rtol=0,atol=2e-13)
            np.testing.assert_allclose(reverse.velocities,-v,rtol=0,atol=2e-13)
            np.testing.assert_allclose(reverse.settings.box,box,rtol=0,atol=2e-13)

    def test_protocol_and_run_file(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        x,v,box = self.initial()
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'run.npz'
            source.write_text(json.dumps(dict(version=1,positions=x.tolist(),velocities=v.tolist(),
                box=box.tolist(),potentials=dict(lennard_jones={}),stages=[
                    dict(name='relax-box',steps=20,npt=dict(mode='aniso',temperature=1.,pressure=.01,tdamp=.3,pdamp=1.)),
                    dict(name='nve',steps=10)])))
            run = read_run(source)
            full = list(run_protocol(run))
            self.assertIsInstance(full[0].settings.npt,AnisotropicNPT)
            save_checkpoint(path,full[7])
            actual = list(restart(path,steps=23))
            self.assertEqual(len(actual),len(full[7:]))
            for a,b in zip(actual,full[7:]):
                np.testing.assert_array_equal(a.settings.box,b.settings.box)
                np.testing.assert_array_equal(a.positions,b.positions)

    def test_invalid_rates_and_general_cells(self):
        from matterweave.array_md import periodic_md
        x,v,box = self.initial()
        for rates in ([0.,0.,0.],[0.,0.,float('inf'),0.,0.],[0.,False,0.,0.,0.]):
            with self.assertRaisesRegex(ValueError,'five finite'):
                next(periodic_md(x,v,box,npt=AnisotropicNPT(1.,.01,.3,1.),_npt_rates=rates))
        with self.assertRaisesRegex(ValueError,'orthorhombic'):
            next(periodic_md(x,v,Cell(box,[.5,0.,0.]),npt=AnisotropicNPT(1.,.01,.3,1.)))

    def test_malformed_checkpoint_mode_rates_and_version(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        x,v,box = self.initial()
        frame = next(periodic_md(x,v,box,npt=AnisotropicNPT(1.,.01,.3,1.)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'invalid.npz'
            save_checkpoint(path,frame)
            with np.load(path,allow_pickle=False) as archive:
                original = {name:archive[name] for name in archive.files}
            metadata = json.loads(original['metadata'].item())
            for change in ('mode','rates','version'):
                values = json.loads(json.dumps(metadata))
                if change == 'mode':
                    values['npt']['mode'] = 'unknown'
                elif change == 'rates':
                    values['npt_rates'] = [0.,0.,0.]
                else:
                    values['version'] = 15
                np.savez(path,**dict(original,metadata=json.dumps(values)))
                with self.assertRaises(ValueError):
                    next(restart(path,steps=1))

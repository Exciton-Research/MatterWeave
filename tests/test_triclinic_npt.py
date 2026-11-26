"""Six-component cell dynamics: analytic limits, conservation and complete restart."""

import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,LennardJones,TriclinicNPT
from matterweave.npt import npt_from_spec

try:
    import numpy as np
except ImportError:
    np = None


class Settings(TestCase):
    def test_mode_ramp_and_validation(self):
        settings = npt_from_spec(dict(mode='tri',temperature=1.,pressure=.01,tdamp=.3,pdamp=1.,
                                      final_temperature=2.,final_pressure=.03,ramp_steps=20))
        self.assertIsInstance(settings,TriclinicNPT)
        self.assertEqual(settings.targets(10),(1.5,.02))
        for mode in ('bad',None,[],False):
            with self.assertRaises(ValueError):
                npt_from_spec(dict(mode=mode,temperature=1.,pressure=.01,tdamp=.3,pdamp=1.))


@skipUnless(np is not None,'requires arrays extra')
class Ensemble(TestCase):
    def initial(self):
        return (np.array([[.3,.4,.1],[2.,1.,1.]]),np.array([[.1,1.,.7],[-.4,.1,-1.]]),
                Cell([6.,7.,8.],[.5,-.3,.4]))

    def test_initial_shear_acceleration_ideal_gas(self):
        from matterweave.array_md import periodic_md
        x,v,cell = self.initial()
        mass,box = np.array([1.,2.]),np.array(cell.lengths)
        settings = TriclinicNPT(1.,.001,.3,1.)
        expected = np.array([(mass*v[:,a]*v[:,b]).sum()/3 for a,b in ((0,1),(0,2),(1,2))])
        errors = []
        for dt in (.001,.0005):
            last = list(periodic_md(x,v,box,masses=mass,npt=settings,dt=dt,steps=1))[-1]
            measured = 2*np.array(last.settings.cell.tilts)/(box[[1,2,2]]*dt**2)
            errors.append(np.max(abs(measured-expected)))
        self.assertLess(errors[1],2e-6)
        self.assertLess(errors[1],errors[0]/3)

    def test_shape_motion_exact_restart_and_ramps(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.core import State,evaluate
        x,v,cell = self.initial()
        model = LennardJones(cutoff_mode='force_shift')
        settings = TriclinicNPT(1.,.03,.2,1.)
        for options in ({},dict(tchain=3,pchain=3,tloop=2,ploop=2),
                        dict(final_temperature=.8,final_pressure=.05,ramp_steps=25)):
            npt = replace(settings,**options)
            frames = list(periodic_md(x,v,cell,npt=npt,model=model,dt=.002,steps=40,
                                      masses=[1.,2.],pressure=True))
            self.assertTrue(all(abs(a-b) > 1e-4 for a,b in zip(frames[-1].settings.cell.tilts,cell.tilts)))
            self.assertEqual(frames[0].settings.cell,cell)
            self.assertFalse(frames[-1].settings.box.flags.writeable)
            last = frames[-1]
            oracle = evaluate(State([0,1],[1.,2.],last.positions,last.velocities,last.settings.cell),[model],virial=True)
            np.testing.assert_array_equal(last.forces,oracle.forces)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'tri.npz'
                for step in (0,13,25,30):
                    save_checkpoint(path,frames[step])
                    with np.load(path,allow_pickle=False) as archive:
                        metadata = json.loads(archive['metadata'].item())
                        self.assertEqual(metadata['version'],19)
                        self.assertEqual(metadata['npt']['mode'],'tri')
                        self.assertNotIn('radii',archive.files)
                    actual = list(restart(path,steps=40-step,pressure=True))
                    self.assertEqual(len(actual),len(frames[step:]))
                    for a,b in zip(actual,frames[step:]):
                        for name in ('positions','velocities','forces'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.settings.cell,b.settings.cell)
                        self.assertEqual(a.npt_rates,b.npt_rates)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_energy_convergence_and_time_reversal(self):
        from matterweave.array_md import periodic_md
        x,v,cell = self.initial()
        for options in ({},dict(tchain=3,pchain=3,tloop=2,ploop=2)):
            settings = TriclinicNPT(1.,.01,.3,1.,**options)
            kwargs = dict(npt=settings,model=LennardJones(cutoff_mode='force_shift'),masses=[1.,2.])
            drift = []
            for dt in (.002,.001):
                frames = list(periodic_md(x,v,cell,dt=dt,steps=round(.2/dt),**kwargs))
                drift.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
            self.assertLess(drift[1],drift[0]/3)
            last = frames[-1]
            chain_state = json.loads(last.chain_state)
            if options:
                for group in ('particle','piston'):
                    chain_state[group]['rates'] = [-r for r in chain_state[group]['rates']]
            reverse = list(periodic_md(last.positions,-last.velocities,last.settings.cell,dt=.001,steps=200,
                _npt_rates=[-r for r in last.npt_rates],_chain_state=json.dumps(chain_state),**kwargs))[-1]
            np.testing.assert_allclose(reverse.positions,x,rtol=0,atol=2e-13)
            np.testing.assert_allclose(reverse.velocities,-v,rtol=0,atol=2e-13)
            np.testing.assert_allclose(reverse.settings.cell.vectors,cell.vectors,rtol=0,atol=2e-13)

    def test_protocol_cell_survives_stage_boundary_and_cli_restart(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        x,v,cell = self.initial()
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'tri.npz'
            data = dict(version=1,positions=x.tolist(),velocities=v.tolist(),box=cell.lengths,
                tilts=cell.tilts,potentials=dict(lennard_jones={}),stages=[
                    dict(name='relax',steps=20,npt=dict(mode='tri',temperature=1.,pressure=.01,tdamp=.3,pdamp=1.)),
                    dict(name='nve',steps=10)])
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source)))
            self.assertEqual(frames[20].settings.cell,frames[21].settings.cell)
            self.assertNotEqual(frames[21].settings.cell,cell)
            for index in (7,21):
                save_checkpoint(path,frames[index])
                actual = list(restart(path,steps=30-frames[index].step))
                self.assertEqual(len(actual),len(frames[index:]))
                for a,b in zip(actual,frames[index:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    self.assertEqual(a.settings.cell,b.settings.cell)
            data.pop('stages')
            data.update(steps=15,npt=dict(mode='tri',temperature=1.,pressure=.01,tdamp=.3,pdamp=1.))
            source.write_text(json.dumps(data))
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args),'--extended-energy','--pressure'],
                                        capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source)
            first = cli('--input',source,'--steps',7,'--checkpoint',path)
            rest = cli('--resume',path,'--steps',8)
            self.assertEqual(first+rest[1:],full)

    def test_invalid_rates_cell_and_contracting_cutoff(self):
        from matterweave.array_md import periodic_md
        x,v,cell = self.initial()
        settings = TriclinicNPT(1.,.01,.3,1.)
        for rates in ([0.]*5,[0.,False,0.,0.,0.,0.,0.,0.],[0.]*7+[float('inf')]):
            with self.assertRaisesRegex(ValueError,'eight finite'):
                next(periodic_md(x,v,cell,npt=settings,_npt_rates=rates))
        with self.assertRaisesRegex(ValueError,'fully periodic'):
            next(periodic_md(x,v,Cell(cell.lengths,cell.tilts,(True,False,True)),npt=settings))
        with self.assertRaisesRegex(ValueError,'twice'):
            list(periodic_md(x,v,Cell([6.,6.,6.]),model=LennardJones(),npt=settings,
                 _npt_rates=[0.,0.,0.,0.,500.,0.,0.,0.],steps=1))

    def test_malformed_checkpoint_version_and_shape(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        x,v,cell = self.initial()
        frame = next(periodic_md(x,v,cell,npt=TriclinicNPT(1.,.01,.3,1.)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad.npz'
            save_checkpoint(path,frame)
            with np.load(path,allow_pickle=False) as archive:
                original = {name:archive[name] for name in archive.files}
            metadata = json.loads(original['metadata'].item())
            for change in ('version','rates','cell','missing_cell','lengths'):
                values = json.loads(json.dumps(metadata))
                if change == 'version':
                    values['version'] = 16
                elif change == 'rates':
                    values['npt_rates'] = [0.]*5
                elif change == 'cell':
                    values['cell']['tilts'][0] = float('nan')
                elif change == 'missing_cell':
                    values['cell'] = None
                else:
                    values['cell']['lengths'][0] += 1.
                np.savez(path,**dict(original,metadata=json.dumps(values)))
                with self.assertRaises(ValueError):
                    next(restart(path,steps=1))

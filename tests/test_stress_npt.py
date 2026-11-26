"""Nonhydrostatic stress: strain work, conserved dynamics and reference-cell restart."""

from dataclasses import replace
import json
import csv
import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,LennardJones,StressNPT,TriclinicNPT
from matterweave.npt import npt_from_spec

try:
    import numpy as np
except ImportError:
    np = None


DEV = (.002,-.001,-.001,.001,-.002,.0005)


class Settings(TestCase):
    def test_trace_finiteness_and_mode(self):
        settings = npt_from_spec(dict(mode='stress',temperature=1.,pressure=.01,tdamp=.3,pdamp=1.,deviatoric=DEV))
        self.assertIsInstance(settings,StressNPT)
        self.assertEqual(settings.deviatoric,DEV)
        for values in (None,[0.]*5,[1.,0.,0.,0.,0.,0.],[0.,0.,0.,True,0.,0.],[0.,0.,0.,float('inf'),0.,0.]):
            with self.assertRaises(ValueError):
                StressNPT(1.,.01,.3,1.,deviatoric=values)
        for value in (-1,False,2.5):
            with self.assertRaises(ValueError):
                StressNPT(1.,.01,.3,1.,reference_reset_steps=value)


@skipUnless(np is not None,'requires arrays extra')
class Ensemble(TestCase):
    def initial(self):
        return (np.array([[.3,.4,.1],[2.,1.,1.]]),np.array([[.1,1.,.7],[-.4,.1,-1.]]),
                Cell([6.,7.,8.],[.5,-.3,.4]))

    def test_reference_work_and_six_strain_derivatives(self):
        from matterweave.npt import _StressIntegrator
        _,_,reference = self.initial()
        settings = StressNPT(1.,.01,.3,1.,deviatoric=DEV)
        ensemble = _StressIntegrator(settings,2,.001,None,cell=reference)
        h0 = np.array(reference.vectors).T
        target = np.array([[DEV[0],DEV[3],DEV[4]],[DEV[3],DEV[1],DEV[5]],[DEV[4],DEV[5],DEV[2]]])
        np.testing.assert_allclose(ensemble._strain_force(),reference.volume*target,rtol=0,atol=5e-16)
        ensemble.cell = Cell([6.3,6.4,8.4],[1.1,.2,-.3])
        h = np.array(ensemble.cell.vectors).T
        def energy(matrix):
            deformation = matrix @ np.linalg.inv(h0)
            return .5*reference.volume*float(np.trace(target @ deformation.T @ deformation))
        self.assertAlmostEqual(.5*ensemble._strain_force().trace(),energy(h),places=14)
        external = ensemble._strain_force()
        for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)):
            strain = np.zeros((3,3))
            strain[a,b] = 1e-6
            derivative = (energy((np.eye(3)+strain) @ h)-energy((np.eye(3)-strain) @ h))/2e-6
            self.assertAlmostEqual(external[a,b],derivative,delta=2e-9)

    def test_zero_deviatoric_agrees_with_triclinic_npt(self):
        from matterweave.array_md import periodic_md
        x,v,cell = self.initial()
        kwargs = dict(masses=[1.,2.],model=LennardJones(cutoff_mode='force_shift'),steps=30)
        base = list(periodic_md(x,v,cell,npt=TriclinicNPT(1.,.01,.3,1.),**kwargs))
        stress = list(periodic_md(x,v,cell,npt=StressNPT(1.,.01,.3,1.),**kwargs))
        for a,b in zip(base,stress):
            np.testing.assert_array_equal(a.positions,b.positions)
            np.testing.assert_array_equal(a.velocities,b.velocities)
            self.assertEqual(a.settings.cell,b.settings.cell)
            self.assertEqual(a.extended_energy,b.extended_energy)

    def test_reference_reset_and_protocol_stage_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        x,v,cell = self.initial()
        settings = StressNPT(1.,.01,.3,1.,deviatoric=DEV,reference_reset_steps=7)
        frames = list(periodic_md(x,v,cell,npt=settings,steps=25))
        for step in (7,13,14):
            saved = json.loads(frames[step].chain_state)['reference_cell']
            expected = frames[6 if step < 14 else 13].settings.cell
            self.assertEqual(saved['lengths'],list(expected.lengths))
            self.assertEqual(saved['tilts'],list(expected.tilts))
        self.assertTrue(all(frame.extended_energy is None for frame in frames))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'stress.npz'
            for step in (6,7,14):
                save_checkpoint(path,frames[step])
                for a,b in zip(restart(path,steps=25-step),frames[step:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    self.assertEqual(a.settings.cell,b.settings.cell)
                    self.assertEqual(a.chain_state,b.chain_state)
            source = Path(tmp)/'stages.json'
            source.write_text(json.dumps(dict(version=1,positions=x.tolist(),velocities=v.tolist(),
                box=cell.lengths,tilts=cell.tilts,potentials=dict(lennard_jones={}),stages=[
                    dict(name='stress',steps=20,npt=dict(mode='stress',temperature=1.,pressure=.01,
                        tdamp=.3,pdamp=1.,deviatoric=DEV,reference_reset_steps=7)),
                    dict(name='nve',steps=10)])))
            full = list(run_protocol(read_run(source)))
            save_checkpoint(path,full[6])
            actual = list(restart(path,steps=24))
            self.assertEqual(len(actual),len(full[6:]))
            for a,b in zip(actual,full[6:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                self.assertEqual(a.settings.cell,b.settings.cell)

    def test_ideal_gas_initial_tensor_acceleration(self):
        from matterweave.array_md import periodic_md
        x,v,cell = self.initial()
        settings = StressNPT(1.,.001,.3,1.,deviatoric=DEV)
        kinetic = v.T @ (np.array([1.,2.])[:,None]*v)
        target = np.array([[DEV[0]+.001,DEV[3],DEV[4]],
                           [DEV[3],DEV[1]+.001,DEV[5]],[DEV[4],DEV[5],DEV[2]+.001]])
        drive = kinetic-cell.volume*target+np.eye(3)*np.trace(kinetic)/6
        expected = np.triu(drive)/3
        inverse = np.linalg.inv(np.array(cell.vectors).T)
        errors = []
        for dt in (.001,.0005):
            last = list(periodic_md(x,v,cell,masses=[1.,2.],npt=settings,dt=dt,steps=1))[-1]
            measured = 2*(np.array(last.settings.cell.vectors).T @ inverse-np.eye(3))/dt**2
            errors.append(np.max(abs(measured-expected)))
        self.assertLess(errors[1],2e-6)
        self.assertLess(errors[1],errors[0]/3)

    def test_energy_convergence_reversal_and_exact_reference_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        x,v,cell = self.initial()
        for options in ({},dict(tchain=3,pchain=3,tloop=2,ploop=2),
                        dict(final_temperature=.8,final_pressure=.02,ramp_steps=100)):
            settings = StressNPT(1.,.01,.3,1.,deviatoric=DEV,**options)
            kwargs = dict(npt=settings,masses=[1.,2.],model=LennardJones(cutoff_mode='force_shift'))
            errors = []
            for dt in (.002,.001):
                frames = list(periodic_md(x,v,cell,dt=dt,steps=round(.2/dt),**kwargs))
                if not settings.ramp_steps:
                    errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
            if errors:
                self.assertLess(errors[1],errors[0]/3)
                last = frames[-1]
                chain = json.loads(last.chain_state)
                if options:
                    for group in ('particle','piston'):
                        chain[group]['rates'] = [-r for r in chain[group]['rates']]
                reverse = list(periodic_md(last.positions,-last.velocities,last.settings.cell,dt=.001,steps=200,
                    _npt_rates=[-r for r in last.npt_rates],_chain_state=json.dumps(chain),**kwargs))[-1]
                np.testing.assert_allclose(reverse.positions,x,rtol=0,atol=2e-13)
                np.testing.assert_allclose(reverse.velocities,-v,rtol=0,atol=2e-13)
                np.testing.assert_allclose(reverse.settings.cell.vectors,cell.vectors,rtol=0,atol=2e-13)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'stress.npz'
                for offset in (0,37,100,150):
                    save_checkpoint(path,frames[offset])
                    with np.load(path,allow_pickle=False) as archive:
                        metadata = json.loads(archive['metadata'].item())
                        self.assertEqual(metadata['version'],20)
                        self.assertEqual(metadata['npt']['mode'],'stress')
                        self.assertEqual(metadata['chain_state']['reference_cell']['tilts'],list(cell.tilts))
                    actual = list(restart(path,steps=200-offset))
                    self.assertEqual(len(actual),len(frames[offset:]))
                    for a,b in zip(actual,frames[offset:]):
                        np.testing.assert_array_equal(a.positions,b.positions)
                        np.testing.assert_array_equal(a.velocities,b.velocities)
                        self.assertEqual(a.settings.cell,b.settings.cell)
                        self.assertEqual(a.npt_rates,b.npt_rates)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_bad_saved_reference_rejected_before_replacing_checkpoint(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        x,v,cell = self.initial()
        frame = next(periodic_md(x,v,cell,npt=StressNPT(1.,.01,.3,1.,deviatoric=DEV)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'stress.npz'
            save_checkpoint(path,frame)
            content = path.read_bytes()
            for invalid in (None,json.dumps({}),frame.chain_state.replace('reference_cell','lost_cell')):
                with self.assertRaises(ValueError):
                    save_checkpoint(path,replace(frame,chain_state=invalid))
                self.assertEqual(path.read_bytes(),content)
            with np.load(path,allow_pickle=False) as archive:
                original = {name:archive[name] for name in archive.files}
            metadata = json.loads(original['metadata'].item())
            for invalid in ('version','reference','nonperiodic'):
                values = json.loads(json.dumps(metadata))
                if invalid == 'version':
                    values['version'] = 19
                elif invalid == 'reference':
                    values['chain_state'].pop('reference_cell')
                else:
                    values['chain_state']['reference_cell']['periodic'][2] = False
                np.savez(path,**dict(original,metadata=json.dumps(values)))
                with self.assertRaises(ValueError):
                    next(restart(path,steps=1))

    def test_cli_extended_energy_and_checkpoint_continuation(self):
        x,v,cell = self.initial()
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'stress.npz'
            source.write_text(json.dumps(dict(version=1,positions=x.tolist(),velocities=v.tolist(),
                box=cell.lengths,tilts=cell.tilts,masses=[1.,2.],potentials=dict(lennard_jones={}),
                steps=20,npt=dict(mode='stress',temperature=1.,pressure=.01,tdamp=.3,pdamp=1.,deviatoric=DEV))))
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args),'--pressure','--extended-energy'],
                                        capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source)
            first = cli('--input',source,'--steps',8,'--checkpoint',path)
            rest = cli('--resume',path,'--steps',12)
            self.assertEqual(first+rest[1:],full)

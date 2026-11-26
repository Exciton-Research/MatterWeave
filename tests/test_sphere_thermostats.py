"""Finite-sphere heat baths, conservative energy and history continuation."""

from dataclasses import replace
import csv
import io
import json
from math import log
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,GranularContact,Langevin,LennardJones,NoseHoover,State,velocity_verlet

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State([17,5],[1.,2.],[[1.,1.,1.],[2.4,1.1,1.2]],[[.1,.02,0.],[-.1,.03,.02]],
        Cell([12.]*3),radii=[.5,.7],angular_velocities=[(.1,.2,.3),(-.1,.3,.1)])


class SphereLangevin(TestCase):
    def test_cold_drag_selection_and_translational_default(self):
        s = system()
        bath = Langevin(0.,.2,91,omega=True,particles=[5])
        dt = .001
        h = dt*(10/3)/bath.damp
        for state,result in velocity_verlet(s,[],dt,30,thermostat=bath):
            self.assertEqual(state.angular_velocities[0],s.angular_velocities[0])
            n = state.step
            if n:
                for start,actual,tau in zip(s.angular_velocities[1],state.angular_velocities[1],result.torques[1]):
                    middle = start*(1-h/2)*(1-h)**(n-1)
                    self.assertAlmostEqual(actual,(1-h/2)*middle,delta=2e-15)
                    self.assertAlmostEqual(tau,-(10/3)/bath.damp*s.moments_of_inertia[1]*middle,delta=3e-15)
        for state,result in velocity_verlet(s,[],dt,5,thermostat=replace(bath,omega=False)):
            self.assertEqual(state.angular_velocities,s.angular_velocities)
            self.assertEqual(result.torques,((0.,0.,0.),)*2)

    def test_noise_scaling_independence_and_invalid_representations(self):
        s = replace(system(),velocities=[(0.,0.,0.)]*2,angular_velocities=[(0.,0.,0.)]*2)
        bath = Langevin(.5,.2,91,omega=True)
        def initial(state=s,bath=bath):
            return next(velocity_verlet(state,[],.001,0,thermostat=bath))[1]
        original = initial()
        self.assertEqual(original,initial())
        self.assertNotEqual(original.torques,initial(bath=replace(bath,seed=92)).torques)
        self.assertEqual(original.forces,initial(bath=replace(bath,omega=False)).forces)
        self.assertEqual(original.torques,initial(bath=replace(bath,zero=True)).torques)
        hot = initial(bath=replace(bath,temperature=2.))
        heavy = initial(replace(s,masses=[4.,8.]))
        for t,h,m in zip(original.torques,hot.torques,heavy.torques):
            for a,b,c in zip(t,h,m):
                self.assertAlmostEqual(2*a,b,delta=2e-14)
                self.assertAlmostEqual(2*a,c,delta=2e-14)
        for omega in (1,'yes',None):
            with self.assertRaises(ValueError): replace(bath,omega=omega)
        with self.assertRaises(ValueError): replace(bath,angmom=1.)
        point = State([0],[1.],[[0.,0.,0.]],[[0.,0.,0.]])
        with self.assertRaisesRegex(ValueError,'sphere'):
            next(velocity_verlet(point,[],.001,0,thermostat=bath))


@skipUnless(np is not None,'requires optional NumPy')
class SphereEnsembles(TestCase):
    def frames(self,initial=None,steps=40,dt=.002,**extra):
        from matterweave.array_md import periodic_md
        s = initial or system()
        extra.setdefault('model',LennardJones(.2,1.,4.))
        return list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,
            angular_velocities=s.angular_velocities,dt=dt,steps=steps,pressure=True,**extra))

    def test_six_degree_thermostat_extended_energy_and_reversal(self):
        from matterweave.array_md import periodic_md
        from matterweave.nhchains import _NVTIntegrator
        for chain in (1,3):
            settings = NoseHoover(.1,.3,tchain=chain,tloop=2)
            errors = []
            for dt in (.004,.002):
                frames = self.frames(nvt=settings,dt=dt,steps=round(.2/dt))
                errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
            self.assertLess(errors[1],.27*errors[0])
            first,last = frames[0],frames[-1]
            saved = json.loads(last.chain_state)
            saved['particle']['rates'] = [-v for v in saved['particle']['rates']]
            backward = list(periodic_md(last.positions,-last.velocities,last.settings.box,
                masses=last.settings.masses,radii=last.radii,angular_velocities=-last.angular_velocities,
                model=last.settings.model,nvt=settings,dt=.002,steps=100,_chain_state=json.dumps(saved)))
            np.testing.assert_allclose(backward[-1].positions,first.positions,rtol=0,atol=2e-13)
            np.testing.assert_allclose(backward[-1].angular_velocities,-first.angular_velocities,rtol=0,atol=2e-13)
            integrator = _NVTIntegrator(settings,2,.002,dof=12)
            self.assertAlmostEqual(integrator.masses(0)[0],12*.1*.3**2,delta=3e-17)

    def test_noise_covariance(self):
        n = 30000
        s = State(range(n),[2.]*n,[[0.,0.,0.]]*n,[[0.,0.,0.]]*n,
                  radii=[.7]*n,angular_velocities=[(0.,0.,0.)]*n)
        bath = Langevin(.5,.2,91,omega=True)
        torques = np.array(bath._torques(s,[(0.,0.,0.)]*n,.001,range(n)))
        variance = 2*bath.temperature*(10/3)/bath.damp*s.moments_of_inertia[0]/.001
        np.testing.assert_allclose(torques.T@torques/n/variance,np.eye(3),rtol=0,atol=.015)

    def test_initial_thermostat_acceleration_includes_spin(self):
        initial = State([0],[2.],[[1.,1.,1.]],[[.1,0.,0.]],Cell([12.]*3),
                        radii=[.5],angular_velocities=[(0.,0.,.3)])
        temperature,damp = .1,.3
        expected = (2*initial.kinetic_energy-6*temperature)/(6*temperature*damp**2)
        errors = []
        for dt in (.0004,.0002):
            last = self.frames(initial=initial,model=None,nvt=NoseHoover(temperature,damp,tchain=1),steps=1,dt=dt)[-1]
            ratio = last.angular_velocities[0,2]/.3
            self.assertAlmostEqual(ratio,last.velocities[0,0]/.1,delta=2e-15)
            errors.append(abs(2*log(ratio)/dt**2+expected))
        self.assertLess(errors[1],.3*errors[0])

    def test_exact_restart_with_chains_ramps_and_contact_memory(self):
        from matterweave.checkpoint import restart,save_checkpoint
        contacts = GranularContact(100.,normal_damping=1.,tangential_damping=2.,friction=.5,history=True)
        initial = replace(system(),positions=[[1.,1.,1.],[2.05,1.1,1.1]])
        controls = [dict(nvt=NoseHoover(.1,.3,tchain=3,tloop=2)),
            dict(nvt=NoseHoover(.1,.3,tchain=3,tloop=2,final_temperature=.2,ramp_steps=30)),
            dict(thermostat=Langevin(.1,.2,91,omega=True,particles=[1],zero=True,
                                    final_temperature=.2,ramp_steps=30))]
        for contact in (False,True):
            for control in controls:
                frames = self.frames(initial=initial if contact else None,**control,
                    **dict(model=None,potentials=[contacts]) if contact else {})
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'state.npz'
                    save_checkpoint(path,frames[13])
                    with np.load(path) as archive:
                        self.assertEqual(json.loads(archive['metadata'].item())['version'],24)
                    actual = list(restart(path,steps=27,pressure=True))
                    self.assertEqual(len(actual),len(frames[13:]))
                    for a,b in zip(actual,frames[13:]):
                        for field in ('positions','velocities','forces','angular_velocities','torques'):
                            np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        for field in ('contact_history','chain_state','extended_energy','pressure_tensor'):
                            self.assertEqual(getattr(a,field),getattr(b,field))
                    if contact:
                        self.assertTrue(any(f.contact_history for f in frames))
                        self.assertTrue(all(f.extended_energy is None for f in frames))

    def test_cli_protocol_and_malformed_checkpoint(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = system()
        nvt = dict(temperature=.1,tdamp=.3,tchain=3,tloop=2)
        bath = dict(style='langevin',temperature=.1,damp=.2,seed=91,omega=True)
        data = dict(version=1,positions=s.positions,velocities=s.velocities,box=s.cell.lengths,
            masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials={},
            dt=.002,steps=30,nvt=nvt)
        with TemporaryDirectory() as tmp:
            path,source = Path(tmp)/'state.npz',Path(tmp)/'run.json'
            source.write_text(json.dumps(data))
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args),'--backend','numpy',
                    '--body-temperature','--pressure'],capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source,'--extended-energy')
            part = cli('--input',source,'--steps',11,'--checkpoint',path,'--extended-energy')
            rest = cli('--resume',path,'--steps',19,'--extended-energy')
            self.assertEqual(part+rest[1:],full)
            with np.load(path) as archive:
                arrays = {key:archive[key] for key in archive.files}
            for mutation in ('downgrade','missing_chain','missing_history','missing_control','bad_kind'):
                metadata = json.loads(arrays['metadata'].item())
                if mutation == 'downgrade': metadata['version'] = 18
                if mutation == 'missing_chain': metadata.pop('chain_state')
                if mutation == 'missing_history': metadata.pop('contact_history')
                if mutation == 'missing_control': metadata.pop('nvt')
                if mutation == 'bad_kind': metadata['particle_kind'] = 'ellipsoid'
                np.savez(path,**dict(arrays,metadata=json.dumps(metadata)))
                with self.assertRaises(ValueError): list(restart(path,steps=1))
            data.pop('steps')
            data.pop('nvt')
            data['stages'] = [dict(name='thermalize',steps=10,nvt=nvt),dict(name='bath',steps=10,thermostat=bath),
                              dict(name='production',steps=10)]
            source.write_text(json.dumps(data))
            staged = list(run_protocol(read_run(source),pressure=True))
            for split in (7,16,27):
                save_checkpoint(path,staged[split])
                resumed = list(restart(path,steps=30-staged[split].step,pressure=True))
                self.assertEqual(len(resumed),len(staged[split:]))
                for a,b in zip(resumed,staged[split:]):
                    for field in ('positions','velocities','forces','angular_velocities','torques'):
                        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))

    def test_incompatible_baths(self):
        from matterweave.array_md import periodic_md
        s = system()
        args = s.positions,s.velocities,s.cell
        for extra in (dict(thermostat=Langevin(1.,1.,1,angmom=1.)),
                      dict(nvt=NoseHoover(1.,1.),thermostat=Langevin(1.,1.,1,omega=True))):
            with self.assertRaises(ValueError): list(periodic_md(*args,radii=s.radii,**extra))
        with self.assertRaises(ValueError):
            list(periodic_md(*args,thermostat=Langevin(1.,1.,1,omega=True)))

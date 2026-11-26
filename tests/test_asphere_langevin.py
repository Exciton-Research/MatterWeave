"""Rigid-body Langevin dissipation, fluctuation covariance and continuation."""

from dataclasses import replace
import csv
import io
import json
from math import exp,sqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,Langevin,State,velocity_verlet
from matterweave.rotation import multiply,quaternion,to_body,to_space

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State([17,5],[1.,2.],[[1.,1.,1.],[3.8,1.6,1.4]],[[.1,.02,0.],[-.1,.03,.02]],
        Cell([16.]*3),semiaxes=[(.5,.8,1.1),(.7,.6,.9)],
        quaternions=[(.9,.2,.3,.1),(.8,-.1,.2,.3)],angular_momenta=[(.1,.2,.3),(-.1,.3,.1)])


class RotationalBath(TestCase):
    def test_cold_drag_and_group_selection_closed_form(self):
        s = system()
        bath = Langevin(0.,.1,91,angmom=2.,particles=[5])
        dt,steps = .001,20
        frames = list(velocity_verlet(s,[],dt,steps,thermostat=bath))
        h = dt*bath.angmom/bath.damp
        for current,result in frames:
            n = current.step
            self.assertEqual(current.angular_momenta[0],s.angular_momenta[0])
            if n:
                for start,actual,torque in zip(s.angular_momenta[1],current.angular_momenta[1],result.torques[1]):
                    middle = start*(1-h/2)*(1-h)**(n-1)
                    self.assertAlmostEqual(actual,(1-h/2)*middle,delta=2e-15)
                    self.assertAlmostEqual(torque,-bath.angmom/bath.damp*middle,delta=2e-14)
        # The physical exponential is approached with timestep refinement.
        errors = []
        for dt in (.002,.001):
            last,_ = list(velocity_verlet(s,[],dt,round(.1/dt),thermostat=bath))[-1]
            errors.append(abs(last.angular_momenta[1][0]-s.angular_momenta[1][0]*exp(-2.)))
        self.assertLess(errors[1],.51*errors[0])

    def test_lab_frame_covariance_independent_streams_and_ramps(self):
        s = system()
        bath = Langevin(.7,.2,72,angmom=1.3,zero=True)
        def first(state=s,thermostat=bath):
            return next(velocity_verlet(state,[],.002,0,thermostat=thermostat))[1]
        result = first()
        self.assertEqual(first(),result)
        self.assertEqual(result.forces,first(thermostat=replace(bath,angmom=None)).forces)
        self.assertNotEqual(first(thermostat=replace(bath,seed=73)).torques,result.torques)
        turn = quaternion((.4,-.1,.7,.2))
        rotated = replace(s,positions=[to_space(turn,x) for x in s.positions],
            velocities=[to_space(turn,v) for v in s.velocities],
            angular_momenta=[to_space(turn,l) for l in s.angular_momenta],
            quaternions=[multiply(turn,q) for q in s.quaternions])
        changed = first(rotated)
        for expected,actual in zip((to_space(turn,t) for t in result.torques),changed.torques):
            for a,b in zip(expected,actual): self.assertAlmostEqual(a,b,delta=2e-13)
        # Zero removes net random translation, without projecting spin noise.
        plain = first(thermostat=replace(bath,zero=False))
        self.assertEqual(plain.torques,result.torques)
        for axis in range(3):
            self.assertAlmostEqual(sum(result.forces[i][axis]+s.masses[i]/bath.damp*s.velocities[i][axis]
                                       for i in range(2)),0.,delta=2e-13)
        ramp = replace(bath,temperature=0.,final_temperature=2.8,ramp_steps=4)
        cold,warm = first(thermostat=ramp),first(replace(s,step=1),ramp)
        self.assertEqual(warm.torques,first(replace(s,step=1)).torques)
        for t,l in zip(cold.torques,s.angular_momenta):
            for a,b in zip(t,l): self.assertAlmostEqual(a,-bath.angmom/bath.damp*b,delta=2e-15)

    def test_invalid_factors_and_geometry(self):
        for factor in (0.,-1.,True,float('nan'),'1'):
            with self.assertRaises(ValueError): Langevin(1.,.1,1,angmom=factor)
        point = State([0],[1.],[[0.,0.,0.]],[[0.,0.,0.]])
        with self.assertRaisesRegex(ValueError,'ellipsoid'):
            next(velocity_verlet(point,[],.001,0,thermostat=Langevin(1.,.1,1,angmom=1.)))
        s = system()
        for current,_ in velocity_verlet(s,[],.001,20,thermostat=Langevin(.1,.2,72)):
            self.assertEqual(current.angular_momenta,s.angular_momenta)


@skipUnless(np is not None,'requires optional NumPy')
class ArrayBath(TestCase):
    def frames(self,bath,steps=30):
        from matterweave.array_md import periodic_md
        from matterweave import GayBerne
        s = replace(system(),ids=(0,1))
        pair = GayBerne([(1,1,.4,1.,6.)],[(1,.8,1.2,.5)])
        # Per-type shapes must agree for Gay-Berne.
        s = replace(s,semiaxes=[s.semiaxes[0]]*2)
        return list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,semiaxes=s.semiaxes,
            quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=[pair],
            thermostat=bath,steps=steps,dt=.001,pressure=True)),s,pair

    def test_body_noise_covariance_and_fluctuation_dissipation(self):
        n = 30000
        s = State(range(n),[2.]*n,[[0.,0.,0.]]*n,[[0.,0.,0.]]*n,
            semiaxes=[(.5,.8,1.1)]*n,quaternions=[(.9,.2,.3,.1)]*n)
        bath = Langevin(.7,.2,72,angmom=1.3)
        torques = bath._torques(s,[(0.,0.,0.)]*n,.002,range(n))
        inertia = s.principal_moments_of_inertia[0]
        body = np.array([to_body(q,t) for q,t in zip(s.quaternions,torques)])
        expected = np.array(inertia)*2*bath.temperature*bath.angmom/bath.damp/.002
        covariance = body.T@body/n
        normalized = covariance/np.sqrt(expected[:,None]*expected[None,:])
        np.testing.assert_allclose(normalized,np.eye(3),rtol=0,atol=.015)
        # Drag removes gamma*sum(L_a^2/I_a); this exact power balances the
        # covariance's 3*gamma*T Ito injection at rotational equipartition.
        momentum = to_space(s.quaternions[0],tuple(sqrt(i*bath.temperature) for i in inertia))
        s = replace(s,angular_momenta=[momentum]*n)
        torque = replace(bath,temperature=0.)._torques(s,[(0.,0.,0.)]*n,.002,[0])[0]
        power = sum(t*w for t,w in zip(torque,s.spin_angular_velocities[0]))
        self.assertAlmostEqual(power,-3*bath.angmom*bath.temperature/bath.damp,delta=2e-14)

    def test_scalar_array_exact_restart_and_bad_archives(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        bath = Langevin(.1,.2,72,angmom=1.3,final_temperature=.2,ramp_steps=20,particles=[1],zero=True)
        frames,s,pair = self.frames(bath)
        direct = list(velocity_verlet(s,[pair],.001,30,thermostat=bath,virial=True))
        for frame,(expected,result) in zip(frames,direct):
            for a,b in ((frame.positions,expected.positions),(frame.quaternions,expected.quaternions),
                        (frame.angular_momenta,expected.angular_momenta),(frame.torques,result.torques)):
                np.testing.assert_array_equal(a,b)
            self.assertIsNone(frame.extended_energy)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'state.npz'
            save_checkpoint(path,frames[11])
            with np.load(path) as archive:
                arrays = {key:archive[key] for key in archive.files}
            meta = json.loads(arrays['metadata'].item())
            self.assertEqual(meta['version'],23)
            for a,b in zip(restart(path,steps=19,pressure=True),frames[11:]):
                for field in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                    np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                self.assertEqual(a.settings.thermostat,b.settings.thermostat)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)
            for mutation in ('downgrade','missing_bath','invalid_factor','conflicting_npt'):
                bad = json.loads(json.dumps(meta))
                if mutation == 'downgrade': bad['version'] = 21
                if mutation == 'missing_bath': bad.pop('langevin')
                if mutation == 'invalid_factor': bad['langevin']['angmom'] = -1
                if mutation == 'conflicting_npt': bad['npt'] = dict(temperature=1.,pressure=1.,tdamp=1.,pdamp=1.)
                np.savez(path,**dict(arrays,metadata=json.dumps(bad)))
                with self.assertRaises(ValueError): list(restart(path,steps=1))
        for control in ('npt','nvt'):
            from matterweave import IsotropicNPT,NoseHoover
            with self.assertRaisesRegex(ValueError,'exclusive'):
                list(periodic_md(s.positions,s.velocities,s.cell,semiaxes=s.semiaxes,thermostat=bath,
                    **{control:IsotropicNPT(1.,1.,1.,1.) if control == 'npt' else NoseHoover(1.,1.)}))

    def test_cli_and_bath_protocol_boundaries(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = system()
        bath = dict(style='langevin',temperature=.1,damp=.2,seed=72,angmom=1.3)
        data = dict(version=1,positions=s.positions,velocities=s.velocities,box=s.cell.lengths,
            masses=s.masses,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
            potentials={},dt=.001,steps=20,thermostat=bath)
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'state.npz'
            source.write_text(json.dumps(data))
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args),'--backend','numpy',
                    '--body-temperature','--pressure'],capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source)
            before = cli('--input',source,'--steps',7,'--checkpoint',path)
            after = cli('--resume',path,'--steps',13)
            self.assertEqual(before+after[1:],full)
            data.pop('thermostat')
            data.pop('steps')
            data['stages'] = [dict(name='spin',steps=6),dict(name='bath',steps=7,thermostat=bath),
                              dict(name='release',steps=7)]
            source.write_text(json.dumps(data))
            staged = list(run_protocol(read_run(source),pressure=True))
            # New bath state at a boundary must include its force/torque,
            # and leaving the bath must remove its completed-step force.
            self.assertFalse(np.array_equal(staged[6].forces,staged[7].forces))
            np.testing.assert_array_equal(staged[15].forces,np.zeros((2,3)))
            for split in (4,10,18):
                save_checkpoint(path,staged[split])
                actual = list(restart(path,steps=20-staged[split].step,pressure=True))
                self.assertEqual(len(actual),len(staged[split:]))
                for a,b in zip(actual,staged[split:]):
                    for field in ('positions','velocities','quaternions','angular_momenta','forces','torques'):
                        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))

"""Ellipsoid geometry, conservative torques, reversible rotors and exact continuation."""

from dataclasses import replace
from itertools import product
import csv
import io
import json
from math import cos,pi,sin,sqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,GayBerne,State,evaluate,velocity_verlet
from matterweave.rotation import matrix,multiply,quaternion,to_body,to_space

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


class Rotors(TestCase):
    def test_ellipsoid_data_and_force_field_import(self):
        from matterweave import read_lammps_data
        from matterweave.runfile import read_run
        data = '''Native ellipsoid import

2 atoms
2 ellipsoids
2 atom types
-1 15 xlo xhi
0 16 ylo yhi
0 16 zlo zhi
.3 -.2 .1 xy xz yz

Atoms # ellipsoid

9 1 1 2.0 1 1 1
2 2 1 .5 3.8 1.6 1.4

Ellipsoids

9 1 1.6 2.2 .9 .2 .3 .1
2 1 1 1 1 0 0 0

Velocities

9 .1 0 0 .1 .2 .3
2 -.1 .03 .02 -.1 .3 .1

Pair Coeffs

1 .4 1 .8 1.2 .5 .8 1.2 .5 6
2 .5 1.2 1 1 1 1 1 1 6
'''
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory/'system.data'
            path.write_text(data)
            imported = read_lammps_data(path)
            self.assertEqual(imported.state.ids,(2,9))
            self.assertAlmostEqual(imported.state.masses[1],2*(4*pi/3)*.5*.8*1.1,places=14)
            self.assertEqual(imported.state.angular_momenta[1],(.1,.2,.3))
            self.assertEqual(imported.state.positions[1],(2.,1.,1.))
            self.assertEqual(imported.state.semiaxes[1],(.5,.8,1.1))
            source = directory/'run.json'
            source.write_text(json.dumps(dict(version=1,system=dict(file='system.data'),
                potentials=dict(gayberne=dict(lammps_coefficients='gayberne')))))
            run = read_run(source)
            self.assertEqual(run.potentials[0].well_depths,((1,.8,1.2,.5),(2,1.,1.,1.)))
            for field in ('positions','semiaxes','quaternions','angular_momenta'):
                self.assertEqual(getattr(run.state,field),getattr(imported.state,field))
            pairij = data[:data.index('Pair Coeffs')]+'''PairIJ Coeffs

1 1 .4 1 .8 1.2 .5 .8 1.2 .5 6
1 2 .6 1.15 0 0 0 0 0 0 5.5
2 2 .5 1.2 1 1 1 1 1 1 6
'''
            path.write_text(pairij)
            selected = read_run(source).potentials[0]
            self.assertEqual(selected.coefficients[1],(1,2,.6,1.15,5.5))
            path.write_text(pairij.replace('1 2 .6 1.15 0 0 0','1 2 .6 1.15 2 2 2'))
            with self.assertRaisesRegex(ValueError,'consistent'):
                read_run(source)
            for bad in (data.replace('2 ellipsoids','1 ellipsoids'),data.replace('9 1 1 2.0','9 1 0 2.0'),
                        data.replace('9 1 1.6 2.2','9 0 1.6 2.2'),data.replace('2 1 1 1 1 0 0 0','2 1 1 1 0 0 0 0')):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    read_lammps_data(path)

    def test_inertia_energy_and_single_axis_exact_rotation(self):
        q = quaternion((.8,.1,.2,.3))
        axes,mass = (.5,.8,1.1),2.
        inertia = tuple(.2*mass*(axes[j]**2+axes[k]**2) for j,k in ((1,2),(0,2),(0,1)))
        momentum = to_space(q,(0.,0.,.3))
        initial = State([71],[mass],[[1.,2.,3.]],[[.1,0.,0.]],semiaxes=[axes],
                        quaternions=[q],angular_momenta=[momentum])
        self.assertEqual(initial.principal_moments_of_inertia,(inertia,))
        self.assertAlmostEqual(initial.rotational_kinetic_energy,.3**2/(2*inertia[2]),places=14)
        frames = list(velocity_verlet(initial,[],.002,500))
        last,_ = frames[-1]
        angle = .3/inertia[2]
        expected = multiply(q,(cos(angle/2),0.,0.,sin(angle/2)))
        for a,b in zip(last.quaternions[0],expected):
            self.assertAlmostEqual(a,b,delta=2e-13)
        self.assertEqual(last.angular_momenta,initial.angular_momenta)
        self.assertAlmostEqual(last.positions[0][0],1.1,delta=2e-13)
        for a,b in zip(last.spin_angular_velocities[0],to_space(q,(0.,0.,angle))):
            self.assertAlmostEqual(a,b,delta=2e-13)

    def test_free_rotor_reversibility_and_second_order_energy(self):
        initial = state()
        errors = []
        for dt in (.004,.002):
            frames = list(velocity_verlet(initial,[],dt,round(.4/dt)))
            errors.append(max(abs(s.kinetic_energy-initial.kinetic_energy) for s,_ in frames))
        self.assertLess(errors[1],errors[0]/3)
        last,_ = frames[-1]
        reverse = replace(last,velocities=[tuple(-v for v in row) for row in last.velocities],
                          angular_momenta=[tuple(-v for v in row) for row in last.angular_momenta])
        restored,_ = list(velocity_verlet(reverse,[],.002,200))[-1]
        for a,b in zip(restored.quaternions,initial.quaternions):
            for u,v in zip(a,b):
                self.assertAlmostEqual(u,v,delta=2e-13)
        self.assertEqual(restored.angular_momenta,reverse.angular_momenta)

    def test_invalid_geometry_and_incompatible_state(self):
        original = state()
        for change in (dict(semiaxes=[(.5,0.,1.),(.5,1.,1.)]),dict(quaternions=[(0.,0.,0.,0.)]*2),
                       dict(quaternions=[(1.,0.,0.,0.)]),dict(angular_momenta=[(0.,0.,0.)]),
                       dict(angular_momenta=[(True,0.,0.)]*2),
                       dict(radii=[1.,1.]),dict(angular_velocities=[(0.,0.,0.)]*2)):
            with self.assertRaises(ValueError):
                replace(original,**change)
        with self.assertRaises(ValueError):
            State([0],[1.],[[0.,0.,0.]],[[0.,0.,0.]],quaternions=[(1.,0.,0.,0.)])
        from matterweave import Langevin,minimize
        with self.assertRaisesRegex(ValueError,'ellipsoid'):
            next(velocity_verlet(original,[],.001,1,thermostat=Langevin(1.,1.,1)))
        with self.assertRaisesRegex(ValueError,'orientation'):
            minimize(original,[])


@skipUnless(np is not None,'requires arrays extra')
class Forces(TestCase):
    def test_mixed_sphere_mu2_torque_regression_and_noninteger_exponents(self):
        original = state()
        original = replace(original,semiaxes=[original.semiaxes[0],(.5,.5,.5)])
        for mu,nu,gamma in ((2.,1.,1.),(1.3,.6,.8),(3.,0.,1.1)):
            term = replace(model(),well_depths=[(1,.8,1.2,.5),(2,1.,1.,1.)],mu=mu,nu=nu,gamma=gamma)
            actual = evaluate(original,[term])
            for axis in range(3):
                energies = []
                for sign in (-1,1):
                    turn = [cos(5e-7),0.,0.,0.]
                    turn[axis+1] = sign*sin(5e-7)
                    q = list(original.quaternions)
                    q[0] = multiply(turn,q[0])
                    energies.append(evaluate(replace(original,quaternions=q),[term]).energy)
                self.assertAlmostEqual(actual.torques[0][axis],-(energies[1]-energies[0])/2e-6,delta=2e-9)
            np.testing.assert_allclose(actual.torques[1],0.,atol=1e-16,rtol=0)
            balance = np.sum(np.cross(original.positions,actual.forces),axis=0)+np.sum(actual.torques,axis=0)
            np.testing.assert_allclose(balance,0.,rtol=0,atol=2e-16)

    def test_every_cartesian_and_orientation_gradient(self):
        original,term = state(),model()
        actual = evaluate(original,[term],virial=True)
        for i,axis in product(range(2),range(3)):
            energies,turns = [],[]
            for sign in (-1,1):
                x = [list(row) for row in original.positions]
                x[i][axis] += sign*1e-6
                energies.append(evaluate(replace(original,positions=x),[term]).energy)
                rotation = [cos(5e-7),0.,0.,0.]
                rotation[axis+1] = sign*sin(5e-7)
                q = list(original.quaternions)
                q[i] = multiply(rotation,q[i])
                turns.append(evaluate(replace(original,quaternions=q),[term]).energy)
            self.assertAlmostEqual(actual.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=2e-9)
            self.assertAlmostEqual(actual.torques[i][axis],-(turns[1]-turns[0])/2e-6,delta=2e-9)
        # Ellipsoid center virial can be nonsymmetric: W_ab = r_a F_b.
        for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energies = []
            for sign in (-1,1):
                x = [tuple(v+sign*1e-6*row[a] if axis == b else v for axis,v in enumerate(row))
                     for row in original.positions]
                energies.append(evaluate(replace(original,positions=x),[term]).energy)
            self.assertAlmostEqual(actual.virial[index],-(energies[1]-energies[0])/2e-6,delta=2e-9)

    def test_angular_momentum_balance_and_global_rotation(self):
        original,term = state(),model()
        actual = evaluate(original,[term])
        total = np.sum(np.cross(original.positions,actual.forces),axis=0)+np.sum(actual.torques,axis=0)
        np.testing.assert_allclose(total,0.,rtol=0,atol=2e-16)
        turn = quaternion((.7,-.2,.1,.3))
        rotated = replace(original,positions=[to_space(turn,p) for p in original.positions],
                          quaternions=[multiply(turn,q) for q in original.quaternions])
        result = evaluate(rotated,[term])
        self.assertAlmostEqual(result.energy,actual.energy,delta=1e-15)
        np.testing.assert_allclose(result.forces,[to_space(turn,f) for f in actual.forces],rtol=0,atol=1e-15)
        np.testing.assert_allclose(result.torques,[to_space(turn,t) for t in actual.torques],rtol=0,atol=1e-15)

    def test_closed_form_side_and_end_and_sphere_limit(self):
        term = GayBerne([(1,1,.4,1.,6.)],[(1,1.,1.,.2)])
        original = State([0,1],[1.,1.],[[0.,0.,0.],[2.,0.,0.]],[[0.,0.,0.]]*2,semiaxes=[(.5,.5,1.)]*2)
        side = evaluate(original,[term])
        expected = 4*.4*((1/2)**12-(1/2)**6)*1.25
        self.assertAlmostEqual(side.energy,expected,places=14)
        end = evaluate(replace(original,positions=[[0.,0.,0.],[0.,0.,3.]]),[term])
        self.assertAlmostEqual(end.energy,.2*expected,places=14)
        np.testing.assert_allclose(side.torques,0.,atol=1e-16,rtol=0)
        from matterweave import LennardJones
        spheres = replace(original,semiaxes=[(.7,.7,.7)]*2)
        term = replace(term,well_depths=[(1,2.,2.,2.)],gamma=.7)
        for mode in ('none','energy_shift'):
            result = evaluate(spheres,[replace(term,cutoff_mode=mode)])
            plain = evaluate(spheres,[LennardJones(epsilon=.4,sigma=1.,cutoff=6.)])
            shift = 4*.4*((1/6)**12-(1/6)**6)
            self.assertAlmostEqual(result.energy,plain.energy+(shift if mode == 'none' else 0.),places=14)
            np.testing.assert_allclose(result.forces,plain.forces,atol=1e-16,rtol=0)

    def test_fractional_special_weights_and_serialized_parameters(self):
        from matterweave import SpecialBonds
        from matterweave.native import potential_from_spec,potential_spec
        original,term = state(),model()
        full = evaluate(original,[term],virial=True)
        for weight in (0.,.25,1.):
            weighted = replace(term,special_bonds=SpecialBonds([(0,1)],lj=(weight,1.,1.)))
            result = evaluate(original,[weighted],virial=True)
            np.testing.assert_allclose(result.forces,np.array(full.forces)*weight,atol=1e-16,rtol=0)
            np.testing.assert_allclose(result.torques,np.array(full.torques)*weight,atol=1e-16,rtol=0)
            self.assertAlmostEqual(result.energy,full.energy*weight,places=14)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(weighted)))),weighted)

    def test_coupled_nve_energy_and_total_angular_momentum(self):
        original,term = state(),model()
        total_l = np.sum(np.cross(original.positions,np.array(original.masses)[:,None]*original.velocities),axis=0)
        total_l += np.sum(original.angular_momenta,axis=0)
        errors = []
        initial = evaluate(original,[term]).energy+original.kinetic_energy
        for dt in (.004,.002):
            frames = list(velocity_verlet(original,[term],dt,round(.2/dt)))
            errors.append(max(abs(r.energy+s.kinetic_energy-initial) for s,r in frames))
        self.assertLess(errors[1],errors[0]/3)
        for current,_ in frames:
            measured = np.sum(np.cross(current.positions,np.array(current.masses)[:,None]*current.velocities),axis=0)
            measured += np.sum(current.angular_momenta,axis=0)
            np.testing.assert_allclose(measured,total_l,rtol=0,atol=2e-14)


@skipUnless(np is not None,'requires arrays extra')
class Execution(TestCase):
    def test_nvt_six_degrees_of_freedom_and_chain_restart(self):
        from matterweave import NoseHoover,kinetic_temperature
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        original,term = state(),model()
        fields = dict(masses=original.masses,types=original.types,semiaxes=original.semiaxes,
            quaternions=original.quaternions,angular_momenta=original.angular_momenta,potentials=[term])
        for options in ({},dict(final_temperature=.2,ramp_steps=150)):
            bath = NoseHoover(.15,.3,tchain=3,tloop=2,**options)
            drift = []
            for dt in (.004,.002):
                frames = list(periodic_md(original.positions,original.velocities,original.cell,
                                         **fields,nvt=bath,dt=dt,steps=round(.4/dt)))
                if not options:
                    drift.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
            if drift:
                self.assertLess(drift[1],drift[0]/3)
                last = frames[-1]
                chain = json.loads(last.chain_state)
                chain['particle']['rates'] = [-v for v in chain['particle']['rates']]
                reverse_fields = dict(fields,quaternions=last.quaternions,angular_momenta=-last.angular_momenta)
                reverse = list(periodic_md(last.positions,-last.velocities,last.settings.box,**reverse_fields,
                    nvt=bath,dt=.002,steps=200,_chain_state=json.dumps(chain)))[-1]
                np.testing.assert_allclose(reverse.positions,original.positions,atol=2e-13,rtol=0)
                np.testing.assert_allclose(reverse.quaternions,original.quaternions,atol=2e-13,rtol=0)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'nvt.npz'
                save_checkpoint(path,frames[67])
                actual = list(restart(path,steps=133))
                self.assertEqual(len(actual),len(frames[67:]))
                for a,b in zip(actual,frames[67:]):
                    np.testing.assert_array_equal(a.quaternions,b.quaternions)
                    np.testing.assert_array_equal(a.angular_momenta,b.angular_momenta)
                    self.assertEqual(a.chain_state,b.chain_state)
                    self.assertEqual(a.extended_energy,b.extended_energy)
            self.assertAlmostEqual(kinetic_temperature(frames[-1],include_rotation=True),frames[-1].kinetic_energy/6,places=14)
        # Independent initial thermostat acceleration: 6N, including spin.
        sphere = State([0],[2.],[[1.,1.,1.]],[[.1,.2,.3]],Cell([8.]*3),
                       semiaxes=[(.5,.5,1.)],angular_momenta=[(0.,0.,.3)])
        acceleration = (2*sphere.kinetic_energy-6)/(6*.3**2)
        errors = []
        for dt in (.001,.0005):
            last = list(periodic_md(sphere.positions,sphere.velocities,sphere.cell,masses=sphere.masses,
                semiaxes=sphere.semiaxes,angular_momenta=sphere.angular_momenta,nvt=NoseHoover(1.,.3,tchain=1),dt=dt,steps=1))[-1]
            ratio = last.velocities[0,0]/.1
            self.assertAlmostEqual(ratio,last.angular_momenta[0,2]/.3,places=14)
            errors.append(abs(2*np.log(ratio)/dt**2+acceleration))
        self.assertLess(errors[1],errors[0]/3)

    def test_exact_checkpoint_cli_dump_and_protocol_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.native import potential_spec
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        original,term = state(),model()
        fields = dict(positions=original.positions,velocities=original.velocities,box=original.cell.lengths,
            masses=original.masses,types=original.types,semiaxes=original.semiaxes,
            quaternions=original.quaternions,angular_momenta=original.angular_momenta)
        frames = list(periodic_md(**fields,potentials=[term],dt=.001,steps=30,pressure=True))
        with TemporaryDirectory() as tmp:
            path,source = Path(tmp)/'ellipsoid.npz',Path(tmp)/'run.json'
            save_checkpoint(path,frames[11])
            with np.load(path,allow_pickle=False) as archive:
                self.assertEqual(json.loads(archive['metadata'].item())['version'],21)
            actual = list(restart(path,steps=19,pressure=True))
            self.assertEqual(len(actual),len(frames[11:]))
            for a,b in zip(actual,frames[11:]):
                for name in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertFalse(getattr(a,name).flags.writeable)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                self.assertEqual(a.kinetic_energy,b.kinetic_energy)
            data = dict(version=1,**fields,potentials=[potential_spec(term)],steps=30,dt=.001)
            source.write_text(json.dumps(data))
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args),'--backend','numpy','--pressure','--temperature','--body-temperature'],
                                        capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source,'--dump',Path(tmp)/'ellipsoid.dump')
            first = cli('--input',source,'--steps',11,'--checkpoint',path)
            rest = cli('--resume',path,'--steps',19)
            self.assertEqual(first+rest[1:],full)
            self.assertIn('rotational_kinetic',full[-1])
            self.assertIn('body_temperature',full[-1])
            self.assertIn('quatw quati quatj quatk angmomx', (Path(tmp)/'ellipsoid.dump').read_text())
            data.pop('steps')
            data['stages'] = [dict(name='first',steps=15,nvt=dict(temperature=.15,tdamp=.3,tchain=3)),
                              dict(name='second',steps=15)]
            source.write_text(json.dumps(data))
            staged = list(run_protocol(read_run(source)))
            save_checkpoint(path,staged[11])
            resumed = list(restart(path,steps=19))
            self.assertEqual(len(resumed),len(staged[11:]))
            for a,b in zip(resumed,staged[11:]):
                np.testing.assert_array_equal(a.quaternions,b.quaternions)
                np.testing.assert_array_equal(a.positions,b.positions)

    def test_invalid_checkpoint_is_rejected_before_replace(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        original = state()
        frame = next(periodic_md(original.positions,original.velocities,original.cell,masses=original.masses,
            types=original.types,semiaxes=original.semiaxes,quaternions=original.quaternions,
            angular_momenta=original.angular_momenta,potentials=[model()]))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'state.npz'
            save_checkpoint(path,frame)
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                save_checkpoint(path,replace(frame,quaternions=frame.quaternions*2))
            self.assertEqual(path.read_bytes(),before)
            with np.load(path,allow_pickle=False) as archive:
                values = {key:archive[key] for key in archive.files}
            metadata = json.loads(values['metadata'].item())
            metadata['version'] = 20
            np.savez(path,**dict(values,metadata=json.dumps(metadata)))
            with self.assertRaises(ValueError):
                next(restart(path,steps=1))
            np.savez(path,**dict(values,quaternions=values['quaternions']*2))
            with self.assertRaises(ValueError):
                next(restart(path,steps=1))

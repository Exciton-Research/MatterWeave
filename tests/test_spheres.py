"""Native sphere spin, analytic contacts, contact memory and production I/O."""

import csv
from dataclasses import replace
import io
import json
from math import exp, pi, sqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell, Evaluation, GranularContact, State, evaluate, kinetic_temperature,
                         read_lammps_data, velocity_verlet)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.runfile import _parse

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State([17,53],[1.,2.],[[1.,1.,1.],[1.9,1.,1.]],[[.2,.1,0.],[-.1,0.,0.]],
        Cell([8.]*3),radii=[.5,.5],angular_velocities=[[0.,0.,1.],[0.,0.,-.2]])


def model(**params):
    return GranularContact(**dict(dict(normal_stiffness=100.,normal_damping=1.,
        tangential_damping=2.,friction=.5),**params))


class SpherePhysics(TestCase):
    def test_free_spin_inertia_and_kinetic_energy(self):
        state = system()
        self.assertEqual(state.moments_of_inertia,(.1,.2))
        self.assertAlmostEqual(state.rotational_kinetic_energy,.054,places=15)
        self.assertAlmostEqual(state.translational_kinetic_energy,.035,places=15)
        self.assertAlmostEqual(kinetic_temperature(state),.035/3,places=15)
        for current,result in velocity_verlet(state,[],.01,20):
            self.assertEqual(current.angular_velocities,state.angular_velocities)
            self.assertEqual(current.rotational_kinetic_energy,state.rotational_kinetic_energy)
            self.assertEqual(result.torques,((0.,0.,0.),)*2)

    def test_constant_torque_has_exact_spin_acceleration(self):
        class Torque:
            def evaluate(self,state):
                return Evaluation(0.,((0.,0.,0.),)*2,torques=((.2,-.3,.4),(-.1,.2,-.3)))
        state = system()
        last,_ = list(velocity_verlet(state,[Torque()],.01,20))[-1]
        for i,(w,tau,inertia) in enumerate(zip(state.angular_velocities,Torque().evaluate(state).torques,state.moments_of_inertia)):
            for a,b,t in zip(w,last.angular_velocities[i],tau):
                self.assertAlmostEqual(b,a+.2*t/inertia,places=13)

    def test_hooke_and_hertz_force_energy_and_six_virials(self):
        state = replace(system(),radii=[.6,.5])
        for method in ('hooke','hertz'):
            term = model(method=method,normal_damping=0.,tangential_damping=0.)
            result = evaluate(state,[term],virial=True)
            overlap = .2
            factor = sqrt(overlap*.6*.5/1.1) if method == 'hertz' else 1.
            self.assertAlmostEqual(result.forces[1][0],100*overlap*factor,places=12)
            self.assertAlmostEqual(result.energy,100*overlap**2*factor*(.4 if method == 'hertz' else .5),places=12)
            for index,(i,j) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values = []
                for sign in (-1,1):
                    h = sign*1e-6
                    x = [tuple(v+h*row[j] if a == i else v for a,v in enumerate(row)) for row in state.positions]
                    box,tilts = [8.]*3,[0.]*3
                    if i == j:
                        box[i] *= 1+h
                    else:
                        tilts[index-3] = 8*h
                    values.append(evaluate(replace(state,positions=x,cell=Cell(box,tilts)),[term]).energy)
                self.assertAlmostEqual(result.virial[index],-(values[1]-values[0])/2e-6,delta=1e-7)

    def test_normal_collision_matches_analytic_restitution(self):
        state = State([0,1],[1.,2.],[[0.,0.,0.],[1.,0.,0.]],[[.4,0.,0.],[-.2,0.,0.]],radii=[.5,.5])
        term = GranularContact(normal_stiffness=100.,normal_damping=1.)
        reduced = 2/3
        damped_frequency = sqrt(100/reduced-.25)
        exact = exp(-pi/(2*damped_frequency))
        last,_ = list(velocity_verlet(state,[term],.0001,3200))[-1]
        outgoing = last.velocities[1][0]-last.velocities[0][0]
        self.assertAlmostEqual(outgoing/.6,exact,delta=5e-4)
        self.assertGreater(last.positions[1][0]-last.positions[0][0],1.)

    def test_friction_capping_torques_and_overlap_momentum_balance(self):
        state = system()
        for history in (False,True):
            term = model(friction=.01,history=history,lever_arm='overlap')
            result = evaluate(state,[term],contact_dt=.01,virial=True)
            fn,ft = abs(result.forces[0][0]),abs(result.forces[0][1])
            self.assertLessEqual(ft,term.friction*fn+1e-14)
            self.assertGreater(ft,0.)
            separation = state.displacement(0,1)
            orbital = separation[0]*result.forces[0][1]
            spin = sum(row[2] for row in result.torques)
            self.assertAlmostEqual(orbital+spin,0.,places=14)
        legacy = evaluate(state,[model(lever_arm='radius')])
        self.assertAlmostEqual(legacy.torques[0][2],-.3333333333333333,places=14)

    def test_contact_history_updates_once_and_releases_on_separation(self):
        state,term = system(),model(history=True,friction=100.)
        query = evaluate(state,[term])
        self.assertEqual(query.contact_history,((0,17,53,0.,0.,0.),))
        first = evaluate(state,[term],contact_dt=.01)
        self.assertEqual(state.contact_history,())
        self.assertAlmostEqual(first.contact_history[0][4],.005,places=15)
        saved = replace(state,contact_history=first.contact_history)
        self.assertEqual(evaluate(saved,[term]).contact_history,first.contact_history)
        self.assertEqual(evaluate(saved,[term]),evaluate(saved,[term]))
        separated = replace(saved,positions=[[1.,1.,1.],[3.,1.,1.]])
        self.assertEqual(evaluate(separated,[term],contact_dt=.01).contact_history,())
        self.assertEqual(evaluate(separated,[term]).energy,0.)
        with self.assertRaisesRegex(ValueError,'original ordered'):
            evaluate(saved,[])

    def test_contact_history_is_independent_of_particle_storage_order(self):
        state,term = system(),model(history=True)
        first = evaluate(state,[term],contact_dt=.01)
        state = replace(state,contact_history=first.contact_history)
        reverse = replace(state,**{key:tuple(reversed(getattr(state,key))) for key in
            ('ids','masses','positions','velocities','radii','angular_velocities')})
        direct = evaluate(state,[term],contact_dt=.01)
        changed = evaluate(reverse,[term],contact_dt=.01)
        self.assertEqual(direct.contact_history,changed.contact_history)
        self.assertEqual(direct.forces,tuple(reversed(changed.forces)))
        self.assertEqual(direct.torques,tuple(reversed(changed.torques)))

    def test_damping_limit_zero_stiffness_and_multiple_histories(self):
        state = replace(system(),velocities=[[-100.,0.,0.],[100.,0.,0.]])
        term = model(limit_damping=True)
        result = evaluate(state,[term])
        self.assertEqual(result.forces,((0.,0.,0.),)*2)
        terms = [model(history=True),model(history=True,method='hertz',tangential_stiffness=0.)]
        result = evaluate(system(),terms,contact_dt=.01)
        self.assertEqual([row[0] for row in result.contact_history],[0,1])
        for row in result.forces+result.torques:
            self.assertTrue(all(abs(v) < 100 for v in row))

    def test_invalid_sphere_states_models_and_minimization(self):
        state = system()
        for params in (dict(radii=[0.,1.]),dict(radii=[True,.5]),dict(radii=[1.]),
                       dict(radii=None),dict(angular_velocities=[[0.,0.,float('nan')]]*2),
                       dict(contact_history=[(0,53,17,0,0,0)])):
            with self.assertRaises(ValueError):
                replace(state,**params)
        for params in (dict(method='jkr'),dict(normal_stiffness=0),dict(history=1),
                       dict(limit_damping=1),dict(tangential_stiffness=-1),dict(lever_arm='bad')):
            with self.assertRaises(ValueError):
                model(**params)
        original = model(history=True)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(original)))),original)
        with self.assertRaisesRegex(ValueError,'sphere radii'):
            evaluate(replace(state,radii=None,angular_velocities=None),[original])
        from matterweave import minimize
        with self.assertRaisesRegex(ValueError,'rather than energy minimization'):
            minimize(state,[original])

    def test_import_sphere_density_mass_images_and_spin(self):
        text = ('sphere data\n\n2 atoms\n2 atom types\n-2 6 xlo xhi\n0 8 ylo yhi\n0 8 zlo zhi\n'
            '\nAtoms # sphere\n\n53 2 1.2 3.0 1 2 3 1 0 0\n17 1 1.0 2.0 0 2 3 0 0 0\n'
            '\nVelocities\n\n53 -.1 .2 .3 1 2 3\n17 .1 .2 -.3 -1 -2 -3\n')
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'grains.data'
            path.write_text(text)
            imported = read_lammps_data(path)
            self.assertEqual(imported.state.ids,(17,53))
            self.assertEqual(imported.state.radii,(.5,.6))
            self.assertAlmostEqual(imported.state.masses[0],2*pi/6,places=14)
            self.assertAlmostEqual(imported.state.masses[1],3*pi*1.2**3/6,places=14)
            self.assertEqual(imported.state.positions[1],(11.,2.,3.))
            self.assertEqual(imported.state.angular_velocities,((-1.,-2.,-3.),(1.,2.,3.)))
            self.assertEqual(_parse(dict(imported.run_fields(),version=1,potentials={})).state.radii,(.5,.6))


@skipUnless(np is not None,'requires arrays extra')
class Execution(TestCase):
    def frames(self,history=False,pressure=True):
        from matterweave.array_md import periodic_md
        state = system()
        return list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,radii=state.radii,
            angular_velocities=state.angular_velocities,potentials=[model(history=history)],
            steps=12,dt=.001,pressure=pressure))

    def test_array_scalar_agreement_and_exact_damped_history_restart(self):
        from matterweave.checkpoint import restart,save_checkpoint
        for history in (False,True):
            frames = self.frames(history)
            scalar = list(velocity_verlet(replace(system(),ids=[0,1]),[model(history=history)],.001,12,virial=True))
            for f,(s,e) in zip(frames,scalar):
                np.testing.assert_array_equal(f.angular_velocities,s.angular_velocities)
                np.testing.assert_array_equal(f.forces,e.forces)
                self.assertEqual(f.contact_history,s.contact_history)
                self.assertFalse(f.angular_velocities.flags.writeable)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'sphere.npz'
                for step in (0,5):
                    save_checkpoint(path,frames[step])
                    actual = list(restart(path,steps=12-step,pressure=True))
                    self.assertEqual(len(actual),len(frames[step:]))
                    for a,b in zip(actual,frames[step:]):
                        for name in ('positions','velocities','forces','angular_velocities','torques','radii'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.kinetic_energy,b.kinetic_energy)
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.contact_history,b.contact_history)

    def test_restart_pressure_can_be_enabled_after_saving(self):
        from matterweave.checkpoint import restart,save_checkpoint
        full = self.frames(history=True,pressure=True)
        silent = self.frames(history=True,pressure=False)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'sphere.npz'
            save_checkpoint(path,silent[5])
            for a,b in zip(restart(path,steps=7,pressure=True),full[5:]):
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_cli_spin_dump_checkpoint_and_stage_transitions(self):
        from matterweave.checkpoint import restart
        state = system()
        spec = dict(version=1,positions=state.positions,velocities=state.velocities,
            radii=state.radii,angular_velocities=state.angular_velocities,masses=state.masses,
            box=[8.]*3,dt=.001,steps=12,potentials=[potential_spec(model(history=True))])
        with TemporaryDirectory() as tmp:
            source,path,dump = Path(tmp)/'run.json',Path(tmp)/'sphere.npz',Path(tmp)/'sphere.dump'
            source.write_text(json.dumps(spec))
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave','--backend','numpy',*map(str,args),
                    '--pressure','--temperature'],capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source)
            first = cli('--input',source,'--steps',5,'--checkpoint',path,'--dump',dump)
            rest = cli('--resume',path,'--steps',7)
            self.assertEqual(first+rest[1:],full)
            self.assertIn('rotational_kinetic',full[0])
            self.assertIn('radius omegax omegay omegaz',dump.read_text())
            saved = next(restart(path,steps=0))
            rows = dump.read_text().split('ITEM: ATOMS ')[-1].splitlines()[1:]
            np.testing.assert_array_equal([list(map(float,row.split()[-3:])) for row in rows],saved.angular_velocities)
            spec.pop('steps')
            spec['stages'] = [dict(name='first',steps=6),dict(name='second',steps=6)]
            source.write_text(json.dumps(spec))
            staged = cli('--input',source)
            for key,value in full[-1].items():
                self.assertEqual(staged[-1][key],value)

    def test_bad_sphere_frames_preserve_checkpoint(self):
        from matterweave.checkpoint import save_checkpoint
        frame = self.frames(history=True)[4]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'sphere.npz'
            save_checkpoint(path,frame)
            previous = path.read_bytes()
            bad = np.array(frame.torques)
            bad[0,0] = np.nan
            for changed in (replace(frame,torques=bad),replace(frame,contact_history=[(0,1,0,0,0,0)])):
                with self.assertRaises(ValueError):
                    save_checkpoint(path,changed)
                self.assertEqual(path.read_bytes(),previous)

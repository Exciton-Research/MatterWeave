"""Charge minima, conservative forces and charge propagation through real runs."""

from dataclasses import replace
from itertools import product
import csv
import io
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
from unittest import TestCase, skipUnless

from matterweave import (Cell, ChargeEquilibration, Coulomb, Ewald, HarmonicBonds,
                         IsotropicNPT, Langevin, MinimizationSettings, NoseHoover,
                         PPPM, SpecialBonds, State, evaluate, minimize, velocity_verlet)
from matterweave.native import potential_from_spec, potential_spec, split_potentials
from matterweave.runfile import _parse, read_run

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State([0,1,2,3],[1.,2.,1.,1.5],
        [[1.,1.8,1.1],[1.1,1.,1.],[2.2,1.1,1.],[2.4,1.9,1.7]],
        [[.1,0.,0.],[0.,.1,0.],[0.,0.,.1],[-.1,0.,0.]],
        Cell([8.]*3),types=[1,2,1,2],charges=[.3,-.1,.2,-.4])


def model(method='point', **params):
    rows = [(1,2.,15.),(2,4.,18.)] if method == 'point' else [(1,2.,15.,.8),(2,4.,18.,1.2)]
    return ChargeEquilibration(rows,method=method,**dict(dict(tolerance=1e-12),**params))


class ChargePhysics(TestCase):
    def test_analytic_dimer_and_stationary_restart(self):
        state = State([17,63],[1.,1.],[[0.,0.,0.],[2.,0.,0.]],[[0.,0.,0.]]*2,types=[1,2])
        term = model(cutoff=3.)
        q = (4.-2.)/(15.+18.-2./2.)
        result = evaluate(state,[term],virial=True)
        self.assertEqual(result.charges,(q,-q))
        self.assertAlmostEqual(result.energy,-(4.-2.)**2/(2*(15.+18.-2./2.)),places=14)
        self.assertAlmostEqual(result.forces[0][0],q*q/4.,places=14)
        saved = replace(state,charges=result.charges)
        self.assertEqual(term.solve(saved).iterations,0)
        self.assertEqual(term.solve(saved).charges,saved.charges)

    def test_re_equilibrated_energy_gradients_and_six_virials(self):
        state = system()
        for method in ('point','shielded'):
            term = model(method)
            actual = evaluate(state,[term],virial=True)
            self.assertLess(abs(fsum(actual.charges)),1e-15)
            for i,axis in product(range(4),range(3)):
                energies = []
                for sign in (-1,1):
                    x = [list(row) for row in state.positions]
                    x[i][axis] += sign*1e-6
                    energies.append(evaluate(replace(state,positions=x),[term]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=2e-9)
            for k,(i,j) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    shear = sign*1e-6
                    x = [tuple(v+shear*row[j] if a == i else v for a,v in enumerate(row))
                         for row in state.positions]
                    box,tilts = [8.]*3,[0.]*3
                    if i == j:
                        box[i] *= 1+shear
                    else:
                        tilts[k-3] = 8*shear
                    energies.append(evaluate(replace(state,positions=x,cell=Cell(box,tilts)),[term]).energy)
                self.assertAlmostEqual(actual.virial[k],-(energies[1]-energies[0])/2e-6,delta=2e-9)

    def test_fixed_external_charges_and_nonzero_group_charge(self):
        state = replace(system(),ids=[17,63,31,9])
        term = model(particles=[17,63],total_charge=.7)
        actual = evaluate(state,[term])
        self.assertEqual(actual.charges[2:],state.charges[2:])
        self.assertAlmostEqual(sum(actual.charges[:2]),.7,places=15)
        h = 1/sum(v*v for v in state.displacement(0,1))**.5
        external = []
        for i in (0,1):
            external.append(sum(state.charges[j]/sum(v*v for v in state.displacement(i,j))**.5 for j in (2,3)))
        expected = (4.-2.+external[1]-external[0]+(18.-h)*.7)/(15.+18.-2*h)
        self.assertAlmostEqual(actual.charges[0],expected,places=13)
        one = model(particles=[31],total_charge=-.8)
        self.assertEqual(one.equilibrate(state),(.3,-.1,-.8,-.4))

    def test_special_weights_are_part_of_charge_minimum(self):
        state = system()
        term = model(special_bonds=SpecialBonds([(0,1)],[1]*3,[0,.5,1]))
        q = term.equilibrate(state)
        self.assertNotEqual(q,model().equilibrate(state))
        fixed = replace(state,charges=q)
        g = []
        for i in range(4):
            e = []
            for sign in (-1,1):
                charges = list(q)
                charges[i] += sign*1e-6
                e.append(term.evaluate_equilibrated(replace(fixed,charges=charges)).energy)
            g.append((e[1]-e[0])/2e-6)
        self.assertLess(max(g)-min(g),1e-9)

    def test_shielded_overlap_and_smooth_cutoff(self):
        state = State([0,1],[1,1],[[0,0,0],[0,0,0]],[[0,0,0]]*2,types=[1,2])
        term = model('shielded')
        self.assertEqual(evaluate(state,[term]).forces,((0.,0.,0.),)*2)
        at_cutoff = evaluate(replace(state,positions=[[0,0,0],[2.5,0,0]]),[term])
        near = evaluate(replace(state,positions=[[0,0,0],[2.5-1e-6,0,0]]),[term])
        self.assertAlmostEqual(near.energy,at_cutoff.energy,places=14)
        self.assertLess(abs(near.forces[0][0]),1e-18)
        with self.assertRaisesRegex(ValueError,'overlap'):
            evaluate(state,[model()])

    def test_invalid_models_fail_before_a_frame(self):
        for params in (dict(method='slater'),dict(cutoff=0),dict(coupling=-1),dict(tolerance=0),
                       dict(max_iterations=True),dict(particles=[]),dict(particles=[1,1]),dict(total_charge=True)):
            with self.assertRaises(ValueError):
                model(**params)
        state = system()
        for companion in (Coulomb(),Ewald(),PPPM()):
            with self.assertRaisesRegex(ValueError,'charge-dependent'):
                evaluate(state,[model(),companion])
            with self.assertRaisesRegex(ValueError,'charge-dependent'):
                split_potentials([model(),companion])
        with self.assertRaisesRegex(ValueError,'only one'):
            evaluate(state,[model(),model()])
        with self.assertRaisesRegex(ValueError,'unknown'):
            evaluate(state,[model(particles=[88])])
        with self.assertRaisesRegex(ValueError,'did not converge'):
            next(velocity_verlet(state,[model(max_iterations=1)],.01,3))
        dimer = State([0,1],[1,1],[[0,0,0],[.1,0,0]],[[0,0,0]]*2)
        # Even zero chi and zero initial q must not accept a saddle as a minimum.
        unstable = ChargeEquilibration([(1,0.,1.)])
        with self.assertRaisesRegex(ValueError,'stable charge minimum'):
            evaluate(dimer,[unstable])

    def test_scalar_dynamics_and_minimization_adopt_charges(self):
        state,term = system(),model()
        for thermostat in (None,Langevin(.1,1.,seed=123)):
            frames = list(velocity_verlet(state,[term],.002,5,thermostat=thermostat,virial=True))
            for snapshot,result in frames:
                self.assertEqual(snapshot.charges,result.charges)
                self.assertLess(term.solve(snapshot).residual,term.tolerance)
            self.assertNotEqual(frames[0][0].charges,frames[-1][0].charges)
        bonds = HarmonicBonds([(0,1)],stiffness=2.,length=1.)
        result = minimize(state,[term,bonds],MinimizationSettings(maxiter=3))
        self.assertEqual(result.state.charges,result.evaluation.charges)
        self.assertLessEqual(term.solve(result.state).residual,term.tolerance)

    def test_files_and_self_contained_spec(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'charge.params'
            path.write_text('* 2 15 .8 0 0\n2 4 18 1.2 0 0 # override\n')
            term = ChargeEquilibration.from_file(path,type_count=2,method='shielded')
            self.assertEqual(term.coefficients,((1,2.,15.,.8),(2,4.,18.,1.2)))
            spec = potential_spec(term)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(spec))),term)
            run_spec = dict(version=1,positions=system().positions,types=[1,2,1,2],box=[8]*3,
                potentials=[dict(style='qeq',file='charge.params',type_count=2,method='shielded')])
            run_path = root/'run.json'
            run_path.write_text(json.dumps(run_spec))
            run = read_run(run_path)
            self.assertEqual(run.potentials[0],term)
            self.assertIn(path.resolve(),run.source_paths)
            self.assertNotIn('file',potential_spec(run.potentials[0]))
            with self.assertRaisesRegex(ValueError,'type_count'):
                ChargeEquilibration.from_file(path)


@skipUnless(np is not None,'requires arrays extra')
class ChargeExecution(TestCase):
    def test_sparse_solver_against_independent_dense_constrained_oracle(self):
        state = system()
        for method in ('point','shielded'):
            term = model(method,total_charge=.3)
            n = len(state.ids)
            h = np.diag([15.,18.,15.,18.])
            for i in range(n):
                for j in range(i):
                    r = np.linalg.norm(np.array(state.positions[i])-state.positions[j])
                    if method == 'point':
                        value = 1/r
                    else:
                        gamma = [.8,1.2,.8,1.2]
                        t = r/term.cutoff
                        value = (1-35*t**4+84*t**5-70*t**6+20*t**7)/(r**3+(gamma[i]*gamma[j])**-1.5)**(1/3)
                    h[i,j] = h[j,i] = value
            kkt = np.block([[h,np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
            expected = np.linalg.solve(kkt,np.array([-2.,-4.,-2.,-4.,.3]))[:n]
            np.testing.assert_allclose(term.equilibrate(state),expected,rtol=0,atol=2e-14)

    def test_array_frames_and_exact_nve_nvt_npt_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        state = system()
        for method,ensemble in product(('point','shielded'),({},dict(nvt=NoseHoover(.1,1.)),
                    dict(npt=IsotropicNPT(.1,0.,1.,5.)),dict(thermostat=Langevin(.1,1.,seed=123)))):
            term = model(method)
            frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
                types=state.types,charges=state.charges,dt=.002,steps=8,potentials=[term],pressure=True,**ensemble))
            for frame in frames:
                snapshot = replace(state,positions=frame.positions,charges=frame.charges,
                                   cell=frame.settings.cell or Cell(frame.settings.box))
                self.assertLess(abs(fsum(frame.charges)),1e-14)
                self.assertFalse(frame.charges.flags.writeable)
                self.assertLessEqual(term.solve(snapshot).residual,term.tolerance)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'qeq.npz'
                save_checkpoint(path,frames[3])
                resumed = list(restart(path,steps=5,pressure=True))
                for actual,expected in zip(resumed,frames[3:]):
                    for name in ('positions','velocities','forces','charges'):
                        np.testing.assert_array_equal(getattr(actual,name),getattr(expected,name))
                    self.assertEqual(actual.potential_energy,expected.potential_energy)
                    self.assertEqual(actual.pressure_tensor,expected.pressure_tensor)
            if not ensemble:
                scalar = list(velocity_verlet(state,[term],.002,8,virial=True))
                np.testing.assert_allclose(frames[-1].charges,scalar[-1][0].charges,atol=1e-14,rtol=0)
                np.testing.assert_allclose(frames[-1].positions,scalar[-1][0].positions,atol=1e-14,rtol=0)

    def test_cli_dump_restart_and_failed_solve_preserve_checkpoint(self):
        from matterweave.checkpoint import restart
        state,term = system(),model()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source,checkpoint,dump = root/'run.json',root/'run.npz',root/'trajectory.dump'
            spec = dict(version=1,positions=state.positions,velocities=state.velocities,
                masses=state.masses,types=state.types,box=[8.]*3,steps=8,dt=.002,
                potentials=[potential_spec(term)])
            source.write_text(json.dumps(spec))
            def cli(*args):
                return subprocess.run([sys.executable,'-m','matterweave','--backend','numpy',*map(str,args)],
                    text=True,capture_output=True,timeout=20)
            first = cli('--input',source,'--steps',3,'--dump',dump,'--checkpoint',checkpoint)
            self.assertEqual(first.returncode,0,first.stderr)
            saved = next(restart(checkpoint,steps=0))
            dumped = dump.read_text().split('ITEM: ATOMS ')[-1].splitlines()
            self.assertTrue(dumped[0].endswith(' q'))
            np.testing.assert_array_equal([float(line.split()[-1]) for line in dumped[1:]],saved.charges)
            resumed = cli('--resume',checkpoint,'--steps',5)
            full = cli('--input',source)
            self.assertEqual(resumed.returncode,0,resumed.stderr)
            self.assertEqual(full.returncode,0,full.stderr)
            def rows(result):
                return list(csv.DictReader(io.StringIO(result.stdout)))
            self.assertEqual(rows(first)+rows(resumed)[1:],rows(full))
            previous = checkpoint.read_bytes()
            spec['charges'] = term.equilibrate(state)
            spec['potentials'] = [potential_spec(replace(term,max_iterations=1))]
            source.write_text(json.dumps(spec))
            failed = cli('--input',source,'--checkpoint',checkpoint,'--checkpoint-every',1)
            self.assertEqual(failed.returncode,2)
            self.assertIn('QEq did not converge',failed.stderr)
            self.assertIn('Last completed step was 0',failed.stderr)
            self.assertNotIn('Traceback',failed.stderr)
            self.assertEqual(checkpoint.read_bytes(),previous)

    def test_protocol_keeps_charges_across_stage_and_restart(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import restart,save_checkpoint
        state = system()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            table = root/'charge.params'
            table.write_text('1 2 15 0 0 0\n2 4 18 0 0 0\n')
            source = root/'run.json'
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                box=[8]*3,types=state.types,potentials=[dict(style='qeq',file='charge.params',tolerance=1e-12)],
                stages=[dict(name='first',steps=4),dict(name='second',steps=4)])))
            run = read_run(source)
            full = list(run_protocol(run))
            self.assertNotEqual(tuple(full[0].charges),tuple(full[-1].charges))
            path = root/'qeq.npz'
            save_checkpoint(path,full[2])
            table.unlink()
            resumed = list(restart(path,steps=6))
            self.assertEqual(len(resumed),len(full[2:]))
            for actual,expected in zip(resumed,full[2:]):
                np.testing.assert_array_equal(actual.charges,expected.charges)
                np.testing.assert_array_equal(actual.positions,expected.positions)

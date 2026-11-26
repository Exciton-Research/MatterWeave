"""ReaxFF analytic charges, full reactive derivatives, force fields and native runs."""

from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ReaxFF,Cell,State,evaluate,Coulomb,MinimizationSettings,minimize
from matterweave.native import potential_from_spec,potential_spec
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None


FIXTURES = Path(__file__).with_name('fixtures')


def model(kind='cho',**options):
    data = json.loads((FIXTURES/('reaxff-'+kind+'.json')).read_text())
    data.update(options)
    return potential_from_spec(data)


def system(kind='water'):
    if kind == 'co':
        x,types = [(0,0,0),(1.15,0,0)],[1,3]
    elif kind == 'carbon-dioxide':
        x,types = [(0,0,0),(-1.16,.12,.02),(1.16,.06,-.04)],[1,3,3]
    elif kind == 'ethylene':
        x,types = [(-.67,0,0),(.67,0,0),(-1.23,.94,0),(-1.23,-.94,0),(1.23,.94,.1),(1.23,-.94,0)],[1,1,2,2,2,2]
    elif kind == 'hydrogen-bond':
        x,types = [(0,0,0),(.96,0,0),(-.24,.93,0),(2.8,.15,.05),(3.1,1.,.1),(3.5,-.5,.1)],[3,2,2,3,2,2]
    else:
        x,types = [(0,0,0),(.96,0,0),(-.24,.93,0)],[3,2,2]
    positions = [tuple(v+6. for v in row) for row in x]
    return State(tuple(17+7*i for i in range(len(x))),[1.]*len(x),positions,
                 [(0.,0.,0.)]*len(x),Cell([26.]*3),types=types)


def write_field(path,term):
    lines = ['ReaxFF coefficients for native validation',str(len(term.parameters))]+list(map(str,term.parameters))
    lines += [str(len(term.atom_parameters)),'atom header 1','atom header 2','atom header 3']
    for row in term.atom_parameters:
        lines += [' '.join(map(str,row[:9]))]+[' '.join(map(str,row[i:i+8])) for i in (9,17,25)]
        if term.lgvdw:
            lines.append(' '.join(map(str,row[33:35])))
    lines += [str(len(term.bond_parameters)),'bond header']
    for row in term.bond_parameters:
        lines += [' '.join([str(int(x)) for x in row[:2]]+list(map(str,row[2:10]))),' '.join(map(str,row[10:]))]
    for rows,arity in ((term.off_diagonal,2),(term.angle_parameters,3),(term.torsion_parameters,4),(term.hydrogen_bond_parameters,3)):
        lines.append(str(len(rows)))
        lines += [' '.join([str(int(x)) for x in row[:arity]]+list(map(str,row[arity:]))) for row in rows]
    path.write_text('\n'.join(lines)+'\n')


class VariationalCharges(TestCase):
    def test_independent_neutral_and_charged_heteronuclear_pair(self):
        term = model()
        c,o = term.atom_parameters[0],term.atom_parameters[2]
        r,cutoff = 6.,term.parameters[12]
        t = r/cutoff
        taper = (1.-t)**4*(1.+4.*t+10.*t*t+20.*t**3)
        derivative = -140.*t**3*(1.-t)**3/cutoff
        shield = (r**3+(c[6]*o[6])**-1.5)**(1./3.)
        coupling = 332.06371/23.02*taper/shield
        eta_c,eta_o = 2.*c[15],2.*o[15]
        difference = c[14]-o[14]
        denominator = eta_c+eta_o-2.*coupling
        state = State([81,103],[1.,1.],[(0.,0.,0.),(r,0.,0.)],[(0.,0.,0.)]*2,types=[1,3])
        for charge in (0.,1.):
            model_ = replace(term,total_charge=charge)
            expected = ((eta_o-coupling)*charge-difference)/denominator
            solution = model_.solve(state)
            self.assertAlmostEqual(solution.charges[0],expected,places=13)
            self.assertAlmostEqual(solution.charges[1],charge-expected,places=13)
            self.assertLess(solution.residual,1e-10)
        result = evaluate(state,[term])
        neutral = evaluate(state,[replace(term,equilibrate_charges=False)])
        expected_energy = -.5*23.02*difference*difference/denominator
        self.assertAlmostEqual(result.energy-neutral.energy,expected_energy,places=12)
        q = -difference/denominator
        expected_force = -q*q*332.06371*(derivative/shield-taper*r*r/shield**4)
        self.assertAlmostEqual(result.forces[0][0]-neutral.forces[0][0],expected_force,places=12)

    def test_fixed_charges_total_charge_and_saved_solution(self):
        term,state = model(),system()
        result = evaluate(state,[term])
        saved = replace(state,charges=result.charges)
        self.assertEqual(term.solve(saved).iterations,0)
        self.assertEqual(term.solve(saved).charges,result.charges)
        fixed = replace(term,equilibrate_charges=False)
        self.assertEqual(evaluate(saved,[fixed]),result)
        charged = replace(term,total_charge=.5)
        self.assertAlmostEqual(sum(charged.equilibrate(state)),.5,places=14)
        with self.assertRaises(ValueError):
            evaluate(state,[term,Coulomb()])
        with self.assertRaises(ValueError):
            evaluate(state,[term,model()])


class ReactiveDerivatives(TestCase):
    def test_completed_calculations_release_derivative_graphs(self):
        import gc
        from matterweave.differentiation import Scalar
        term,state = model(),system('hydrogen-bond')
        gc.collect()
        before = sum(isinstance(x,Scalar) for x in gc.get_objects())
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            for _ in range(5):
                evaluate(state,[term],virial=True)
                term.energy_components(state)
                term.bond_orders(state)
            after = sum(isinstance(x,Scalar) for x in gc.get_objects())
        finally:
            if was_enabled:
                gc.enable()
        self.assertEqual(after,before)

    def test_complete_coordinate_and_six_strain_derivatives(self):
        term = model()
        for name in ('water','co','carbon-dioxide','ethylene','hydrogen-bond'):
            state = system(name)
            actual = evaluate(state,[term],virial=True)
            for i,axis in product(range(len(state.ids)),range(3)):
                energies = []
                for sign in (-2,-1,1,2):
                    x = [list(row) for row in state.positions]
                    x[i][axis] += sign*1e-5
                    energies.append(evaluate(replace(state,positions=x),[term]).energy)
                derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/12e-5
                self.assertAlmostEqual(actual.forces[i][axis],-derivative,delta=2e-7)
            for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-2,-1,1,2):
                    x = [list(row) for row in state.positions]
                    for row in x:
                        row[b] += sign*1e-5*row[a]
                    energies.append(evaluate(replace(state,positions=x,cell=None),[term]).energy)
                derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/12e-5
                self.assertAlmostEqual(actual.virial[index],-derivative,delta=5e-7)

    def test_active_energy_families_and_bond_reporting(self):
        term = model()
        for name,components in (('carbon-dioxide',('penalty','conjugation3')),('ethylene',('torsion','conjugation4')),
                                ('hydrogen-bond',('hydrogen_bond',))):
            energies = term.energy_components(system(name))
            for component in components:
                self.assertGreater(abs(energies[component]),1e-8)
            self.assertAlmostEqual(sum(energies.values()),evaluate(system(name),[term]).energy,places=11)
        state = system()
        bonds = term.bond_orders(state)
        self.assertEqual({frozenset(row[:2]) for row in bonds},{frozenset((17,24)),frozenset((17,31))})
        self.assertTrue(all(row[2] > .3 for row in bonds))
        self.assertTrue(all(abs(row[2]-sum(row[3:])) < 1e-10 for row in bonds))

    def test_energy_scale_null_types_and_nonbonded_atom_controls(self):
        state,term = system(),model()
        actual = evaluate(state,[term],virial=True)
        scaled = evaluate(state,[replace(term,energy_scale=.1)],virial=True)
        self.assertEqual(actual.charges,scaled.charges)
        self.assertAlmostEqual(scaled.energy,.1*actual.energy,places=12)
        for x,y in zip(scaled.virial,actual.virial):
            self.assertAlmostEqual(x,.1*y,places=12)
        excluded = replace(term,type_elements=((1,'C'),(2,'H'),(3,'NULL')))
        state = State([7,11],[1.,1.],[(0.,0.,0.),(0.,0.,0.)],[(0.,0.,0.)]*2,types=[3,3])
        self.assertEqual(evaluate(state,[excluded]).energy,0.)
        isolated = State([7],[1.],[(0.,0.,0.)],[(0.,0.,0.)],types=[3])
        self.assertNotEqual(evaluate(isolated,[term]).energy,evaluate(isolated,[replace(term,enobonds=False)]).energy)


class CoefficientFiles(TestCase):
    def test_all_formats_control_overrides_and_embedded_run(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            control = root/'control'
            control.write_text('tabulate_long_range 10000\nnbrhood_cutoff 4.5\nhbond_cutoff 6\nq_err 1e-6\n')
            for name in ('cho','rdx','lg'):
                term = model(name)
                path = root/('ffield.'+name)
                write_field(path,term)
                self.assertEqual(ReaxFF.from_file(path,lgvdw=name == 'lg'),term)
                loaded = ReaxFF.from_file(path,control_file=control,lgvdw=name == 'lg',hbond_cutoff=5.)
                self.assertEqual((loaded.bond_cutoff,loaded.hbond_cutoff),(4.5,5.))
                spec = potential_spec(term)
                self.assertEqual(potential_from_spec(json.loads(json.dumps(spec))),term)
            term,state = model(),system()
            source = root/'run.json'
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                box=[26.]*3,types=state.types,potentials=[dict(style='reaxff',file='ffield.cho',control_file='control')],steps=0)))
            run = read_run(source)
            self.assertEqual(run.source_paths,(source.resolve(),(root/'ffield.cho').resolve(),control.resolve()))
            self.assertEqual(run.potentials[0].hbond_cutoff,6.)

    def test_readable_errors_and_unmapped_types(self):
        term = model()
        for options in (dict(parameters=()),dict(atom_parameters=()),dict(tolerance=0.),dict(max_iterations=0),
                        dict(lgvdw=True),dict(equilibrate_charges=1),dict(enobonds=0),dict(type_elements=((1,'Si'),))):
            with self.assertRaises(ValueError):
                replace(term,**options)
        with self.assertRaises(ValueError):
            evaluate(replace(system(),types=[99]*3),[term])
        with self.assertRaises(ValueError):
            evaluate(replace(system(),positions=[(0.,0.,0.)]*3),[term])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'ffield'
            for text in ('','comment\n1\n','comment\n-2\n'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    ReaxFF.from_file(path)
            write_field(path,term)
            original = path.read_text()
            path.write_text(original[:-30])
            with self.assertRaises(ValueError):
                ReaxFF.from_file(path)
            path.write_text(original)
            control = Path(tmp)/'control'
            control.write_text('unknown_parameter 1\n')
            with self.assertRaises(ValueError):
                ReaxFF.from_file(path,control_file=control)


@skipUnless(np is not None,'requires arrays extra')
class ReactiveRuns(TestCase):
    def test_scalar_array_minimization_and_restart(self):
        from matterweave import velocity_verlet
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        term,state = model(),system('hydrogen-bond')
        full = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
            potentials=[term],steps=6,dt=.00001,pressure=True))
        scalar = list(velocity_verlet(state,[term],.00001,6,virial=True))
        np.testing.assert_allclose(full[-1].forces,scalar[-1][1].forces,atol=2e-10,rtol=0.)
        self.assertLess(minimize(state,[term],MinimizationSettings(maxiter=3)).evaluation.energy,full[0].potential_energy)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'reaxff.npz'
            save_checkpoint(path,full[2])
            for a,b in zip(restart(path,steps=4,pressure=True),full[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.charges,b.charges)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_protocol_after_deleting_force_field_and_control(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import restart,save_checkpoint
        term,state = model(),system()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path,control,source,checkpoint = root/'ffield',root/'control',root/'run.json',root/'restart.npz'
            write_field(path,term)
            control.write_text('hbond_cutoff 6\nnbrhood_cutoff 4.5\n')
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                box=[26.]*3,types=state.types,dt=.00001,potentials=[dict(style='reaxff',file=path.name,
                    control_file=control.name)],stages=[dict(name='first',steps=3),dict(name='second',steps=3)])))
            frames = list(run_protocol(read_run(source)))
            save_checkpoint(checkpoint,frames[2])
            path.unlink()
            control.unlink()
            for a,b in zip(restart(checkpoint,steps=4),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.charges,b.charges)
                np.testing.assert_array_equal(a.forces,b.forces)

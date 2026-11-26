"""REBO radial limits, reacting coordination, spline derivatives and native runs."""

from dataclasses import replace
from itertools import product
import json
from math import cos,exp,pi,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import REBO,Cell,State,evaluate,MinimizationSettings,minimize,velocity_verlet
from matterweave.native import potential_from_spec,potential_spec
from matterweave.rebo_splines import _Hermite
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None


FIXTURE = Path(__file__).with_name('fixtures')/'rebo-coefficients.json'


def model(**kwargs):
    spec = json.loads(FIXTURE.read_text())
    spec.update(kwargs)
    return potential_from_spec(spec)


def cluster(kind='fractional'):
    if kind == 'dihedral':
        x = [(0.,0.,0.),(1.4,0.,0.),(-.7,1.2,0.),(-.7,-1.2,0.),(2.1,.8,1.),(2.1,-.8,-1.)]
        types = [1]*6
    elif kind == 'angular':
        x = [(0.,0.,0.),(1.4,0.,0.),(-1.4,0.,0.),(0.,1.4,0.),(0.,0.,1.4),(0.,-1.85,0.)]
        types = [1]*6
    else:
        x = [(0.,0.,0.),(1.85,.1,0.),(-.7,1.7,0.),(2.6,1.2,.3),(.5,-1.4,.2)]
        types = [1,1,1,2,2]
    return State(range(len(x)),[1.]*len(x),[tuple(a+4. for a in row) for row in x],
        [(0.,0.,0.)]*len(x),Cell([14.]*3),types=types)


def write_file(path,term):
    domains = (((0.,1.),(0.,1.)),)*2+(((0.,1.),(0.,1.),(0.,1.)),)*4
    c,g1,g2,h,gh = term.angular
    lines = ['# test hydrocarbon file','# REBO2 coefficients']+[str(v) for v in term.parameters]
    lines += ['5']+list(map(str,c))+[str(v) for table in (g1,g2) for row in table for v in row]
    lines += ['4']+list(map(str,h))+[str(v) for row in gh for v in row]
    for domain in domains:
        dimension = len(domain)
        lines += [str(2*dimension)]+[str(v) for row in domain for v in row]+['0.']*(4**dimension)
    path.write_text('\n'.join(lines)+'\n')
    return domains


class ReactivePhysics(TestCase):
    def test_independent_radial_pairs_inside_and_across_cutoff(self):
        term = model()
        coefficients = term.parameters
        for labels,index in (((1,1),0),((1,2),1),((2,2),2)):
            lo,hi = coefficients[index],coefficients[3+index]
            for r in (.8*lo,.5*(lo+hi),hi+.01):
                with self.subTest(labels=labels,r=r):
                    state = State([0,1],[1.,1.],[(0.,0.,0.),(r,0.,0.)],[(0.,0.,0.)]*2,types=labels)
                    result = evaluate(state,[term],virial=True)
                    if r >= hi:
                        self.assertEqual(result.energy,0.)
                        self.assertEqual(result.forces,((0.,0.,0.),)*2)
                        continue
                    t = max(0.,(r-lo)/(hi-lo))
                    fc = .5*(1.+cos(pi*t))
                    dfc = -.5*pi*sin(pi*t)/(hi-lo) if r > lo else 0.
                    q,alpha,a = coefficients[14+index],coefficients[17+index],coefficients[20+index]
                    b = coefficients[23+3*index:26+3*index]
                    beta = coefficients[32+3*index:35+3*index]
                    rep = a*(1.+q/r)*exp(-alpha*r)
                    attr = sum(v*exp(-d*r) for v,d in zip(b,beta))
                    derivative = a*exp(-alpha*r)*(-q/r**2-alpha*(1.+q/r))+sum(v*d*exp(-d*r) for v,d in zip(b,beta))
                    self.assertAlmostEqual(result.energy,fc*(rep-attr),places=12)
                    force = dfc*(rep-attr)+fc*derivative
                    self.assertAlmostEqual(result.forces[0][0],force,places=11)
                    self.assertAlmostEqual(result.virial[0],-r*force,places=11)

    def test_coordinate_and_strain_derivatives_for_fractional_and_dihedral_bonds(self):
        term = model()
        for name in ('fractional','dihedral','angular'):
            state = cluster(name)
            actual = evaluate(state,[term],virial=True)
            for i,axis in product(range(len(state.ids)),range(3)):
                energies = []
                for sign in (-1,1):
                    x = [list(row) for row in state.positions]
                    x[i][axis] += sign*1e-6
                    energies.append(evaluate(replace(state,positions=x),[term]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=2e-7)
            for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    x = [list(row) for row in state.positions]
                    for row in x:
                        row[b] += sign*1e-6*row[a]
                    energies.append(evaluate(replace(state,positions=x,cell=None),[term]).energy)
                self.assertAlmostEqual(actual.virial[index],-(energies[1]-energies[0])/2e-6,delta=8e-7)
            for axis in range(3):
                self.assertAlmostEqual(sum(row[axis] for row in actual.forces),0.,places=11)

    def test_periodic_images_rotation_permutation_and_null_types(self):
        term,state = model(),cluster('dihedral')
        initial = evaluate(state,[term],virial=True)
        shifted = [tuple(x+(14. if i%2 else 0.) for x in row) for i,row in enumerate(state.positions)]
        periodic = evaluate(replace(state,positions=shifted),[term],virial=True)
        for actual,expected in zip(periodic.forces,initial.forces):
            for a,b in zip(actual,expected):
                self.assertAlmostEqual(a,b,places=10)
        order = tuple(reversed(range(len(state.ids))))
        permuted = replace(state,positions=[state.positions[i] for i in order],types=[state.types[i] for i in order])
        changed = evaluate(permuted,[term],virial=True)
        self.assertAlmostEqual(changed.energy,initial.energy,places=11)
        rotated = replace(state,positions=[(row[1],-row[0],row[2]) for row in state.positions])
        result = evaluate(rotated,[term])
        for actual,expected in zip(result.forces,initial.forces):
            for a,b in zip(actual,(expected[1],-expected[0],expected[2])):
                self.assertAlmostEqual(a,b,places=10)
        excluded = model(type_elements=((1,'C'),(9,'NULL')))
        included = replace(state,types=[1]*5+[9])
        result = evaluate(included,[excluded])
        short = State(range(5),[1.]*5,state.positions[:5],state.velocities[:5],state.cell)
        self.assertEqual(result.energy,evaluate(short,[excluded]).energy)
        self.assertEqual(result.forces[-1],(0.,0.,0.))

    def test_continuity_when_a_bond_breaks(self):
        term = model()
        state = cluster('fractional')
        energies,forces = [],[]
        for separation in (1.99999,2.,2.00001):
            x = [list(row) for row in state.positions]
            x[1] = [x[0][0]+separation,x[0][1],x[0][2]]
            result = evaluate(replace(state,positions=x),[term])
            energies.append(result.energy)
            forces.append(result.forces[0])
        self.assertLess(max(energies)-min(energies),.001)
        self.assertLess(max(abs(a-b) for a,b in zip(forces[0],forces[-1])),.01)


class SplinesAndFiles(TestCase):
    def test_tensor_hermite_preserves_values_and_first_derivatives(self):
        # f=x^3+y^2+z and all mixed derivatives zero are exactly representable.
        values = {k:k[0]**3+k[1]**2+k[2] for k in product(range(2),repeat=3)}
        slopes = [{k:3*k[0]**2 for k in values},{k:2*k[1] for k in values},{k:1. for k in values}]
        from matterweave.differentiation import Scalar,reverse
        tape = []
        x = [Scalar(v,tape) for v in (.37,.61,.82)]
        result = _Hermite((2,2,2),values,slopes).at(x,((0.,1.),)*3)
        reverse(result)
        self.assertAlmostEqual(result.value,.37**3+.61**2+.82,places=14)
        for actual,expected in zip(x,(3*.37**2,2*.61,1.)):
            self.assertAlmostEqual(actual.gradient,expected,places=14)

    def test_file_parser_embedded_run_and_validation(self):
        term = model()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path,source = root/'CH.rebo',root/'run.json'
            domains = write_file(path,term)
            restored = REBO.from_file(path)
            self.assertEqual(restored,replace(term,spline_domains=domains))
            state = cluster()
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                box=[14.]*3,types=state.types,potentials=[dict(style='rebo',file=path.name)],steps=0)))
            self.assertEqual(read_run(source).potentials[0],restored)
            original = path.read_text()
            for text in ('',original.replace('# REBO2','# AIREBO'),original[:-100],original+'1\n'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    REBO.from_file(path)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(term)))),term)
        for changes in (dict(parameters=term.parameters[:-1]),dict(type_elements=((1,'Si'),)),
                        dict(type_elements=((1,None),)),dict(angular=()),dict(spline_domains=())):
            with self.assertRaises(ValueError):
                replace(term,**changes)
        with self.assertRaises(ValueError):
            evaluate(replace(cluster(),positions=[(0.,0.,0.)]*5),[term])
        with self.assertRaises(ValueError):
            evaluate(replace(cluster(),types=[9]*5),[term])


@skipUnless(np is not None,'requires arrays extra')
class ReactiveRuns(TestCase):
    def test_scalar_array_minimization_and_embedded_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        term,state = model(),cluster('dihedral')
        full = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
            potentials=[term],dt=.0001,steps=6,pressure=True))
        scalar = list(velocity_verlet(state,[term],.0001,6,virial=True))
        np.testing.assert_allclose(full[-1].forces,scalar[-1][1].forces,atol=2e-12,rtol=0.)
        relaxed = minimize(state,[term],MinimizationSettings(maxiter=5))
        self.assertLess(relaxed.evaluation.energy,full[0].potential_energy)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'rebo.npz'
            save_checkpoint(path,full[2])
            for a,b in zip(restart(path,steps=4,pressure=True),full[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

"""Spline-MEAM interpolation, independent angular-force oracle and native runs."""

from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,SplineMEAM,State,evaluate,minimize,MinimizationSettings,velocity_verlet
from matterweave.meam_spline import _Spline
from matterweave.native import potential_from_spec,potential_spec
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None


def curve(function,derivative,x=(0.,1.,2.,3.)):
    return (x,tuple(function(t) for t in x),derivative(x[0]),derivative(x[-1]))


def model():
    zero = curve(lambda r:0.,lambda r:0.)
    one = curve(lambda r:1.,lambda r:0.)
    quadratic = curve(lambda r:r*r,lambda r:2*r,(-4.,-2.,0.,2.,4.))
    angular = curve(lambda c:c,lambda c:1.,(-1.,0.,1.))
    return SplineMEAM(['X'],[zero],[zero],[quadratic],[one],[angular])


def alloy_model():
    pair = [curve(lambda r,k=k:k*(3-r)**2,lambda r,k=k:-2*k*(3-r)) for k in (.1,.2,.3)]
    density = [curve(lambda r,k=k:k*(3-r)**2,lambda r,k=k:-2*k*(3-r)) for k in (.1,.15)]
    radial = [curve(lambda r,k=k:k*(3-r)**2,lambda r,k=k:-2*k*(3-r)) for k in (.05,.08)]
    embedding = [curve(lambda r,k=k:k*r*r,lambda r,k=k:2*k*r,(-4.,-2.,0.,2.,4.)) for k in (.3,.7)]
    angular = [curve(lambda c,k=k:k*(c*c-.2*c+.5),lambda c,k=k:k*(2*c-.2),(-1.,0.,1.)) for k in (.1,.2,.3)]
    return SplineMEAM(['A','B'],pair,density,embedding,radial,angular)


def system():
    return State([0,1,2,3],[1.,2.,1.,1.5],[[1.,1.8,1.1],[1.1,1.,1.],[2.2,1.1,1.],[2.4,1.9,1.7]],
        [[.1,0.,0.],[0.,.1,0.],[0.,0.,.1],[-.1,0.,0.]],Cell([8.]*3))


def write_file(path,term,modern=True):
    lines = ['synthetic spline MEAM']
    if modern:
        lines.append('meam/spline '+str(len(term.elements))+' '+' '.join(term.elements))
    for name in ('pair','density','embedding','radial','angular'):
        for x,y,d0,d1 in getattr(term,name):
            if modern:
                lines.append('spline3eq')
            lines += [str(len(x)),f'{d0:.17g} {d1:.17g}']
            if not modern:
                lines.append('1 0 1 0')
            lines += [f'{a:.17g} {b:.17g} 123' for a,b in zip(x,y)]
    path.write_text('\n'.join(lines)+'\n')


class Splines(TestCase):
    def test_clamped_cubic_and_linear_endpoint_extrapolation(self):
        spline = _Spline(curve(lambda x:x**3,lambda x:3*x*x,(0.,.2,.7,1.3,2.)))
        for x in (0.,.1,.35,.7,1.,1.9,2.):
            value,derivative = spline.at(x)
            self.assertAlmostEqual(value,x**3,places=13)
            self.assertAlmostEqual(derivative,3*x*x,places=13)
        self.assertEqual(spline.at(-1.),(0.,0.))
        self.assertEqual(spline.at(3.),(20.,12.))
        straight = _Spline(((0.,2.),(1.,7.),3.,3.))
        self.assertEqual(straight.at(1.),(4.,3.))

    def test_bad_knots_and_files_are_readable_errors(self):
        for row in (([0.],[0.],0.,0.),([0.,0.],[0.,1.],0.,0.),([0.,1.],[0.,float('nan')],0.,0.)):
            with self.assertRaises(ValueError):
                _Spline(row)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.meam.spline'
            for modern in (False,True):
                write_file(path,model(),modern)
                self.assertEqual(SplineMEAM.from_file(path),model())
                text = path.read_text()
                for changed in ('',text[:-12],text+'42\n'):
                    path.write_text(changed)
                    with self.assertRaises(ValueError):
                        SplineMEAM.from_file(path)


class ManyBody(TestCase):
    def test_independent_right_triangle_energy_and_forces(self):
        state = State([0,1,2],[1.,1.,1.],[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],[[0.,0.,0.]]*3)
        result = evaluate(state,[model()],virial=True)
        self.assertAlmostEqual(result.energy,1.,places=14)
        for actual,expected in zip(result.forces,[(-1.,-1.,0.),(0.,1.,0.),(1.,0.,0.)]):
            for a,b in zip(actual,expected):
                self.assertAlmostEqual(a,b,places=14)
        self.assertAlmostEqual(sum(result.virial[:3]),0.,places=14)

    def test_coordinate_gradients_and_six_virials(self):
        state,term = system(),model()
        result = evaluate(state,[term],virial=True)
        for i,axis in product(range(4),range(3)):
            energy = []
            for sign in (-1,1):
                x = [list(v) for v in state.positions]
                x[i][axis] += sign*1e-6
                energy.append(evaluate(replace(state,positions=x),[term]).energy)
            self.assertAlmostEqual(result.forces[i][axis],-(energy[1]-energy[0])/2e-6,delta=2e-8)
        for index,(i,j) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energy = []
            for sign in (-1,1):
                h = sign*1e-6
                x = [tuple(v+h*row[j] if a == i else v for a,v in enumerate(row)) for row in state.positions]
                box,tilts = [8.]*3,[0.]*3
                if i == j:
                    box[i] *= 1+h
                else:
                    tilts[index-3] = 8*h
                energy.append(evaluate(replace(state,positions=x,cell=Cell(box,tilts)),[term]).energy)
            self.assertAlmostEqual(result.virial[index],-(energy[1]-energy[0])/2e-6,delta=2e-8)

    def test_mixed_species_all_five_functions_have_consistent_forces(self):
        state = replace(system(),types=[1,2,1,2])
        term = alloy_model()
        actual = evaluate(state,[term])
        for i,axis in product(range(4),range(3)):
            energy = []
            for sign in (-1,1):
                x = [list(row) for row in state.positions]
                x[i][axis] += sign*1e-6
                energy.append(evaluate(replace(state,positions=x),[term]).energy)
            self.assertAlmostEqual(actual.forces[i][axis],-(energy[1]-energy[0])/2e-6,delta=2e-8)

    def test_species_mapping_exclusions_and_symmetric_pair_order(self):
        term = model()
        zero = term.pair[0]
        # Three species with unique constant pair energies, in upper-triangle order.
        pair = [curve(lambda r,k=k:k,lambda r:0.) for k in (1.,2.,3.,4.,5.,6.)]
        term = SplineMEAM(['A','B','C'],pair,[zero]*3,[zero]*3,[zero]*3,[zero]*6,
                         type_elements=[(7,'A'),(4,'B'),(9,'C'),(11,'A'),(99,None)])
        original = State([0,1,2],[1.]*3,[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],[[0.,0.,0.]]*3,types=[7,4,9])
        self.assertEqual(evaluate(original,[term]).energy,2.+3.+5.)
        reverse = replace(original,ids=[2,1,0],positions=tuple(reversed(original.positions)),types=[9,4,11])
        self.assertEqual(evaluate(reverse,[term]).energy,10.)
        included = State([0,1,2,3],[1.]*4,original.positions+((0.,0.,0.),),[[0.,0.,0.]]*4,types=[7,4,9,99])
        self.assertEqual(evaluate(included,[term]).energy,10.)
        self.assertEqual(evaluate(included,[term]).forces[-1],(0.,0.,0.))

    def test_isolated_atom_zero_and_self_contained_spec(self):
        term = model()
        shifted = replace(term,embedding=[curve(lambda r:r*r+7.,lambda r:2*r,(-4.,-2.,0.,2.,4.))])
        state = State([0],[1.],[[0.,0.,0.]],[[0.,0.,0.]])
        self.assertEqual(evaluate(state,[shifted]).energy,0.)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(shifted)))),shifted)
        self.assertAlmostEqual(evaluate(system(),[term]).energy,evaluate(system(),[shifted]).energy,places=12)


@skipUnless(np is not None,'requires arrays extra')
class Dynamics(TestCase):
    def test_scalar_arrays_minimization_and_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        state,term = system(),model()
        full = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,potentials=[term],
                               dt=.0002,steps=8,pressure=True))
        scalar = list(velocity_verlet(state,[term],.0002,8,virial=True))
        np.testing.assert_allclose(full[-1].forces,scalar[-1][1].forces,atol=1e-13,rtol=0)
        relaxed = minimize(state,[term],MinimizationSettings(maxiter=4))
        self.assertLess(relaxed.evaluation.energy,full[0].potential_energy)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'meam.npz'
            save_checkpoint(path,full[3])
            for a,b in zip(restart(path,steps=5,pressure=True),full[3:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_file_coefficients_survive_protocol_restart(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        state = system()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            table,source,path = root/'potential.meam.spline',root/'run.json',root/'run.npz'
            write_file(table,model())
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                box=[8.]*3,potentials=[dict(style='meam_spline',file=table.name)],stages=[
                    dict(name='first',steps=4),dict(name='second',steps=4)])))
            run = read_run(source)
            full = list(run_protocol(run))
            save_checkpoint(path,full[2])
            table.unlink()
            for a,b in zip(restart(path,steps=6),full[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)

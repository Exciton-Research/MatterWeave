"""CHARMM energy gradients, switching, Urey-Bradley and weighted 1-4 terms."""

from dataclasses import replace
from itertools import product
import json
from math import pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,CharmmDihedrals,CharmmLennardJones,State,TypedImpropers,
                         UreyBradleyAngles,evaluate)
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


PAIRS = [(1,1,.4,.9,.2,.8),(2,2,.3,1.1,.15,.95)]


def state():
    return State([0,1,2,3],[1,2,1,2],[[1.,1.8,1.1],[1.1,1.,1.],[2.2,1.1,1.],[2.4,1.9,1.7]],
                 [[.1,0,0],[0,.1,0],[0,0,.1],[-.1,0,0]],Cell([8]*3),types=[1,2,1,2],charges=[1,-1,.5,-.5])


def models():
    return [CharmmLennardJones(PAIRS,inner=1.1,cutoff=2.5),
            UreyBradleyAngles([(0,1,2,1),(1,2,3,2)],[(1,3.,1.2,4.,1.6),(2,0.,2.,.7,1.4)]),
            CharmmDihedrals([(0,1,2,3,1),(0,1,2,3,2)],[(1,.8,2,.3,.5),(2,.2,3,pi,.5)],PAIRS),
            TypedImpropers([(0,1,2,3,2)],[(2,2.,.4)])]


class Forces(TestCase):
    def test_energy_gradients(self):
        original = state()
        for model in models():
            actual = evaluate(original,[model],virial=True)
            for axis in range(3):
                self.assertAlmostEqual(sum(f[axis] for f in actual.forces),0.,delta=1e-12)
            for i,axis in product(range(4),range(3)):
                energies = []
                for sign in (-1,1):
                    positions = [list(row) for row in original.positions]
                    positions[i][axis] += sign*1e-6
                    energies.append(evaluate(replace(original,positions=positions),[model]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(energies[1]-energies[0])/2e-6,
                                       delta=2e-6,msg=type(model).__name__)

    def test_six_virials(self):
        original = state()
        for model in models():
            actual = evaluate(original,[model],virial=True)
            for index,(i,j) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    h = sign*1e-6
                    positions = [tuple(value+h*row[j] if a == i else value for a,value in enumerate(row))
                                 for row in original.positions]
                    lengths,tilts = [8.]*3,[0.]*3
                    if i == j:
                        lengths[i] *= 1+h
                    else:
                        tilts[index-3] = 8*h
                    energies.append(evaluate(replace(original,positions=positions,cell=Cell(lengths,tilts)),[model]).energy)
                self.assertAlmostEqual(actual.virial[index],-(energies[1]-energies[0])/2e-6,delta=2e-6)

    def test_pair_switch_is_continuous(self):
        model = CharmmLennardJones([(1,1,.4,1.,.2,.9)],inner=1.5,cutoff=2.5)
        original = State([0,1],[1,1],[[0,0,0],[1,0,0]],[[0,0,0]]*2)
        for radius in (1.5,2.5):
            minus = evaluate(replace(original,positions=[[0,0,0],[radius-1e-8,0,0]]),[model])
            plus = evaluate(replace(original,positions=[[0,0,0],[radius+1e-8,0,0]]),[model])
            self.assertAlmostEqual(minus.energy,plus.energy,delta=2e-8)
            self.assertAlmostEqual(minus.forces[1][0],plus.forces[1][0],delta=2e-7)

    def test_weighted_one_four_uses_distinct_lj_coefficients(self):
        original = state()
        model = CharmmDihedrals([(0,1,2,3,1)],[(1,0.,1,0.,.5)],PAIRS)
        delta = original.displacement(0,3)
        radius = sqrt(sum(d*d for d in delta))
        epsilon,sigma = sqrt(.2*.15),(.8+.95)/2
        q = (sigma/radius)**6
        bare = original.charges[0]*original.charges[3]/radius
        self.assertAlmostEqual(evaluate(original,[model]).energy,.5*(4*epsilon*q*(q-1)+bare),places=14)
        zero = replace(model,coefficients=[(1,0.,1,0.,0.)])
        self.assertEqual(evaluate(original,[zero]).energy,0.)

    def test_near_planar_improper_remains_an_energy_gradient(self):
        from math import cos,sin
        from matterweave import HarmonicImpropers
        model = HarmonicImpropers([(0,1,2,3)],2.,0.)
        for phi in (-1e-4,0.,1e-4):
            original = State(range(4),[1]*4,[[0,1,0],[0,0,0],[1,0,0],[1,cos(phi),sin(phi)]],[[0,0,0]]*4)
            actual = evaluate(original,[model])
            self.assertAlmostEqual(actual.energy,phi**2,delta=1e-18)
            h,energies = 1e-7,[]
            for sign in (-1,1):
                x = [list(row) for row in original.positions]
                x[3][2] += sign*h
                energies.append(evaluate(replace(original,positions=x),[model]).energy)
            self.assertAlmostEqual(actual.forces[3][2],-(energies[1]-energies[0])/(2*h),delta=1e-12)

    def test_self_contained_coefficients_and_invalid_duplicates(self):
        for model in models():
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)
        with self.assertRaisesRegex(ValueError,'duplicate CHARMM'):
            CharmmDihedrals([(0,1,2,3,1),(3,2,1,0,1)],[(1,1.,1,0.,.5)],PAIRS)
        with self.assertRaises(ValueError):
            CharmmLennardJones(PAIRS,inner=2.5,cutoff=2.5)

    def test_zero_one_four_epsilon_skips_extreme_repulsion(self):
        model = CharmmDihedrals([(0,1,2,3,1)],[(1,0.,1,0.,1.)],[(1,1,1.,1.,0.,1.)])
        for separation in (0.,1e-60):
            original = State(range(4),[1]*4,[[0,0,0],[1,0,0],[1,1,0],[0,0,separation]],[[0,0,0]]*4)
            result = evaluate(original,[model],virial=True)
            self.assertEqual(result.energy,0.)
            self.assertTrue(all(v == 0. for row in result.forces for v in row))


@skipUnless(np is not None,'requires arrays extra')
class Execution(TestCase):
    def test_scalar_array_pairs_and_exact_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        original = state()
        pair = models()[0]
        tally = [0.]*6
        scalar = pair._scalar(original,tally)
        vector = evaluate(original,[pair],virial=True)
        np.testing.assert_allclose(scalar.forces,vector.forces,atol=1e-13,rtol=0)
        np.testing.assert_allclose(tally,vector.virial,atol=1e-13,rtol=0)
        self.assertAlmostEqual(scalar.energy,vector.energy,places=13)
        frames = list(periodic_md(original.positions,original.velocities,original.cell,masses=original.masses,
            types=original.types,charges=original.charges,potentials=models(),dt=.0005,steps=8,pressure=True))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'charmm.npz'
            save_checkpoint(path,frames[3])
            actual = list(restart(path,steps=5,pressure=True))
        self.assertEqual(len(actual),len(frames[3:]))
        for first,second in zip(actual,frames[3:]):
            np.testing.assert_array_equal(first.positions,second.positions)
            np.testing.assert_array_equal(first.forces,second.forces)
            self.assertEqual(first.pressure_tensor,second.pressure_tensor)

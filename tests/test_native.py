"""Analytic derivatives, geometry invariants and native execution paths."""

from dataclasses import replace
from itertools import product
from math import pi, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import (Buckingham, Cell, CosineAngles, Coulomb, Ewald, FENEBonds,
    HarmonicImpropers, LennardJones, Morse, MorseBonds, OPLSDihedrals, SoftPair,
    SpecialBonds, State, TypedAngles, TypedBonds, TypedDihedrals, Yukawa, evaluate, velocity_verlet,
    StillingerWeber, Tersoff)

try:
    import numpy as np
except ImportError:
    np = None


def system(cell=None):
    return State([0,1,2,3], [1.,2.,1.,1.5],
        [[1.,1.8,1.1], [1.1,1.,1.], [2.2,1.1,1.], [2.4,1.9,1.7]],
        [[.1,0.,0.], [0.,.1,0.], [0.,0.,.1], [-.1,0.,0.]],
        cell or Cell([8.,8.,8.]), charges=[1.,-1.,.5,-.5])


def native_models():
    return [Morse(), Buckingham(), Yukawa(), SoftPair(), Coulomb(), Coulomb(method='debye', kappa=.7),
            Coulomb(method='dsf'), Ewald(cutoff=2.5, kmax=4), FENEBonds([(0,1),(1,2)], maximum=2.),
            MorseBonds([(0,1),(1,2)]), CosineAngles([(0,1,2)]),
            OPLSDihedrals([(0,1,2,3)], [1.,-.2,.3,.4]),
            HarmonicImpropers([(0,1,2,3)], 2., .3),
            TypedBonds([(0,1,1),(1,2,2)], [(1,2.,.9),(2,5.,1.2)]),
            TypedAngles([(0,1,2,1),(1,2,3,2)], [(1,3.,1.2),(2,5.,2.)]),
            TypedDihedrals([(0,1,2,3,7)], [(7,[(1.,2,.3)])]),
            StillingerWeber(epsilon=1.,sigma=1.,a=2.),
            Tersoff(A=10.,B=5.,lambda1=2.,lambda2=1.,n=1.,beta=.1,c=1.,d=1.,h=-.3,
                    lambda3=.2,R=2.,D=.3)]


class NativeForces(TestCase):
    def test_energy_gradient_and_momentum(self):
        state = system()
        for model in native_models():
            actual = evaluate(state, [model], virial=True)
            for axis in range(3):
                self.assertAlmostEqual(sum(f[axis] for f in actual.forces), 0., places=11)
            for i, axis in product(range(4), range(3)):
                h = 1e-6
                energies = []
                for sign in (-1,1):
                    x = [list(row) for row in state.positions]
                    x[i][axis] += sign*h
                    energies.append(evaluate(replace(state, positions=x), [model]).energy)
                gradient = -(energies[1]-energies[0])/(2*h)
                self.assertAlmostEqual(actual.forces[i][axis], gradient, delta=2e-6,
                                       msg=f'{model}: particle {i}, axis {axis}')

    def test_virial_is_cell_derivative(self):
        state = system()
        for model in native_models():
            result = evaluate(state, [model], virial=True)
            for axis in range(3):
                h, energies = 1e-6, []
                for sign in (-1,1):
                    scale = 1+sign*h
                    box = list(state.cell.lengths)
                    box[axis] *= scale
                    x = [tuple(v*scale if a == axis else v for a,v in enumerate(row)) for row in state.positions]
                    energies.append(evaluate(replace(state, positions=x, cell=Cell(box)), [model]).energy)
                self.assertAlmostEqual(result.virial[axis], -(energies[1]-energies[0])/(2*h), delta=3e-6,
                                       msg=str(model))

    def test_electrostatic_pair_and_self_conventions(self):
        state = State([0,1], [1.,1.], [[0.,0.,0.],[2.,0.,0.]], [[0.,0.,0.]]*2, charges=[2.,-3.])
        result = evaluate(state, [Coulomb(cutoff=3., dielectric=2.)])
        self.assertEqual(result.energy, -1.5)
        self.assertEqual(result.forces[1][0], -.75)
        neutral = replace(state, charges=[0.,0.], positions=[[0.,0.,0.]]*2)
        self.assertEqual(evaluate(neutral, [Coulomb()]).energy, 0.)

    def test_shear_virial(self):
        state = system()
        for model in native_models():
            result = evaluate(state,[model],virial=True)
            energies = []
            for sign in (-1,1):
                shear = sign*1e-6
                x = [(a+shear*b,b,c) for a,b,c in state.positions]
                energies.append(evaluate(replace(state,positions=x,
                    cell=Cell(state.cell.lengths,[shear*8.,0.,0.])),[model]).energy)
            self.assertAlmostEqual(result.virial[3],-(energies[1]-energies[0])/2e-6,delta=3e-6,msg=str(model))

    def test_ewald_madelung_and_neutrality(self):
        state = State([0,1], [1.,1.], [[0.,0.,0.],[1.,1.,1.]], [[0.,0.,0.]]*2,
                      Cell([2.,2.,2.]), charges=[1.,-1.])
        actual = evaluate(state, [Ewald(cutoff=1., alpha=3., kmax=12)], virial=True)
        self.assertAlmostEqual(actual.energy, -1.76267477307099/sqrt(3), delta=2e-11)
        self.assertLess(max(abs(f) for row in actual.forces for f in row), 1e-12)
        with self.assertRaisesRegex(ValueError, 'neutrality'):
            evaluate(replace(state, charges=[1.,0.]), [Ewald(cutoff=1.)])

    def test_special_electrostatic_weights(self):
        state = system()
        full = evaluate(state, [Coulomb()])
        special = SpecialBonds([(0,1)], [1.,1.,1.], [0.,1.,1.])
        excluded = evaluate(state, [Coulomb(special_bonds=special)])
        r = sqrt(sum(d*d for d in state.displacement(0,1)))
        self.assertAlmostEqual(excluded.energy, full.energy-state.charges[0]*state.charges[1]/r)

    def test_ewald_exclusion_outside_real_cutoff(self):
        state = system()
        special = SpecialBonds([(0,2)],[1.,1.,1.],[0.,1.,1.])
        model = Ewald(cutoff=.5,kmax=4)
        full = evaluate(state,[model],virial=True)
        excluded = evaluate(state,[replace(model,special_bonds=special)],virial=True)
        radius = sqrt(sum(d*d for d in state.displacement(0,2)))
        bare = state.charges[0]*state.charges[2]/radius
        self.assertAlmostEqual(excluded.energy,full.energy-bare,places=13)
        nonneutral = replace(state,charges=[1.,0.,0.,0.])
        actual = evaluate(nonneutral,[replace(model,neutralizing_background=True)],virial=True)
        self.assertTrue(all(abs(v) < 1e-13 for row in actual.forces for v in row))

    def test_zero_lj_species(self):
        from matterweave import LennardJonesMixture
        state = replace(system(),positions=[[0.,0.,0.]]*4)
        self.assertEqual(evaluate(state,[LennardJones(epsilon=0.)]).energy,0.)
        model = LennardJonesMixture([(1,1,0.,1.,2.5)])
        self.assertEqual(evaluate(state,[model]).energy,0.)


class Geometry(TestCase):
    def test_skew_minimum_image_matches_lattice_search(self):
        cell = Cell([3.,4.,5.], [1.4,-1.2,1.7])
        for delta in ((1.7,2.1,2.7), (9.2,-7.7,8.5), (-2.1,.1,1.2)):
            actual = cell.minimum_image(delta)
            expected = min((tuple(d-shift for d,shift in zip(delta,cell.cartesian(n)))
                           for n in product(range(-5,6), repeat=3)), key=lambda v: sum(d*d for d in v))
            self.assertAlmostEqual(sum(d*d for d in actual), sum(d*d for d in expected), places=12)
            fractional = cell.fractional(delta)
            for a,b in zip(cell.cartesian(fractional), delta):
                self.assertAlmostEqual(a,b,places=13)

    def test_partial_periodicity(self):
        cell = Cell([8.,8.,8.], periodic=[True,False,True])
        self.assertEqual(cell.minimum_image((9.,9.,9.)), (1.,9.,1.))


@skipUnless(np is not None, 'requires arrays extra')
class Execution(TestCase):
    def test_native_backend_and_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint
        for cell in (Cell([8.,8.,8.]), Cell([8.,8.,8.], [1.,-.5,.6]),
                     Cell([8.,8.,8.], periodic=[True,False,True])):
            state = system(cell)
            terms = [p for p in native_models() if all(cell.periodic) or not isinstance(p,Ewald)]
            # A stiff FENE core requires a smaller step for this geometry.
            direct = list(velocity_verlet(state, terms, .0002, 4, virial=True))
            actual = list(periodic_md(state.positions, state.velocities, cell, masses=state.masses,
                charges=state.charges, types=state.types, potentials=terms, dt=.0002, steps=4, pressure=True))
            for frame,(expected, force) in zip(actual,direct):
                np.testing.assert_allclose(frame.positions, expected.positions, rtol=0., atol=2e-15)
                np.testing.assert_allclose(frame.forces, force.forces, rtol=0., atol=1e-10)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'native.npz'
                save_checkpoint(path,actual[2])
                for frame,expected in zip(restart(path,steps=2,pressure=True),actual[2:]):
                    np.testing.assert_array_equal(frame.positions,expected.positions)
                    np.testing.assert_array_equal(frame.forces,expected.forces)
                    np.testing.assert_array_equal(frame.charges,expected.charges)
                    self.assertEqual(frame.pressure_tensor, expected.pressure_tensor)

    def test_general_cell_with_optimized_models(self):
        from matterweave.array_md import periodic_md
        state = system(Cell([8.,8.,8.], [1.,-.5,.6]))
        term = LennardJones(skin=.3)
        direct = list(velocity_verlet(state,[term],.001,5))
        frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
                      model=term,dt=.001,steps=5))
        for actual,(expected,_) in zip(frames,direct):
            np.testing.assert_allclose(actual.positions,expected.positions,atol=1e-14,rtol=0)

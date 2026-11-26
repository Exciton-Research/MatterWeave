"""Particle-mesh forces, stress, convergence and completed simulation paths."""

from dataclasses import replace
from itertools import product
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,Ewald,IsotropicNPT,NoseHoover,PPPM,SpecialBonds,State,evaluate
from matterweave.native import potential_from_spec,potential_spec
from matterweave.runfile import _parse

try:
    import numpy as np
except ImportError:
    np = None


def state(cell=None):
    return State([17,-4,61,3],[1.,2.,1.,1.5],
        [[1.,1.8,1.1],[1.1,1.,1.],[2.2,1.1,1.],[2.4,1.9,1.7]],
        [[.1,0.,0.],[0.,.1,0.],[0.,0.,.1],[-.1,0.,0.]],
        cell or Cell([8,8,8]),charges=[1.,-1.,.5,-.5])


class Parameters(TestCase):
    def test_invalid_mesh_and_solver_parameters(self):
        for settings in (dict(mesh=[4,4]),dict(mesh=[8,True,8]),dict(mesh=[8,2,8]),
                         dict(mesh=[8.,8,8]),dict(order=1),dict(order=9),dict(order=True),
                         dict(alpha=0),dict(skin=-1),dict(differentiation='finite'),
                         dict(neutralizing_background=1)):
            with self.assertRaises(ValueError):
                PPPM(**settings)

    def test_specification_roundtrip(self):
        model = PPPM(mesh=[24,32,40],order=5,special_bonds=SpecialBonds([(0,1)],[1]*3,[0,.5,1]),
                     differentiation='ik',skin=.4)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)


@skipUnless(np is not None,'requires arrays extra')
class Forces(TestCase):
    def test_mesh_convergence_against_direct_ewald(self):
        for cell in (Cell([8]*3),Cell([8]*3,[1.,-.5,.6])):
            system = state(cell)
            direct = evaluate(system,[Ewald(cutoff=3.,kmax=12)],virial=True)
            coarse = evaluate(system,[PPPM(mesh=[12]*3)],virial=True)
            for differentiation in ('analytic','ik'):
                fine = evaluate(system,[PPPM(mesh=[48]*3,differentiation=differentiation)],virial=True)
                self.assertLess(abs(fine.energy-direct.energy),2e-8)
                self.assertLess(np.max(abs(np.array(fine.forces)-direct.forces)),2e-7)
                self.assertLess(np.max(abs(np.array(fine.virial)-direct.virial)),2e-7)
                self.assertLess(np.max(abs(np.array(fine.forces)-direct.forces)),
                                np.max(abs(np.array(coarse.forces)-direct.forces))/100)
                if differentiation == 'ik':
                    np.testing.assert_allclose(np.sum(fine.forces,axis=0),0,atol=1e-14)

    def test_analytic_energy_derivative_all_orders(self):
        system = state(Cell([8]*3,[1.,-.5,.6]))
        for order in range(3,9):
            model = PPPM(mesh=(17,18,19),order=order)
            actual = evaluate(system,[model])
            for i,axis in ((0,0),(1,1),(2,2)):
                energies = []
                for sign in (-1,1):
                    positions = np.array(system.positions)
                    positions[i,axis] += sign*1e-6
                    energies.append(evaluate(replace(system,positions=positions),[model]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=2e-9)

    def test_all_six_virials_are_cell_derivatives(self):
        system = state(Cell([8]*3,[1.,-.5,.6]))
        h = np.array(system.cell.vectors)
        for differentiation in ('analytic','ik'):
            model = PPPM(mesh=(17,18,19),order=5,differentiation=differentiation)
            actual = evaluate(system,[model],virial=True)
            for index,(i,j) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    transform = np.eye(3)
                    transform[j,i] += sign*1e-6
                    basis = h @ transform
                    cell = Cell(basis.diagonal(),[basis[1,0],basis[2,0],basis[2,1]])
                    positions = np.array(system.positions) @ transform
                    energies.append(evaluate(replace(system,positions=positions,cell=cell),[model]).energy)
                self.assertAlmostEqual(actual.virial[index],-(energies[1]-energies[0])/2e-6,delta=2e-9)

    def test_madelung_and_periodic_images(self):
        system = State([0,1],[1,1],[[0,0,0],[1,1,1]],[[0,0,0]]*2,Cell([2]*3),charges=[1,-1])
        model = PPPM(cutoff=1.,alpha=3.,mesh=[64]*3,order=8)
        actual = evaluate(system,[model])
        self.assertAlmostEqual(actual.energy,-1.76267477307099/sqrt(3),delta=1e-9)
        moved = replace(system,positions=[[6,-4,2],[-3,7,-5]])
        translated = evaluate(moved,[model])
        np.testing.assert_allclose(translated.forces,actual.forces,atol=2e-14)
        self.assertAlmostEqual(translated.energy,actual.energy,places=14)

    def test_exclusions_background_and_zero_charges(self):
        system = state()
        special = SpecialBonds([(17,61)],[1]*3,[0,1,1])
        model = PPPM(cutoff=.5,mesh=[24]*3,dielectric=2.)
        full = evaluate(system,[model],virial=True)
        excluded = evaluate(system,[replace(model,special_bonds=special)],virial=True)
        delta = np.array(system.displacement(0,2))
        radius = np.linalg.norm(delta)
        bare = system.charges[0]*system.charges[2]/(2*radius)
        self.assertAlmostEqual(excluded.energy,full.energy-bare,places=14)
        np.testing.assert_allclose(np.array(excluded.forces)[0]-full.forces[0],-bare*delta/radius**2,atol=1e-14)
        nonneutral = replace(system,charges=[1,0,0,0])
        with self.assertRaisesRegex(ValueError,'neutrality'):
            evaluate(nonneutral,[model])
        background = replace(model,neutralizing_background=True)
        direct = Ewald(cutoff=.5,kmax=12,dielectric=2.,neutralizing_background=True)
        self.assertAlmostEqual(evaluate(nonneutral,[background]).energy,evaluate(nonneutral,[direct]).energy,delta=2e-7)
        zero = replace(system,charges=[0]*4,positions=[[0,0,0]]*4)
        self.assertEqual(evaluate(zero,[model]).energy,0.)
        with self.assertRaisesRegex(ValueError,'overlap'):
            evaluate(replace(zero,charges=[1,-1,0,0]),[model])
        with self.assertRaisesRegex(ValueError,'fully periodic'):
            evaluate(replace(system,cell=Cell([8]*3,periodic=[True,False,True])),[model])

    def test_cached_real_neighbors_after_motion_and_cell_change(self):
        system = state()
        cached = PPPM(cutoff=1.1,mesh=[16]*3,skin=.4)
        for move in (0.,.05,.15,.4,.41):
            positions = np.array(system.positions)
            positions[2,0] -= move
            moved = replace(system,positions=positions)
            actual = evaluate(moved,[cached],virial=True)
            expected = evaluate(moved,[replace(cached,skin=0.)],virial=True)
            np.testing.assert_array_equal(actual.forces,expected.forces)
            self.assertEqual(actual.energy,expected.energy)
        changed = replace(system,cell=Cell([9]*3))
        self.assertEqual(evaluate(changed,[cached]),evaluate(changed,[replace(cached,skin=0.)]))


@skipUnless(np is not None,'requires arrays extra')
class Dynamics(TestCase):
    def test_checkpoint_continuation_nve_nvt_npt(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        system = state()
        for ensemble in ({},{'nvt':NoseHoover(.1,.2)},
                         {'npt':IsotropicNPT(.1,.01,.2,1.)}):
            model = PPPM(mesh=[16]*3)
            full = list(periodic_md(system.positions,system.velocities,system.cell,masses=system.masses,
                charges=system.charges,potentials=[model],steps=10,dt=.001,pressure=True,**ensemble))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'mesh.npz'
                save_checkpoint(path,full[4])
                actual = list(restart(path,steps=6,pressure=True))
            self.assertEqual(len(actual),7)
            for first,second in zip(actual,full[4:]):
                np.testing.assert_array_equal(first.positions,second.positions)
                np.testing.assert_array_equal(first.velocities,second.velocities)
                np.testing.assert_array_equal(first.forces,second.forces)
                self.assertEqual(first.potential_energy,second.potential_energy)
                self.assertEqual(first.pressure_tensor,second.pressure_tensor)

    def test_energy_conservation_and_timestep(self):
        from matterweave.array_md import periodic_md
        system = state()
        errors = []
        for dt,steps in ((.004,50),(.002,100)):
            frames = list(periodic_md(system.positions,system.velocities,system.cell,masses=system.masses,
                charges=system.charges,potentials=[PPPM(mesh=[16]*3)],dt=dt,steps=steps))
            energies = [f.potential_energy+f.kinetic_energy for f in frames]
            errors.append(max(abs(e-energies[0]) for e in energies))
        self.assertLess(errors[1],errors[0]/3.5)

    def test_runfile_native_composition(self):
        run = _parse(dict(version=1,positions=[[1,1,1],[2,1,1]],charges=[1,-1],box=[8]*3,
            special_bonds=dict(coul=[0,.5,1],bonds=[[0,1]]),
            potentials=[dict(style='pppm',mesh=[16,20,24],order=5,differentiation='ik')]))
        self.assertEqual(run.potentials[0].special_bonds.coul,(0.,.5,1.))
        self.assertTrue(np.isfinite(evaluate(run.state,run.potentials).energy))

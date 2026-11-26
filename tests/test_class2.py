"""Class II molecular energies, cross derivatives and imported force fields."""

from dataclasses import replace
from itertools import product
import json
import csv
import io
from math import pi,sqrt
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,Class2Angles,Class2Bonds,Class2Dihedrals,Class2Impropers,
                         Class2LennardJones,SpecialBonds,State,evaluate,velocity_verlet)
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def state():
    return State(range(4),[1.,2.,1.,2.],[[1.,1.8,1.1],[1.1,1.,1.],[2.2,1.1,1.],[2.4,1.9,1.7]],
                 [[.1,0.,0.],[0.,.1,0.],[0.,0.,.1],[-.1,0.,0.]],Cell([8.]*3),types=[1,2,1,2])


def models():
    return [Class2Bonds([(0,1,1),(1,2,2),(2,3,1)],[(1,1.,3.,-.4,.2),(2,1.1,2.,.3,.1)]),
        Class2Angles([(0,1,2,1),(3,2,1,2)],[(1,1.8,2.,-.3,.15),(2,1.6,1.,.2,.12)],
            bond_bond=[(1,.3,1.,1.1),(2,-.2,.9,1.2)],bond_angle=[(1,.2,-.1,1.,1.1),(2,.15,.3,.9,1.2)]),
        Class2Dihedrals([(0,1,2,3,1)],[(1,.2,.3,.15,-.4,.05,.2)],
            middle_bond_torsion=[(1,.2,-.1,.15,1.1)],end_bond_torsion=[(1,.1,-.2,.3,-.1,.15,.05,1.,1.2)],
            angle_torsion=[(1,.1,.2,-.1,.15,-.2,.25,1.8,1.6)],angle_angle_torsion=[(1,.3,1.9,1.7)],
            bond_bond13=[(1,-.2,1.,1.2)]),
        Class2Impropers([(0,1,2,3,1)],[(1,.8,.15)],angle_angle=[(1,.2,-.1,.3,1.8,1.6,1.4)])]


class Forces(TestCase):
    def test_analytic_pair_minimum_sixthpower_mixing_and_cutoffs(self):
        original = State([0,1],[1.,1.],[[1.2,0.,0.],[0.,0.,0.]],[[0.]*3]*2)
        model = Class2LennardJones([(1,1,.4,1.2,3.)])
        result = evaluate(original,[model])
        self.assertAlmostEqual(result.energy,-.4,places=14)
        self.assertEqual(result.forces,((0.,0.,0.),(0.,0.,0.)))
        mixed = Class2LennardJones([(1,1,.4,1.,2.5),(2,2,.2,1.3,3.)],mix='arithmetic')
        epsilon = 2*sqrt(.4*.2)*1.3**3/(1+1.3**6)
        sigma = ((1+1.3**6)/2)**(1/6)
        self.assertAlmostEqual(mixed._parameters[1,2][0],epsilon,places=14)
        self.assertAlmostEqual(mixed._parameters[1,2][1],sigma,places=14)
        self.assertEqual(mixed._parameters[1,2][2],2.75)
        typed = replace(original,types=[1,2])
        expected = epsilon*(2*(sigma/1.2)**9-3*(sigma/1.2)**6)
        self.assertAlmostEqual(evaluate(typed,[mixed]).energy,expected,places=14)
        for mode in ('none','energy_shift','force_shift'):
            term = replace(mixed,cutoff_mode=mode)
            actual = evaluate(typed,[term],virial=True)
            minus = replace(typed,positions=[[1.2-1e-6,0.,0.],[0.,0.,0.]])
            plus = replace(typed,positions=[[1.2+1e-6,0.,0.],[0.,0.,0.]])
            derivative = (evaluate(plus,[term]).energy-evaluate(minus,[term]).energy)/2e-6
            self.assertAlmostEqual(actual.forces[0][0],-derivative,delta=1e-8)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(term)))),term)
        shifted = replace(model,cutoff_mode='force_shift')
        near = replace(original,positions=[[3.-1e-8,0.,0.],[0.,0.,0.]])
        self.assertAlmostEqual(evaluate(near,[shifted]).forces[0][0],0.,delta=1e-8)
        zero = replace(model,coefficients=[(1,1,0.,1.,3.)])
        overlap = replace(original,positions=[[0.,0.,0.]]*2)
        self.assertEqual(evaluate(overlap,[zero]).energy,0.)
        excluded = replace(model,special_bonds=SpecialBonds([(0,1)],lj=(0.,0.,0.)))
        self.assertEqual(evaluate(overlap,[excluded]).energy,0.)
        with self.assertRaisesRegex(ValueError,'overlap'):
            evaluate(overlap,[model])
        # The reusable neighbor list must retain physical results in a
        # changing cell; it is not part of serialized force-field parameters.
        cached = replace(mixed,skin=.3)
        self.assertEqual(evaluate(typed,[cached]),evaluate(typed,[mixed]))
        changed = replace(typed,cell=Cell([8.]*3,[.2,-.1,.15]))
        self.assertEqual(evaluate(changed,[cached]),evaluate(changed,[mixed]))

    def test_cartesian_gradients_and_six_cell_derivatives(self):
        original = state()
        for model in models():
            actual = evaluate(original,[model],virial=True)
            for axis in range(3):
                self.assertAlmostEqual(sum(row[axis] for row in actual.forces),0.,delta=1e-12)
            for i,axis in product(range(4),range(3)):
                energies = []
                for sign in (-1,1):
                    positions = [list(row) for row in original.positions]
                    positions[i][axis] += sign*1e-6
                    energies.append(evaluate(replace(original,positions=positions),[model]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=2e-7)
            for index,(i,j) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    h = sign*1e-6
                    x = [tuple(value+h*row[j] if a == i else value for a,value in enumerate(row)) for row in original.positions]
                    lengths,tilts = [8.]*3,[0.]*3
                    if i == j:
                        lengths[i] *= 1+h
                    else:
                        tilts[index-3] = 8*h
                    energies.append(evaluate(replace(original,positions=x,cell=Cell(lengths,tilts)),[model]).energy)
                self.assertAlmostEqual(actual.virial[index],-(energies[1]-energies[0])/2e-6,delta=2e-7)

    def test_each_cross_family_is_a_conservative_force(self):
        original = state()
        variants = []
        for model in models()[1:]:
            empty = {name:() for name in model.__dataclass_fields__ if name not in
                     ('coefficients','angles','dihedrals','impropers')}
            for name in empty:
                selected = dict(empty,**{name:getattr(model,name)})
                # Retain a small main term while isolating one cross family.
                variants.append(replace(model,**selected))
        for model in variants:
            actual = evaluate(original,[model])
            for i,axis in product(range(4),range(3)):
                x1,x2 = [list(row) for row in original.positions],[list(row) for row in original.positions]
                x1[i][axis] -= 1e-6
                x2[i][axis] += 1e-6
                derivative = (evaluate(replace(original,positions=x2),[model]).energy-
                              evaluate(replace(original,positions=x1),[model]).energy)/2e-6
                self.assertAlmostEqual(actual.forces[i][axis],-derivative,delta=2e-7)

    def test_analytic_quartic_bond_and_planar_improper(self):
        original = State([0,1],[1.,1.],[[1.2,0.,0.],[0.,0.,0.]],[[0.]*3]*2)
        result = evaluate(original,[Class2Bonds([(0,1,1)],[(1,1.,2.,-1.,.5)])])
        self.assertAlmostEqual(result.energy,.0728,places=14)
        self.assertAlmostEqual(result.forces[0][0],-.696,places=14)
        planar = replace(state(),positions=[[1.,0.,0.],[0.,0.,0.],[-.5,sqrt(3)/2,0.],[-.5,-sqrt(3)/2,0.]])
        result = evaluate(planar,[Class2Impropers([(0,1,2,3,1)],[(1,2.,.1)])])
        self.assertAlmostEqual(result.energy,.02,places=14)
        for force,expected in zip(result.forces,(.4,-1.2,.4,.4)):
            self.assertAlmostEqual(force[2],expected,places=14)
            self.assertEqual(force[:2],(0.,0.))

    def test_reversal_preserves_asymmetric_end_coefficients(self):
        original = state()
        angle = models()[1]
        self.assertEqual(angle.angles[1],(3,2,1,2))
        only = replace(angle,angles=[angle.angles[1]])
        wrong = replace(only,angles=[(1,2,3,2)])
        self.assertNotAlmostEqual(evaluate(original,[only]).energy,evaluate(original,[wrong]).energy,places=6)
        for model in models():
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(model)))),model)

    def test_periodic_graph_and_arbitrary_ids(self):
        original = state()
        wrapped = replace(original,positions=[tuple(v+8*(i-1) for v in row) for i,row in enumerate(original.positions)])
        for model in models():
            a,b = evaluate(original,[model],virial=True),evaluate(wrapped,[model],virial=True)
            self.assertAlmostEqual(a.energy,b.energy,delta=1e-13)
            for first,last in zip(a.forces,b.forces):
                for u,v in zip(first,last):
                    self.assertAlmostEqual(u,v,delta=1e-13)
        ids = (100,-4,18,9)
        for model in models():
            kind = next(name for name in ('bonds','angles','dihedrals','impropers') if hasattr(model,name))
            mapped = replace(model,**{kind:[tuple(ids[i] for i in row[:-1])+(row[-1],) for row in getattr(model,kind)]})
            self.assertEqual(evaluate(replace(original,ids=ids),[mapped]),evaluate(original,[model]))

    def test_bad_topology_coefficients_and_singular_geometry(self):
        for params in (dict(bonds=[(0,1,1),(1,0,1)]),dict(bonds=[(0,0,1)]),
                       dict(bonds=[(0,1,2)]),dict(coefficients=[(1,-1.,2.,0.,0.)]),
                       dict(coefficients=[(1,1.,True,0.,0.)]),dict(coefficients=[(1,1.,float('nan'),0.,0.)])):
            with self.assertRaises(ValueError):
                Class2Bonds(**dict(dict(bonds=[(0,1,1)],coefficients=[(1,1.,2.,0.,0.)]),**params))
        with self.assertRaisesRegex(ValueError,'unknown Class II type'):
            replace(models()[1],bond_bond=[(3,1.,1.,1.)])
        with self.assertRaisesRegex(ValueError,'unknown Class II particle'):
            evaluate(state(),[replace(models()[0],bonds=[(0,9,1)])])
        collinear = replace(state(),positions=[[0.,0.,0.],[1.,0.,0.],[2.,0.,0.],[3.,0.,0.]])
        for model in models()[1:]:
            with self.assertRaises(ValueError):
                evaluate(collinear,[model])

    def test_all_sections_import_and_bond_exclusions(self):
        from matterweave.runfile import read_run
        path = Path(__file__).resolve().parents[1]/'examples'/'class2-molecules.json'
        run = read_run(path)
        self.assertEqual(len(run.state.ids),32)
        self.assertEqual(len(run.potentials),6)
        bonds,angles,torsions,improper,pair,coul = run.potentials
        self.assertEqual(angles.angles[1],(3,2,1,2))
        self.assertAlmostEqual(angles.coefficients[0][1],1.8,places=14)
        self.assertAlmostEqual(torsions.coefficients[0][2],.3,places=14)
        self.assertAlmostEqual(torsions.angle_torsion[0][-2],1.8,places=14)
        self.assertAlmostEqual(improper.angle_angle[0][-1],1.4,places=14)
        self.assertEqual(pair._parameters[1,2],(.18,1.02,3.3))
        self.assertEqual(len(pair.special_bonds.bonds),24)
        self.assertEqual(pair.special_bonds,coul.special_bonds)
        self.assertEqual(pair.special_bonds._weights[0,2],0.)
        self.assertEqual(pair.special_bonds._weights[0,3],.5)
        self.assertEqual(pair.special_bonds._coul_weights[0,3],.7)
        original = replace(state(),positions=run.state.positions[:4])
        expected = evaluate(original,models(),virial=True)
        actual = evaluate(run.state,run.potentials[:4],virial=True)
        for a,b in zip(expected.forces,actual.forces[:4]):
            for u,v in zip(a,b):
                self.assertAlmostEqual(u,v,delta=2e-13)
        # Importing a different bonded style must not reinterpret Class II
        # coefficients as harmonic coefficients with different energy factors.
        data = json.loads(path.read_text())
        data['system']['file'] = str(path.with_suffix('.data'))
        for changed in ('coefficient_style','duplicate_cross','wrong_potential'):
            bad = json.loads(json.dumps(data))
            if changed == 'coefficient_style':
                bad['potentials'][0]['lammps_coefficients'] = 'harmonic'
            elif changed == 'duplicate_cross':
                bad['potentials'][1]['bond_angle'] = [(1,.2,-.1,1.,1.1)]
            else:
                bad['potentials'][3]['style'] = 'typed_impropers'
            with TemporaryDirectory() as tmp:
                source = Path(tmp)/'bad.json'
                source.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    read_run(source)

    def test_scalar_verlet_energy_converges(self):
        original = state()
        terms = models()
        errors = []
        initial = evaluate(original,terms).energy+original.kinetic_energy
        for dt in (.002,.001):
            drift = 0.
            for current,result in velocity_verlet(original,terms,dt,round(.04/dt)):
                drift = max(drift,abs(result.energy+current.kinetic_energy-initial))
            errors.append(drift)
        self.assertLess(errors[1],errors[0]/3)


@skipUnless(np is not None,'requires arrays extra')
class Execution(TestCase):
    def test_imported_cli_continuation_and_cell_ensemble(self):
        from matterweave import TriclinicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.runfile import read_run
        source = Path(__file__).resolve().parents[1]/'examples'/'class2-molecules.json'
        run = read_run(source)
        frames = list(periodic_md(run.state.positions,run.state.velocities,run.state.cell,
            masses=run.state.masses,types=run.state.types,charges=run.state.charges,potentials=run.potentials,
            npt=TriclinicNPT(.1,.001,.1,1.,tchain=3,pchain=3),steps=12,dt=.0005,pressure=True))
        self.assertNotEqual(frames[-1].settings.cell,run.state.cell)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'class2.npz'
            save_checkpoint(path,frames[5])
            for a,b in zip(restart(path,steps=7,pressure=True),frames[5:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.velocities,b.velocities)
                self.assertEqual(a.settings.cell,b.settings.cell)
                self.assertEqual(a.extended_energy,b.extended_energy)
            def cli(*args):
                result = subprocess.run([sys.executable,'-m','matterweave',*map(str,args),'--pressure','--backend','numpy'],
                                        capture_output=True,text=True,timeout=20)
                self.assertEqual(result.returncode,0,result.stderr)
                return list(csv.DictReader(io.StringIO(result.stdout)))
            full = cli('--input',source,'--steps',12)
            first = cli('--input',source,'--steps',5,'--checkpoint',path)
            rest = cli('--resume',path,'--steps',7)
            self.assertEqual(first+rest[1:],full)

    def test_array_exact_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        original = state()
        frames = list(periodic_md(original.positions,original.velocities,original.cell,masses=original.masses,
            types=original.types,potentials=models(),dt=.0005,steps=20,pressure=True))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'class2.npz'
            save_checkpoint(path,frames[7])
            actual = list(restart(path,steps=13,pressure=True))
        self.assertEqual(len(actual),len(frames[7:]))
        for a,b in zip(actual,frames[7:]):
            for name in ('positions','velocities','forces'):
                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
            self.assertEqual(a.pressure_tensor,b.pressure_tensor)

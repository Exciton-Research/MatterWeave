"""ADP angular moments, gradients, alloy mapping and complete run behavior."""

from dataclasses import replace
from itertools import product
import json
from math import cos, fsum, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import (ADP, Cell, EAM, IsotropicNPT, MinimizationSettings, NoseHoover,
                         State, evaluate, minimize, velocity_verlet)
from matterweave.native import potential_from_spec, potential_spec
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None


def model():
    r = [i*.1 for i in range(41)]
    return ADP(('X','Y'),
        tuple(tuple(k*(i*.1)**2 for i in range(201)) for k in (.3,.5)),
        tuple(tuple(k*(3-x)**2 for x in r) for k in (.1,.2)),
        tuple(tuple(k*x*(3-x)**2 for x in r) for k in (.04,.03,.02)),
        tuple(tuple(k*(3-x)**2 for x in r) for k in (.02,.04,.06)),
        tuple(tuple(k*(3-x)**2 for x in r) for k in (.03,-.02,.01)),
        .1,.1,3.,masses=[2.,3.])


def system():
    return State([17,-3,48,6],[2.,3.,2.,3.],
        [[1.,1.8,1.1],[1.1,1.,1.],[2.2,1.1,1.],[2.4,1.9,1.7]],
        [[.1,0.,0.],[0.,.1,0.],[0.,0.,.1],[-.1,0.,0.]],Cell([8.]*3),types=[1,2,1,2])


def write_file(path, term):
    with path.open('w',encoding='ascii') as stream:
        stream.write('synthetic ADP\nfor analytic verification\nnot a physical fit\n')
        stream.write(f'{len(term.elements)} '+ ' '.join(term.elements)+'\n')
        stream.write(f'{len(term.embedding[0])} {term.drho:.17g} {len(term.density[0])} {term.dr:.17g} {term.cutoff:.17g}\n')
        for k,mass in enumerate(term.masses):
            stream.write(f'{k+1} {mass:.17g} 1.0 FCC\n')
            for row in (term.embedding[k],term.density[k]):
                stream.write(' '.join(format(v,'.17g') for v in row)+'\n')
        for tables in (term.pair,term.dipole,term.quadrupole):
            for row in tables:
                stream.write(' '.join(format(v,'.17g') for v in row)+'\n')


class AngularPhysics(TestCase):
    def test_analytic_dimer_dipole_and_quadrupole(self):
        n,a,b = 41,.3,.2
        term = ADP(['X'],[[0.]*5],[[0.]*n],[[0.]*n],[[a]*n],[[b]*n],1.,.1,3.)
        r = 1.37
        state = State([0,1],[1.,1.],[[0.,0.,0.],[r,0.,0.]],[[0.,0.,0.]]*2)
        for u,w in ((a,0.),(0.,b),(a,b)):
            actual = evaluate(state,[replace(term,dipole=[[u]*n],quadrupole=[[w]*n])],virial=True)
            energy = u*u*r*r+2*w*w*r**4/3
            force = -(2*u*u*r+8*w*w*r**3/3)
            self.assertAlmostEqual(actual.energy,energy,places=14)
            self.assertAlmostEqual(actual.forces[1][0],force,places=14)
            self.assertAlmostEqual(actual.virial[0],r*force,places=14)
            self.assertEqual(actual.forces[0][1:],(0.,0.))

    def test_coordinate_gradients_momentum_and_torque(self):
        state,term = system(),model()
        result = evaluate(state,[term])
        for i,axis in product(range(4),range(3)):
            energy = []
            for sign in (-1,1):
                x = [list(row) for row in state.positions]
                x[i][axis] += sign*1e-6
                energy.append(evaluate(replace(state,positions=x),[term]).energy)
            self.assertAlmostEqual(result.forces[i][axis],-(energy[1]-energy[0])/2e-6,delta=1e-8)
        for axis in range(3):
            self.assertAlmostEqual(fsum(row[axis] for row in result.forces),0.,delta=1e-14)
            a,b = (axis+1)%3,(axis+2)%3
            self.assertAlmostEqual(fsum(x[a]*f[b]-x[b]*f[a] for x,f in zip(state.positions,result.forces)),0.,delta=1e-14)

    def test_all_six_virials(self):
        state,term = system(),model()
        result = evaluate(state,[term],virial=True)
        for k,(i,j) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energy = []
            for sign in (-1,1):
                h = sign*1e-6
                x = [tuple(v+h*row[j] if a == i else v for a,v in enumerate(row)) for row in state.positions]
                lengths,tilts = [8.]*3,[0.]*3
                if i == j:
                    lengths[i] *= 1+h
                else:
                    tilts[k-3] = 8*h
                energy.append(evaluate(replace(state,positions=x,cell=Cell(lengths,tilts)),[term]).energy)
            self.assertAlmostEqual(result.virial[k],-(energy[1]-energy[0])/2e-6,delta=1e-8)

    def test_rotation_storage_order_and_periodic_images(self):
        state,term = system(),model()
        result = evaluate(state,[term])
        c,s = cos(.7),sin(.7)
        def rotate(v):
            return (c*v[0]-s*v[1],s*v[0]+c*v[1],v[2])
        rotated = evaluate(replace(state,positions=tuple(map(rotate,state.positions))),[term])
        self.assertAlmostEqual(result.energy,rotated.energy,places=13)
        for expected,actual in zip(map(rotate,result.forces),rotated.forces):
            for a,b in zip(expected,actual):
                self.assertAlmostEqual(a,b,places=13)
        order = [2,0,3,1]
        reordered = replace(state,**{key:tuple(getattr(state,key)[i] for i in order)
                                   for key in ('ids','masses','positions','velocities','types')})
        actual = evaluate(reordered,[term])
        self.assertAlmostEqual(actual.energy,result.energy,places=14)
        for i,row in zip(order,actual.forces):
            for a,b in zip(result.forces[i],row):
                self.assertAlmostEqual(a,b,places=14)
        cell = Cell([8.]*3,[.7,-.2,.4],periodic=[True,False,True])
        x = [tuple(a+b for a,b in zip(row,cell.cartesian((i,0,-i)))) for i,row in enumerate(state.positions)]
        moved = evaluate(replace(state,positions=x,cell=cell),[term])
        self.assertAlmostEqual(moved.energy,result.energy,places=12)

    def test_zero_angular_terms_reduce_to_eam(self):
        term,state = model(),system()
        zero = tuple((0.,)*len(row) for row in term.pair)
        adp = replace(term,dipole=zero,quadrupole=zero)
        eam = EAM(term.elements,term.embedding,term.density,term.pair,term.drho,term.dr,term.cutoff,
                  masses=term.masses)
        self.assertEqual(evaluate(state,[adp],virial=True),evaluate(state,[eam],virial=True))

    def test_explicit_exclusions_and_repeated_element_types(self):
        state,term = system(),model()
        mapped = replace(term,type_elements=[(8,'Y'),(4,'X'),(7,'X'),(9,None)])
        changed = replace(state,types=[4,8,7,8])
        self.assertEqual(evaluate(state,[term],virial=True),evaluate(changed,[mapped],virial=True))
        # An excluded overlapping site must contribute neither density nor moments.
        with_extra = State(state.ids+(99,),state.masses+(1.,),state.positions+(state.positions[0],),
            state.velocities+((0.,0.,0.),),state.cell,types=changed.types+(9,))
        full = evaluate(with_extra,[mapped],virial=True)
        reference = evaluate(state,[term],virial=True)
        self.assertEqual(full.energy,reference.energy)
        self.assertEqual(full.forces[:-1],reference.forces)
        self.assertEqual(full.forces[-1],(0.,0.,0.))
        self.assertEqual(full.virial,reference.virial)
        with self.assertRaisesRegex(ValueError,'no ADP element mapping'):
            evaluate(state,[mapped])

    def test_parameter_validation_and_specification(self):
        term = model()
        for params in (dict(dipole=[]),dict(quadrupole=[[0.]*41]),dict(dr=0),
                       dict(dipole=[[float('nan')]*41]*3),dict(type_elements=[(1,'bad')]),
                       dict(type_elements=[(1,'X'),(1,'Y')]),dict(type_elements=[(1,None)])):
            with self.assertRaises(ValueError):
                replace(term,**params)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(term)))),term)
        state = replace(system(),positions=[(0.,0.,0.)]*4)
        with self.assertRaisesRegex(ValueError,'overlap'):
            evaluate(state,[term])

    def test_file_loading_and_bad_files(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.adp'
            term = model()
            write_file(path,term)
            self.assertEqual(ADP.from_file(path),term)
            text = path.read_text()
            for invalid in ('',text[:text.rfind('\n',0,-1)],text+'42\n',text.replace('2 X Y','3 X Y')):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    ADP.from_file(path)

    def test_embedding_extrapolation_retains_energy_gradient(self):
        term = model()
        term = replace(term,embedding=[row[:5] for row in term.embedding])
        state = system()
        actual = evaluate(state,[term])
        energies = []
        for sign in (-1,1):
            x = list(state.positions)
            x[0] = (x[0][0]+sign*1e-6,*x[0][1:])
            energies.append(evaluate(replace(state,positions=x),[term]).energy)
        self.assertAlmostEqual(actual.forces[0][0],-(energies[1]-energies[0])/2e-6,delta=1e-8)

    def test_radial_extrapolation_retains_energy_gradient(self):
        term = replace(model(),cutoff=4.05)
        r = 4.02
        state = State([0,1],[1.,1.],[[0.,0.,0.],[r,0.,0.]],[[0.,0.,0.]]*2,types=[1,2])
        actual = evaluate(state,[term])
        energies = [evaluate(replace(state,positions=[[0.,0.,0.],[r+sign*1e-6,0.,0.]]),[term]).energy
                    for sign in (-1,1)]
        self.assertAlmostEqual(actual.forces[1][0],-(energies[1]-energies[0])/2e-6,delta=1e-8)


@skipUnless(np is not None,'requires arrays extra')
class Simulation(TestCase):
    def test_scalar_array_agreement_and_exact_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        state,term = system(),model()
        for ensemble in ({},dict(nvt=NoseHoover(.1,1.)),dict(npt=IsotropicNPT(.1,0.,1.,5.))):
            full = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,
                types=state.types,potentials=[term],dt=.002,steps=8,pressure=True,**ensemble))
            with TemporaryDirectory() as tmp:
                checkpoint = Path(tmp)/'metal.npz'
                save_checkpoint(checkpoint,full[3])
                for actual,expected in zip(restart(checkpoint,steps=5,pressure=True),full[3:]):
                    np.testing.assert_array_equal(actual.positions,expected.positions)
                    np.testing.assert_array_equal(actual.velocities,expected.velocities)
                    np.testing.assert_array_equal(actual.forces,expected.forces)
                    self.assertEqual(actual.potential_energy,expected.potential_energy)
                    self.assertEqual(actual.pressure_tensor,expected.pressure_tensor)
            if not ensemble:
                scalar = list(velocity_verlet(state,[term],.002,8,virial=True))
                np.testing.assert_allclose(full[-1].positions,scalar[-1][0].positions,atol=1e-14,rtol=0)
                np.testing.assert_allclose(full[-1].forces,scalar[-1][1].forces,atol=1e-14,rtol=0)

    def test_imported_file_survives_protocol_restart_and_minimization(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        state,term = system(),model()
        result = minimize(state,[term],MinimizationSettings(maxiter=4))
        self.assertLess(result.evaluation.energy,evaluate(state,[term]).energy)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            table,source = root/'model.adp',root/'run.json'
            write_file(table,term)
            source.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,
                types=state.types,masses=state.masses,box=[8.]*3,potentials=[dict(style='adp',file='model.adp')],
                stages=[dict(name='first',steps=4),dict(name='second',steps=4)])))
            run = read_run(source)
            self.assertIn(table.resolve(),run.source_paths)
            self.assertNotIn('file',run.protocol['potentials'][0])
            full = list(run_protocol(run))
            checkpoint = root/'restart.npz'
            save_checkpoint(checkpoint,full[2])
            table.unlink()
            for actual,expected in zip(restart(checkpoint,steps=6),full[2:]):
                np.testing.assert_array_equal(actual.positions,expected.positions)
                np.testing.assert_array_equal(actual.forces,expected.forces)

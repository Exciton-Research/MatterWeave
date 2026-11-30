"""Joint charge-dipole curvature, constrained minima and relaxed derivatives."""

from dataclasses import replace
from itertools import product
import json
from math import cos,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,ChargeEquilibration,DipoleCut,ImageSpecialBonds,InducedDipoles,
    PeriodicImages,PolarizableQEq,State,evaluate)
from matterweave.native import potential_spec
from matterweave.rotation import multiply
from tests.test_induced_dipoles import system,model as induced

try:
    import numpy as np
except ImportError:
    np = None


def dimer(alpha=.2,eta=2.,chi=.3):
    polarization = InducedDipoles(((1,alpha),(2,alpha)),DipoleCut(3.,((1,0.,0.,0.),(2,0.,0.,0.))))
    return PolarizableQEq(((1,-chi,eta),(2,chi,eta)),polarization)


def model(particles=None,total_charge=0.):
    return PolarizableQEq(((1,-.2,3.1),(2,.3,4.)),induced(),particles=particles,total_charge=total_charge)


class CoupledChargePolarization(TestCase):
    def test_neutral_dimer_joint_closed_charge_dipole_energy_and_force(self):
        for alpha,eta,r in product((.05,.2),(2.,3.),(1.,1.6,2.5)):
            s = State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,types=(1,2))
            p = dimer(alpha,eta)
            c = 2*alpha
            a = eta-1/r-alpha/(r**4-c*r)
            charge = .3/a
            moment = alpha*charge/(r*r)/(1-c/r**3)
            energy = -.3**2/a
            force = charge**2*(1/r**2+alpha*(4*r**3-c)/(r**4-c*r)**2)
            solution = p.solve(s)
            actual = evaluate(s,[p],virial=True)
            self.assertAlmostEqual(solution.charges[0],charge,delta=2e-16)
            self.assertEqual(solution.charges[1],-solution.charges[0])
            self.assertAlmostEqual(p.dipole_solution(s).induced_space[0][0],moment,delta=1e-16)
            self.assertAlmostEqual(actual.energy,energy,delta=2e-16)
            self.assertAlmostEqual(actual.forces[0][0],force,delta=8e-16)
            self.assertAlmostEqual(actual.virial[0],-r*force,delta=1e-15)

    def test_joint_instability_when_both_separate_quadratics_are_stable(self):
        s = State((0,1),(1.,1.),((0.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2,types=(1,2))
        p = dimer(.2,1.2,0.)
        self.assertEqual(p.polarization.solve(s).induced_space,((0.,)*3,)*2)
        separate = ChargeEquilibration(p.coefficients,cutoff=3.)
        self.assertEqual(separate.solve(s).charges,(0.,0.))
        with self.assertRaisesRegex(ValueError,'stable joint'):
            p.solve(s)

    def test_zero_polarizability_reduces_to_charge_model_and_group_is_fixed(self):
        s = replace(system(),semiaxes=None,quaternions=None,angular_momenta=None)
        p = model(particles=(0,2),total_charge=.12)
        zero = InducedDipoles(((1,0.),(2,0.)),replace(p.polarization.electrostatics,dipoles=((1,0.,0.,0.),(2,0.,0.,0.))))
        p = replace(p,polarization=zero)
        reference = ChargeEquilibration(p.coefficients,cutoff=3.,particles=p.particles,total_charge=p.total_charge)
        actual,expected = evaluate(s,[p],virial=True),evaluate(s,[reference],virial=True)
        self.assertEqual(actual.charges[1],s.charges[1])
        self.assertAlmostEqual(actual.charges[0]+actual.charges[2],.12,delta=3e-17)
        self.assertAlmostEqual(actual.energy,expected.energy,delta=5e-17)
        for a,b in zip(actual.charges,expected.charges):
            self.assertAlmostEqual(a,b,delta=3e-17)

    def test_joint_relaxed_cartesian_rotational_and_nine_work_gradients(self):
        s = system()
        for p in (model(),model(particles=(0,2),total_charge=.12)):
            result = evaluate(s,[p],virial=True)
            for i,a in product(range(3),range(3)):
                energies,rotations = [],[]
                for sign in (-1,1):
                    positions = [list(x) for x in s.positions]
                    positions[i][a] += sign*1e-6
                    energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                    turn = (cos(5e-7),*(sin(sign*5e-7) if c == a else 0. for c in range(3)))
                    orientations = list(s.quaternions)
                    orientations[i] = multiply(turn,orientations[i])
                    rotations.append(evaluate(replace(s,quaternions=orientations),[p]).energy)
                self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=8e-11)
                self.assertAlmostEqual(result.torques[i][a],-(rotations[1]-rotations[0])/2e-6,delta=8e-11)
            for value,(a,b) in zip((*result.virial,*result.virial_lower),
                                  ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                energies = []
                for sign in (-1,1):
                    positions = [tuple(x[c]+sign*1e-6*x[a] if c == b else x[c] for c in range(3)) for x in s.positions]
                    energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                self.assertAlmostEqual(value,-(energies[1]-energies[0])/2e-6,delta=8e-11)

    def test_image_graph_joint_solve_and_primitive_work(self):
        s = State((0,1),(1.,1.),((.2,.3,.4),(1.1,.9,.7)),((0.,)*3,)*2,Cell((2.4,2.6,2.8)),types=(1,2))
        graph = ImageSpecialBonds(((0,1,1,0,0),),coul=(.2,.4,.6))
        base = DipoleCut(3.,((1,0.,0.,0.),(2,0.,0.,0.)))
        polar = InducedDipoles(((1,.005),(2,.004)),PeriodicImages(base,image_special_bonds=graph))
        p = PolarizableQEq(((1,-.2,10.),(2,.2,10.)),polar)
        result = evaluate(s,[p],virial=True)
        self.assertAlmostEqual(sum(result.charges),0.,delta=1e-17)
        for axis in range(3):
            energies = []
            for sign in (-1,1):
                lengths = list(s.cell.lengths)
                lengths[axis] *= 1+sign*1e-6
                positions = [tuple(x*(1+sign*1e-6) if a == axis else x for a,x in enumerate(row)) for row in s.positions]
                energies.append(evaluate(replace(s,cell=Cell(lengths),positions=positions),[p]).energy)
            self.assertAlmostEqual(result.virial[axis],-(energies[1]-energies[0])/2e-6,delta=3e-11)

    @skipUnless(np is not None,'requires arrays extra')
    def test_charge_file_deleted_before_exact_body_protocol_restart(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s,p = replace(system(),cell=Cell((10.,)*3)),model()
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            charge,source,saved = directory/'charge.params',directory/'run.json',directory/'saved.npz'
            charge.write_text('1 -.2 3.1\n2 .3 4\n')
            spec = potential_spec(p)
            spec.pop('coefficients')
            spec['file'] = charge.name
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                box=s.cell.lengths,types=s.types,charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,
                angular_momenta=s.angular_momenta,potentials=[spec],dt=.001,stages=[dict(name='nve',steps=3),
                dict(name='npt',steps=4,npt=dict(temperature=.1,pressure=.001,tdamp=.3,pdamp=1.))])))
            frames = list(run_protocol(read_run(source),pressure=True))
            charge.unlink()
            source.unlink()
            for split in (0,2,5):
                save_checkpoint(saved,frames[split])
                actual = list(restart(saved,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames[split:]))
                for a,b in zip(actual,frames[split:]):
                    for name in ('positions','forces','charges','quaternions','angular_momenta','torques'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

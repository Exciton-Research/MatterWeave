"""Mutual polarization minima, relaxed forces/torques/work and persistence."""

from dataclasses import replace
from itertools import product
import json
from math import cos,sin,ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,Coulomb,DipoleCut,ImageSpecialBonds,InducedDipoles,PeriodicImages,
    SpecialBonds,State,evaluate)
from matterweave.rotation import multiply,quaternion,to_body,to_space
from matterweave.native import potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State(range(3),(1.,2.,1.),((2.,2.,2.),(3.3,2.2,2.1),(2.4,3.4,2.3)),
        ((.01,.02,.03),(-.02,.01,.01),(.02,-.01,0.)),Cell((10.,)*3,(.3,-.2,.1)),
        types=(1,2,1),charges=(.1,-.2,.1),semiaxes=((.5,.6,.7),)*3,
        quaternions=(quaternion((.9,.1,.2,.3)),quaternion((.4,.3,.2,.1)),quaternion((.7,-.1,.3,.2))),
        angular_momenta=((.01,.02,.03),(-.01,.01,.02),(.02,-.01,0.)))


def model(special=None):
    return InducedDipoles(((1,.04,.05,.06),(2,.02,.03,.04)),
        DipoleCut(3.,((1,.02,.01,.03),(2,-.01,.04,.02)),special_bonds=special),field=(.03,-.02,.01))


class MutualPolarization(TestCase):
    def test_isotropic_charge_dimer_closed_energy_force_and_dipoles(self):
        for alpha,dielectric,r in product((.05,.2),(1.,2.),(1.,1.6,2.5)):
            p = InducedDipoles(((1,alpha),),DipoleCut(3.,((1,0.,0.,0.),),dielectric=dielectric))
            s = State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,
                charges=(.3,-.3),semiaxes=((.5,.5,.5),)*2)
            c = 2*alpha/dielectric
            induced = alpha*.3/(dielectric*r*r)/(1-c/r**3)
            energy = -.3**2/(dielectric*r)-alpha*.3**2/(dielectric**2*(r**4-c*r))
            derivative = .3**2/(dielectric*r*r)+alpha*.3**2*(4*r**3-c)/(dielectric**2*(r**4-c*r)**2)
            solution,result = p.solve(s),evaluate(s,[p],virial=True)
            self.assertAlmostEqual(result.energy,energy,delta=5e-17)
            self.assertAlmostEqual(result.forces[0][0],derivative,delta=2e-16)
            self.assertAlmostEqual(result.virial[0],-r*derivative,delta=3e-16)
            for row in solution.induced_space:
                self.assertAlmostEqual(row[0],induced,delta=5e-17)
                self.assertEqual(row[1:],(0.,0.))
            self.assertLess(solution.residual,1e-15)
            point = replace(s,semiaxes=None,quaternions=None,angular_momenta=None)
            point_result = evaluate(point,[p],virial=True)
            self.assertEqual(point_result.energy,result.energy)
            self.assertEqual(point_result.forces,result.forces)
            self.assertIsNone(point_result.torques)

    def test_anisotropic_body_field_closed_energy_and_relaxed_torque(self):
        q = quaternion((.7,.1,.2,.3))
        s = State((0,),(1.,),((1.,2.,3.),),((0.,)*3,),semiaxes=((.5,.6,.7),),quaternions=(q,))
        p = InducedDipoles(((1,.1,0.,.3),),DipoleCut(3.,((1,.01,.02,.03),)),field=(.04,-.02,.03))
        field_body = to_body(q,p.field)
        expected = tuple(a*e for a,e in zip((.1,0.,.3),field_body))
        solution = p.solve(s)
        # Rotation and Cholesky introduce a few representable rounding steps;
        # retain the analytic solution and exact zero components.
        for a,b in zip(solution.induced_body[0],expected):
            self.assertAlmostEqual(a,b,delta=4*ulp(b) if b else 0.)
        energy = -sum(a*b for a,b in zip((.01,.02,.03),field_body))-.5*sum(a*e for a,e in zip(expected,field_body))
        actual = evaluate(s,[p])
        self.assertAlmostEqual(actual.energy,energy,delta=1e-18)
        for a in range(3):
            energies = []
            for sign in (-1,1):
                turn = (cos(5e-7),*(sin(sign*5e-7) if i == a else 0. for i in range(3)))
                energies.append(evaluate(replace(s,quaternions=(multiply(turn,q),)),[p]).energy)
            self.assertAlmostEqual(actual.torques[0][a],-(energies[1]-energies[0])/2e-6,delta=8e-13)

    def test_relaxed_cartesian_rotation_and_all_nine_work_derivatives(self):
        s = system()
        special = SpecialBonds(((0,1),(1,2)),lj=(1.,1.,1.),coul=(.2,.4,.6))
        for p in (model(),model(special)):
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
                self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=3e-11)
                self.assertAlmostEqual(result.torques[i][a],-(rotations[1]-rotations[0])/2e-6,delta=3e-11)
            components = ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))
            for expected,(a,b) in zip((*result.virial,*result.virial_lower),components):
                energies = []
                for sign in (-1,1):
                    # W_ab = sum x_a F_b, so strain the b coordinate by x_a.
                    positions = [tuple(x[c]+sign*1e-6*x[a] if c == b else x[c] for c in range(3)) for x in s.positions]
                    energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                self.assertAlmostEqual(expected,-(energies[1]-energies[0])/2e-6,delta=3e-11)

    def test_primitive_self_images_and_image_resolved_weights(self):
        s = State((0,),(1.,),((.3,.4,.5),),((0.,)*3,),Cell((2.,2.3,2.6)),semiaxes=((.5,)*3,))
        base = DipoleCut(2.2,((1,.01,.02,.03),))
        field = (.03,-.02,.01)
        for excluded in (False,True):
            graph = ImageSpecialBonds(((0,0,1,0,0),),coul=(0.,.5,.7)) if excluded else None
            p = InducedDipoles(((1,.1),),PeriodicImages(base,image_special_bonds=graph),field=field)
            response = (0.,0.,0.) if excluded else (.5,-.25,-.25)
            expected = tuple((e+t*m)/(10-t) for e,t,m in zip(field,response,(.01,.02,.03)))
            for a,b in zip(p.solve(s).induced_space[0],expected):
                self.assertAlmostEqual(a,b,delta=2e-18)
            result = evaluate(s,[p],virial=True)
            self.assertEqual(result.forces,((0.,)*3,))
            total = p.solve(s).total_space[0]
            square = sum(v*v for v in total)
            expected_work = ((0.,)*6 if excluded else
                (3*(square-3*total[0]**2)/8,0.,0.,6*total[0]*total[1]/8,6*total[0]*total[2]/8,0.))
            for a,b in zip(result.virial,expected_work):
                self.assertAlmostEqual(a,b,delta=2e-18)
            self.assertEqual(result.virial_lower,(0.,)*3)
            for axis in range(3):
                energies = []
                for sign in (-1,1):
                    lengths = list(s.cell.lengths)
                    lengths[axis] *= 1+sign*1e-6
                    positions = [tuple(x*(1+sign*1e-6) if a == axis else x for a,x in enumerate(s.positions[0]))]
                    energies.append(evaluate(replace(s,cell=Cell(lengths),positions=positions),[p]).energy)
                self.assertAlmostEqual(result.virial[axis],-(energies[1]-energies[0])/2e-6,delta=2e-12)

    def test_unstable_zero_field_saddle_validation_and_composition(self):
        s = State((0,1),(1.,1.),((0.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2,semiaxes=((.5,)*3,)*2)
        p = InducedDipoles(((1,1.),),DipoleCut(3.,((1,0.,0.,0.),)))
        with self.assertRaisesRegex(ValueError,'stable polarization'):
            p.solve(s)
        for rows in (((1,-.1),),((1,.1),(1,.2)),((1,.1,.2),)):
            with self.assertRaises(ValueError):
                replace(p,polarizabilities=rows)
        with self.assertRaisesRegex(ValueError,'inside'):
            evaluate(system(),[model(),Coulomb(3.)])
        # Fixed-zero response reproduces the permanent electrostatic model.
        q = replace(model(),polarizabilities=((1,0.),(2,0.)),field=(0.,)*3)
        self.assertEqual(evaluate(system(),[q],virial=True),evaluate(system(),[q.electrostatics],virial=True))

    @skipUnless(np is not None,'requires arrays extra')
    def test_exact_body_protocol_restart_and_frame_analysis(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s,p = replace(system(),cell=Cell((10.,)*3)),model()
        with TemporaryDirectory() as tmp:
            source,saved = Path(tmp)/'run.json',Path(tmp)/'saved.npz'
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                box=s.cell.lengths,types=s.types,charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,
                angular_momenta=s.angular_momenta,potentials=[potential_spec(p)],dt=.001,stages=[dict(name='nve',steps=3),
                dict(name='npt',steps=4,npt=dict(temperature=.1,pressure=.001,tdamp=.3,pdamp=1.))])))
            frames = list(run_protocol(read_run(source),pressure=True))
            self.assertEqual(len(p.space_dipoles(frames[-1])),3)
            source.unlink()
            for split in (0,2,5):
                save_checkpoint(saved,frames[split])
                actual = list(restart(saved,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames[split:]))
                for a,b in zip(actual,frames[split:]):
                    for name in ('positions','forces','quaternions','angular_momenta','torques'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

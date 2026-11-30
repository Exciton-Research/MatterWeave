"""Smooth variational dipole kernels with typed cutoffs/scales and images."""

from dataclasses import replace
from itertools import product
from math import cos,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,DipoleShiftedForce,InducedDipoles,PeriodicImages,PolarizableQEq,
    State,evaluate)
from matterweave.rotation import multiply
from tests.test_induced_dipoles import system

try:
    import numpy as np
except ImportError:
    np = None


def kernel():
    return DipoleShiftedForce(3.,((1,.02,.01,.03),(2,-.01,.04,.02)),dielectric=1.7,
        coefficients=((1,1,2.5,.8),(1,2,3.,.7),(2,2,2.8,1.2)))


def model(joint=False):
    p = InducedDipoles(((1,.04,.05,.06),(2,.02,.03,.04)),kernel(),field=(.03,-.02,.01))
    return PolarizableQEq(((1,-.2,3.1),(2,.3,4.)),p) if joint else p


class SmoothPolarization(TestCase):
    def test_closed_isotropic_dimer_and_cutoff_limit(self):
        alpha,q,chi,eta,rc = .1,.3,.3,2.,3.
        base = DipoleShiftedForce(rc,((1,0.,0.,0.),(2,0.,0.,0.)))
        for r in (.8,1.6,2.9,2.99999,3.,3.1):
            t = r/rc
            g = (1-t)**2 if r < rc else 0.
            c,m,d = g/r,g*(1+2*t)/r**2,2*g*(1+2*t+3*t*t)/r**3
            s = State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,types=(1,2),charges=(q,-q))
            polar = InducedDipoles(((1,alpha),(2,alpha)),base)
            fixed = evaluate(s,[polar])
            expected = -q*q*(c+alpha*m*m/(1-alpha*d))
            self.assertAlmostEqual(fixed.energy,expected,delta=2e-16)
            self.assertAlmostEqual(polar.solve(s).induced_space[0][0],alpha*q*m/(1-alpha*d),delta=8e-17)
            joint = PolarizableQEq(((1,-chi,eta),(2,chi,eta)),polar)
            solution = joint.solve(s)
            a = eta-c-alpha*m*m/(1-alpha*d)
            self.assertAlmostEqual(solution.charges[0],chi/a,delta=2e-16)
            self.assertAlmostEqual(evaluate(s,[joint]).energy,-chi*chi/a,delta=2e-16)
            if r >= rc:
                self.assertEqual(fixed.forces,((0.,)*3,)*2)
                self.assertEqual(evaluate(s,[joint]).forces,((0.,)*3,)*2)

    def test_typed_permanent_limit_and_single_original_type_remap(self):
        s = system()
        p = replace(model(),polarizabilities=((1,0.),(2,0.)),field=(0.,)*3)
        expected,actual = evaluate(s,[kernel()],virial=True),evaluate(s,[p],virial=True)
        for key in ('energy','forces','torques','virial','virial_lower'):
            a,b = getattr(actual,key),getattr(expected,key)
            if key == 'energy':
                self.assertAlmostEqual(a,b,delta=2e-17)
            else:
                for x,y in zip(a,b):
                    if isinstance(x,tuple):
                        for u,v in zip(x,y):self.assertAlmostEqual(u,v,delta=2e-17)
                    else:self.assertAlmostEqual(x,y,delta=2e-17)
        single = State((9,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.8,2.,2.2)),types=(2,),semiaxes=((.5,)*3,))
        original = PeriodicImages(kernel())
        p = InducedDipoles(((2,0.),),original)
        self.assertAlmostEqual(evaluate(single,[p]).energy,evaluate(single,[original]).energy,delta=2e-17)

    def test_all_relaxed_cartesian_rotational_and_work_derivatives(self):
        s = system()
        for joint in (False,True):
            p = model(joint)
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
            for expected,(a,b) in zip((*result.virial,*result.virial_lower),
                ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                energies = []
                for sign in (-1,1):
                    positions = [tuple(x[c]+sign*1e-6*x[a] if c == b else x[c] for c in range(3)) for x in s.positions]
                    energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                self.assertAlmostEqual(expected,-(energies[1]-energies[0])/2e-6,delta=8e-11)

    @skipUnless(np is not None,'requires arrays extra')
    def test_exact_joint_body_pressure_restart(self):
        from matterweave import TriclinicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s,p = system(),model(True)
        frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
            semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
            potentials=[p],dt=.001,steps=4,npt=TriclinicNPT(.1,.001,.3,1.),pressure=True))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'smooth.npz'
            save_checkpoint(path,frames[2])
            actual = list(restart(path,steps=2,pressure=True))
            for a,b in zip(actual,frames[2:]):
                for name in ('positions','forces','charges','quaternions','angular_momenta','torques'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

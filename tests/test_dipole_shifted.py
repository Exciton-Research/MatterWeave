"""Smooth multipoles and quadratic-shift LJ: analytic limits and native runs."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (DipoleShiftedForce,LennardJones,LennardJonesMixture,SpecialBonds,State,Cell,
                         evaluate,velocity_verlet,NoseHoover)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.rotation import multiply

try:
    import numpy as np
except ImportError:
    np = None


def state():
    return State([0,1],[1.,2.],[(1.,1.,1.),(3.8,1.6,1.4)],[(.1,0.,0.),(-.1,.03,.02)],
        Cell([16.]*3),types=[1,2],charges=[.4,-.3],semiaxes=[(.5,.8,1.1),(.7,.6,.9)],
        quaternions=[(.9,.2,.3,.1),(.8,-.1,.2,.3)],angular_momenta=[(.1,.2,.3),(-.1,.3,.1)])


def model(**options):
    return DipoleShiftedForce(6.,[(1,.2,.3,.4),(2,.3,-.1,.2)],**options)


class SmoothMultipoles(TestCase):
    def test_type_pair_cutoffs_scales_mixing_and_embedded_table(self):
        from math import sqrt
        s = state()
        for mode,expected in (('geometric',sqrt(24.)),('arithmetic',5.),
                              ('sixthpower',((4.**6+6.**6)/2.)**(1./6.))):
            p = model(coefficients=((1,1,4.,.8),(2,2,6.,1.2)),mix=mode)
            self.assertAlmostEqual(p._parameters[1,2][0],expected,places=14)
            self.assertEqual(p._parameters[1,2][1],1.)
        p = model(coefficients=((1,1,4.,.8),(2,2,6.,1.2),(1,2,5.,-.4)))
        expected = evaluate(s,[DipoleShiftedForce(5.,model().dipoles)])
        actual = evaluate(s,[p])
        self.assertAlmostEqual(actual.energy,-.4*expected.energy,places=16)
        for a,b in zip(actual.forces,expected.forces):
            for x,y in zip(a,b):
                self.assertAlmostEqual(x,-.4*y,places=16)
        outside = replace(s,positions=[(0.,0.,0.),(5.1,0.,0.)])
        self.assertEqual(evaluate(outside,[p]).energy,0.)
        restored = potential_from_spec(json.loads(json.dumps(potential_spec(p))))
        self.assertEqual(restored,p)
        self.assertEqual(evaluate(s,[restored]),actual)
        for coefficients in (((1,2,0.,1.),),((1,3,4.,1.),),((1,2,4.,1.),(2,1,4.,1.)),((1,2,4.,float('nan')),)):
            with self.assertRaises(ValueError):
                model(coefficients=coefficients)

    def test_independent_aligned_charge_and_dipole_formulas(self):
        s = State([0,1],[1.,1.],[(0.,0.,0.),(2.,0.,0.)],[(0.,0.,0.)]*2,semiaxes=[(.5,.5,.5)]*2)
        p = DipoleShiftedForce(6.,[(1,0.,0.,1.)])
        side = evaluate(s,[p])
        end = evaluate(replace(s,positions=[(0.,0.,0.),(0.,0.,2.)]),[p])
        t,r,rc = 1./3.,2.,6.
        switch,derivative = 1.-4.*t**3+3.*t**4,(-12.*t*t+12.*t**3)/rc
        self.assertAlmostEqual(side.energy,switch/r**3,places=15)
        self.assertAlmostEqual(side.forces[1][0],3.*switch/r**4-derivative/r**3,places=15)
        self.assertAlmostEqual(end.energy,-2.*switch/r**3,places=15)
        self.assertAlmostEqual(end.forces[1][2],-6.*switch/r**4+2.*derivative/r**3,places=15)
        q = replace(p,dipoles=((1,0.,0.,0.),))
        actual = evaluate(replace(s,charges=[1.,-1.]),[q])
        self.assertAlmostEqual(actual.energy,-(1.-t)**2/r,places=15)
        self.assertAlmostEqual(actual.forces[1][0],-(1.-t*t)/r**2,places=15)
        q = DipoleShiftedForce(6.,[(1,0.,0.,0.),(2,0.,0.,1.)])
        s = replace(s,types=[1,2],charges=[1.,0.],positions=[(0.,0.,0.),(0.,0.,2.)])
        actual = evaluate(s,[q])
        switch = 1.-3.*t*t+2.*t**3
        derivative = (-6.*t+6.*t*t)/rc
        self.assertAlmostEqual(actual.energy,-switch/r**2,places=15)
        self.assertAlmostEqual(actual.forces[0][2],2.*switch/r**3-derivative/r**2,places=15)

    def test_full_force_torque_and_nine_work_derivatives(self):
        s,p,h = replace(state(),cell=None),model(),1e-5
        terms = [p,LennardJones(.2,1.2,3.5,cutoff_mode='quadratic_shift')]
        actual = evaluate(s,terms,virial=True)
        for i,axis in product(range(2),range(3)):
            energies = []
            for sign in (-1,1):
                x = [list(row) for row in s.positions]
                x[i][axis] += sign*h
                energies.append(evaluate(replace(s,positions=x),terms).energy)
            self.assertAlmostEqual(-(energies[1]-energies[0])/(2.*h),actual.forces[i][axis],delta=2e-11)
            energies = []
            for sign in (-1,1):
                turn = [cos(h/2.),0.,0.,0.]
                turn[axis+1] = sign*sin(h/2.)
                q = list(s.quaternions)
                q[i] = multiply(turn,q[i])
                energies.append(evaluate(replace(s,quaternions=q),terms).energy)
            self.assertAlmostEqual(-(energies[1]-energies[0])/(2.*h),actual.torques[i][axis],delta=2e-11)
        tensor = dict(zip(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)),actual.virial))
        tensor.update(zip(((1,0),(2,0),(2,1)),actual.virial_lower))
        for a,b in product(range(3),repeat=2):
            energies = []
            for sign in (-2,-1,1,2):
                x = [list(row) for row in s.positions]
                for row in x:
                    row[b] += sign*h*row[a]
                energies.append(evaluate(replace(s,positions=x),terms).energy)
            derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/(12.*h)
            self.assertAlmostEqual(-derivative,tensor[a,b],delta=3e-11)

    def test_cutoff_limits_weights_charge_removal_and_registry(self):
        s,p = state(),model()
        actual = evaluate(s,[p],virial=True)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        weighted = evaluate(s,[replace(p,special_bonds=SpecialBonds([(0,1)],lj=(.8,1.,1.),coul=(.25,1.,1.)))],virial=True)
        self.assertEqual(weighted.energy,.25*actual.energy)
        for a,b in zip(weighted.forces,actual.forces):
            for x,y in zip(a,b):
                self.assertEqual(x,.25*y)
        removed = evaluate(s,[replace(p,include_charge_charge=False)])
        charge = evaluate(s,[replace(p,dipoles=((1,0.,0.,0.),(2,0.,0.,0.)))])
        self.assertAlmostEqual(removed.energy+charge.energy,actual.energy,places=16)
        for a,b,c in zip(removed.forces,charge.forces,actual.forces):
            for x,y,z in zip(a,b,c):
                self.assertAlmostEqual(x+y,z,places=16)
        for distance in (6.,6.001):
            result = evaluate(replace(s,positions=[(0.,0.,0.),(distance,0.,0.)]),[p])
            self.assertEqual(result.energy,0.)
            self.assertEqual(result.forces+result.torques,((0.,0.,0.),)*4)
        previous = None
        for gap in (1e-4,1e-6,1e-8):
            result = evaluate(replace(s,positions=[(0.,0.,0.),(6.*(1.-gap),0.,0.)]),[p])
            if previous is not None:
                self.assertLess(abs(result.energy),abs(previous.energy)*.00011)
                self.assertLess(max(abs(x) for row in result.forces for x in row),
                                max(abs(x) for row in previous.forces for x in row)*.0101)
            previous = result


class QuadraticLennardJones(TestCase):
    def test_independent_decimal_energy_and_force_including_cutoff(self):
        p = LennardJones(.9,1.,2.5,cutoff_mode='quadratic_shift')
        with localcontext() as context:
            context.prec = 60
            eps,rc = Decimal.from_float(.9),Decimal('2.5')
            for distance in (1.2,2.,2.49,2.5*(1.-1e-8)):
                r = Decimal.from_float(distance)
                c6,r6 = rc**-6,r**-6
                expected = 4*eps*(r6*r6-r6+(6*c6*c6-3*c6)*(r/rc)**2-7*c6*c6+4*c6)
                force = 24*eps*((2*r6*r6-r6)/r-(2*c6*c6-c6)*r/rc**2)
                s = State([1,7],[1.,1.],[(0.,0.,0.),(distance,0.,0.)],[(0.,0.,0.)]*2)
                result = evaluate(s,[p])
                self.assertAlmostEqual(result.energy,float(expected),delta=1e-24 if distance > 2.499 else 2e-14)
                self.assertAlmostEqual(result.forces[1][0],float(force),delta=2e-16 if distance > 2.499 else 2e-13)
            at = evaluate(replace(s,positions=[(0.,0.,0.),(2.5,0.,0.)]),[p])
            self.assertEqual(at.energy,0.)
            self.assertEqual(at.forces,((0.,0.,0.),)*2)


@skipUnless(np is not None,'requires arrays extra')
class SmoothRuns(TestCase):
    def test_default_zero_spin_matches_explicit_zeros_and_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s = State([0,1],[1.,2.],[(.2,.3,.4),(.8,.9,1.)],[(.01,.02,.03),(-.01,-.02,-.03)],
            Cell((8.,)*3),charges=(.2,-.2),semiaxes=[(.1,.1,.1)]*2)
        p = DipoleShiftedForce(3.5,[(1,.02,-.03,.04)])
        options = dict(masses=s.masses,charges=s.charges,semiaxes=s.semiaxes,potentials=[p],
                       dt=.0001,steps=6,pressure=True)
        implicit = list(periodic_md(s.positions,s.velocities,s.cell,**options))
        explicit = list(periodic_md(s.positions,s.velocities,s.cell,angular_momenta=np.zeros((2,3)),**options))
        for a,b in zip(implicit,explicit):
            np.testing.assert_array_equal(a.quaternions,b.quaternions)
            np.testing.assert_array_equal(a.angular_momenta,b.angular_momenta)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'zero-spin.npz'
            save_checkpoint(path,implicit[2])
            for a,b in zip(restart(path,steps=4,pressure=True),implicit[2:]):
                for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                    np.testing.assert_array_equal(getattr(a,key),getattr(b,key))

    def test_rigid_momentum_lists_and_arrays_have_identical_continuation(self):
        from matterweave import DipoleCut,DipoleEwald
        from matterweave.array_md import periodic_md
        s = state()
        for p in (model(),DipoleCut(6.,model().dipoles),
                  DipoleEwald(6.,model().dipoles,alpha=.5,kmax=5,neutralizing_background=True)):
            first = None
            for momentum in (s.angular_momenta,np.array(s.angular_momenta)):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=momentum,
                    potentials=[p],dt=.002,steps=8))
                if first is None:
                    first = frames
                else:
                    for a,b in zip(first,frames):
                        for key in ('forces','torques','positions','quaternions','angular_momenta'):
                            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))

    def test_optimized_scalar_mixture_and_checkpoint(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s = State(range(3),[1.,2.,1.],[(1.,1.,1.),(2.6,1.2,1.1),(1.3,3.,1.2)],
                  [(0.,.1,0.),(-.1,0.,.1),(.1,-.1,0.)],Cell([12.]*3),types=[1,2,1])
        for p in (LennardJones(.4,1.1,3.5,skin=.3,cutoff_mode='quadratic_shift'),
                  LennardJonesMixture([(1,1,.3,1.,3.4),(2,2,.5,1.2,3.),(1,2,.4,1.15,3.3)],
                                     skin=.3,cutoff_mode='quadratic_shift')):
            scalar = list(velocity_verlet(s,[p],.001,8,virial=True))
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                                     model=p,dt=.001,steps=8,pressure=True))
            for (current,result),frame in zip(scalar,frames):
                np.testing.assert_allclose(current.positions,frame.positions,rtol=0.,atol=2e-14)
                np.testing.assert_allclose(result.forces,frame.forces,rtol=0.,atol=2e-13)
                self.assertAlmostEqual(result.energy,frame.potential_energy,delta=2e-14)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy)

    def test_smooth_body_ensembles_and_protocol(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.npt import IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = state()
        terms = [model(),LennardJones(.2,1.2,3.5,cutoff_mode='quadratic_shift')]
        controls = [{},dict(nvt=NoseHoover(.1,.3))]+[dict(npt=cls(.1,.00002,.3,2.)) for cls in
                   (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)]
        for control in controls:
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                potentials=terms,dt=.002,steps=8,pressure=True,**control))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                    for name in ('positions','velocities','forces','torques','quaternions','angular_momenta'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.extended_energy,b.extended_energy)
        data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,
            box=s.cell.lengths,charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,
            angular_momenta=s.angular_momenta,potentials=[potential_spec(p) for p in terms],dt=.002,
            stages=[dict(name='heat',steps=3,nvt=dict(temperature=.1,tdamp=.3)),dict(name='free',steps=4)])
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'restart.npz'
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            save_checkpoint(path,frames[4])
            source.unlink()
            for a,b in zip(restart(path,steps=3,pressure=True),frames[4:]):
                np.testing.assert_array_equal(a.quaternions,b.quaternions)
                np.testing.assert_array_equal(a.forces,b.forces)


if __name__ == '__main__':
    import unittest
    unittest.main()

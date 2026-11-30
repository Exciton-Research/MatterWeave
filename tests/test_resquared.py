"""Integrated RE-squared analytic limits, work derivatives and continuation."""

from dataclasses import replace
from itertools import product
from math import cos,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,RESquared,PeriodicImages,State,evaluate,SpecialBonds,ImageSpecialBonds

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State((0,1),(1.,2.),((1.,1.,1.),(3.1,1.8,1.4)),((.01,.02,.03),(-.02,.01,.01)),
        Cell((12.,)*3,(.3,-.2,.1)),types=(1,2),semiaxes=((.4,.55,.7),(.5,.35,.6)),
        quaternions=((.9,.1,.2,.3),(.8,-.1,.2,.3)),angular_momenta=((.001,.002,.003),(-.002,.001,.001)))


def model():
    return RESquared(((1,1,10.,.3,5.),(1,2,12.,.35,5.),(2,2,15.,.4,5.)),
                     ((1,.8,1.2,.5),(2,1.1,.7,1.3)))


class IntegratedModel(TestCase):
    def test_equal_sphere_analytic_radial_energy_force(self):
        a,r,sigma,amplitude = .5,1.5,.3,10.
        s = State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,
                  semiaxes=((a,)*3,)*2)
        p = RESquared(((1,1,amplitude,sigma,5.),),((1,1.,1.,1.),))
        result = evaluate(s,[p],virial=True)
        h,energy,radial = r-2*a,0.,0.
        for m,n,o,b in ((-36.,0,3.,2.),(2025.,6,45/56,60**(1/3))):
            term = amplitude/m*(sigma/h)**n*(1+o*sigma/h)*a**6/(a+h/b)**6
            derivative = -n/h-o*sigma/(h*h*(1+o*sigma/h))-6/(b*(a+h/b))
            energy += term
            radial -= term*derivative
        self.assertAlmostEqual(result.energy,energy,delta=2e-17)
        self.assertAlmostEqual(result.forces[0][0],-radial,delta=2e-16)
        self.assertAlmostEqual(result.virial[0],r*radial,delta=3e-16)
        for row in result.torques:
            for value in row:
                self.assertAlmostEqual(value,0.,delta=1e-18)

    def test_cartesian_orientation_and_all_cell_work_derivatives(self):
        from matterweave.rotation import multiply
        s,p = system(),model()
        result = evaluate(s,[p],virial=True)
        for i,a in product(range(2),range(3)):
            energies,rotated = [],[]
            for sign in (-1,1):
                x = [list(row) for row in s.positions]
                x[i][a] += sign*1e-6
                energies.append(evaluate(replace(s,positions=x),[p]).energy)
                q = list(s.quaternions)
                turn = (cos(1e-6/2),*(sign*sin(1e-6/2) if b == a else 0. for b in range(3)))
                q[i] = multiply(turn,q[i])
                rotated.append(evaluate(replace(s,quaternions=q),[p]).energy)
            self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=3e-10)
            self.assertAlmostEqual(result.torques[i][a],-(rotated[1]-rotated[0])/2e-6,delta=3e-10)
        for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energies = []
            for sign in (-1,1):
                h = sign*1e-6
                x = [tuple(v+h*row[b] if c == a else v for c,v in enumerate(row)) for row in s.positions]
                v = [tuple(z+h*row[b] if c == a else z for c,z in enumerate(row)) for row in s.cell.vectors]
                cell = Cell((v[0][0],v[1][1],v[2][2]),(v[1][0],v[2][0],v[2][1]))
                energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
            work = result.virial[k] if k < 3 else result.virial_lower[k-3]
            self.assertAlmostEqual(work,-(energies[1]-energies[0])/2e-6,delta=3e-10)

    def test_validation_complete_pairs_and_surface_overlap(self):
        p = model()
        with self.assertRaisesRegex(ValueError,'explicit coefficients'):
            replace(p,coefficients=(p.coefficients[0],p.coefficients[-1]))
        with self.assertRaisesRegex(ValueError,'surface separation'):
            evaluate(replace(system(),positions=((1.,1.,1.),(1.1,1.,1.))),[p])
        with self.assertRaisesRegex(ValueError,'semiaxes'):
            evaluate(State((0,),(1.,),((0.,)*3,),((0.,)*3,)),[p])

    def test_molecular_weights_and_selected_self_image_torque(self):
        s,p = system(),model()
        plain = evaluate(s,[p],virial=True)
        selected = evaluate(s,[replace(p,special_bonds=SpecialBonds(((0,1),),(.3,1.,1.)))],virial=True)
        self.assertAlmostEqual(selected.energy,.3*plain.energy,delta=1e-18)
        for a,b in zip(sum(selected.torques,()),sum(plain.torques,())):
            self.assertAlmostEqual(a,.3*b,delta=1e-17)
        one = State((0,),(1.,),((0.,)*3,),((0.,)*3,),Cell((3.5,4.,4.5)),types=(1,),
                    semiaxes=(s.semiaxes[0],),quaternions=(s.quaternions[0],))
        copied = State((0,1),(1.,1.),((0.,0.,0.),(3.5,0.,0.)),((0.,)*3,)*2,
                       types=(1,1),semiaxes=(s.semiaxes[0],)*2,quaternions=(s.quaternions[0],)*2)
        bare = evaluate(copied,[p],virial=True)
        full = evaluate(one,[PeriodicImages(p)],virial=True)
        graph = ImageSpecialBonds(((0,0,1,0,0),),(.3,1.,1.))
        result = evaluate(one,[PeriodicImages(p,image_special_bonds=graph)],virial=True)
        self.assertEqual(result.forces,((0.,)*3,))
        self.assertAlmostEqual(result.energy-full.energy,-.7*bare.energy,delta=1e-18)
        for a,b,c,d in zip(result.torques[0],full.torques[0],*bare.torques):
            self.assertAlmostEqual(a-b,-.7*(c+d),delta=2e-18)


@skipUnless(np is not None,'requires arrays extra')
class Dynamics(TestCase):
    def test_nve_nvt_npt_image_and_protocol_persistence(self):
        from matterweave import NoseHoover,TriclinicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.native import potential_from_spec,potential_spec
        s,p = system(),model()
        self.assertEqual(potential_from_spec(potential_spec(p)),p)
        for images in (False,True):
            cell = Cell((3.5,4.,4.5),(.2,.1,.15)) if images else s.cell
            term = PeriodicImages(p) if images else p
            for bath in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=TriclinicNPT(.1,.001,.3,1.))):
                frames = list(periodic_md(s.positions,s.velocities,cell,masses=s.masses,types=s.types,
                    semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[term],dt=.0001,steps=6,pressure=True,**bath))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'re2.npz'
                    save_checkpoint(path,frames[2])
                    actual = list(restart(path,steps=4,pressure=True))
                    self.assertEqual(len(actual),5)
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

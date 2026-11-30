"""Aspherical and switched molecular images, self work and persistence."""

from dataclasses import replace
from itertools import product
from math import cos,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,CharmmLennardJones,GayBerne,ImageSpecialBonds,LennardJones,
                         PeriodicImages,State,evaluate)

try:
    import numpy as np
except ImportError:
    np = None


def system(single=False):
    count = 1 if single else 2
    return State(range(count),(1.,2.)[:count],((.1,.2,.3),(.7,.45,.5))[:count],
        ((.01,.02,0.),(-.02,.01,.01))[:count],Cell((1.3,1.5,1.7),(.2,.1,.15)),types=(1,2)[:count],
        semiaxes=((.08,.13,.2),(.1,.15,.12))[:count],
        quaternions=((.9,.2,.1,.3),(.8,-.1,.2,.3))[:count],angular_momenta=((.00001,.00002,.00003),)*count)


def models():
    return (GayBerne(((1,1,.1,.2,2.1),(2,2,.12,.25,2.1)),((1,.8,1.2,.5),(2,1.1,.7,1.3))),
            CharmmLennardJones(((1,1,.1,.2,.05,.25),(2,2,.12,.25,.06,.3)),inner=.9,cutoff=2.1))


@skipUnless(np is not None,'requires arrays extra')
class ExtendedImages(TestCase):
    def test_spherical_limit_and_self_force(self):
        s = system(True)
        s = replace(s,semiaxes=((.1,)*3,))
        gb = GayBerne(((1,1,.1,.2,2.1),),((1,1.,1.,1.),),cutoff_mode='energy_shift')
        actual = evaluate(s,[PeriodicImages(gb)],virial=True)
        expected = evaluate(s,[PeriodicImages(LennardJones(.1,.2,2.1))],virial=True)
        self.assertAlmostEqual(actual.energy,expected.energy,delta=2e-18)
        np.testing.assert_allclose(actual.virial,expected.virial,rtol=0,atol=2e-17)
        self.assertEqual(actual.forces,((0.,)*3,))
        self.assertEqual(actual.torques,((0.,)*3,))

    def test_force_rotation_cell_derivatives_and_image_exclusions(self):
        from matterweave.rotation import multiply
        for single,pair in product((False,True),models()):
            s = system(single)
            edges = ((0,0,1,0,0),) if single else ((0,1,-1,0,0),)
            wrapped = PeriodicImages(pair,image_special_bonds=ImageSpecialBonds(edges,(.3,.5,.7)))
            result = evaluate(s,[wrapped],virial=True)
            for i,axis in product(range(len(s.ids)),range(3)):
                energies,rotated = [],[]
                for sign in (-1,1):
                    x = [list(row) for row in s.positions]
                    x[i][axis] += sign*1e-6
                    energies.append(evaluate(replace(s,positions=x),[wrapped]).energy)
                    turn = (cos(1e-6/2),*(sign*sin(1e-6/2) if a == axis else 0. for a in range(3)))
                    q = list(s.quaternions)
                    q[i] = multiply(turn,q[i])
                    rotated.append(evaluate(replace(s,quaternions=q),[wrapped]).energy)
                self.assertAlmostEqual(result.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=2e-9)
                if isinstance(pair,GayBerne):
                    self.assertAlmostEqual(result.torques[i][axis],-(rotated[1]-rotated[0])/2e-6,delta=2e-9)
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    h = sign*1e-6
                    x = [tuple(v+h*row[b] if c == a else v for c,v in enumerate(row)) for row in s.positions]
                    v = [tuple(z+h*row[b] if c == a else z for c,z in enumerate(row)) for row in s.cell.vectors]
                    cell = Cell((v[0][0],v[1][1],v[2][2]),(v[1][0],v[2][0],v[2][1]))
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[wrapped]).energy)
                # Cell deformation acts on center coordinates, hence W_ba.
                work = result.virial[k] if k < 3 or result.virial_lower is None else result.virial_lower[k-3]
                self.assertAlmostEqual(work,-(energies[1]-energies[0])/2e-6,delta=2e-9)
            if single:
                self.assertEqual(result.forces,((0.,)*3,))

    def test_all_image_kernels_exact_nve_nvt_pressure_continuation(self):
        from matterweave import NoseHoover,TriclinicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s = system()
        for pair in models():
            wrapped = PeriodicImages(pair,image_special_bonds=ImageSpecialBonds(((0,1,-1,0,0),),(.3,.5,.7)))
            for bath in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=TriclinicNPT(.1,.001,.3,1.,shear_axes=('xy',)))):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[wrapped],dt=.0001,steps=12,pressure=True,**bath))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'images.npz'
                    save_checkpoint(path,frames[5])
                    actual = list(restart(path,steps=7,pressure=True))
                    self.assertEqual(len(actual),8)
                    for a,b in zip(actual,frames[5:]):
                        for key in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                        self.assertEqual(a.settings.cell,b.settings.cell)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

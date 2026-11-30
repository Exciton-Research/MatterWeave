"""Variational periodic charges with fixed-magnitude, rotating body dipoles."""

from dataclasses import replace
from itertools import product
from math import cos,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,DipoleEwald,ImageSpecialBonds,LongRangeQEq,PeriodicImages,
                         SpecialBonds,State,evaluate)
from matterweave.charge_response import DipoleChargeResponse

try:
    import numpy as np
except ImportError:
    np = None


def system(slab=False):
    return State((0,1),(1.,2.),((.2,.3,.4),(1.1,.8,1.2)),((.01,.02,0.),(-.02,.01,.01)),
        Cell((4.,5.,6.),(.2,0.,0.),(True,True,not slab)),types=(1,2),charges=(.1,-.1),
        semiaxes=((.1,)*3,)*2,quaternions=((.9,.1,.2,.3),(.8,-.1,.2,.3)),angular_momenta=((.0001,.0002,.0003),)*2)


def direct(slab=False,**params):
    return DipoleEwald(1.9,((1,.2,.1,.3),(2,.1,-.2,.1)),alpha=.6 if slab else 1.,kmax=12 if slab else 7,
                       slab_factor=3. if slab else None,neutralizing_background=True,**params)


class PolarResponse(TestCase):
    def test_charge_derivatives_wrapped_and_slab_full_and_mixed(self):
        for slab,full,images in product((False,True),(False,True),(False,True)):
            if slab and images:
                continue
            s = system(slab)
            p = direct(slab,include_charge_charge=full)
            if images:
                p = PeriodicImages(p,image_special_bonds=ImageSpecialBonds(((0,1,-1,0,0),),coul=(.3,.5,.7)))
            else:
                p = replace(p,special_bonds=SpecialBonds(((0,1),),(1.,)*3,(.3,.5,.7)))
            response = DipoleChargeResponse(s,p)
            phi = response(s.charges)
            for i in range(2):
                energies = []
                for sign in (-1,1):
                    q = list(s.charges)
                    q[i] += sign*1e-6
                    energies.append(evaluate(replace(s,charges=q),[p]).energy)
                self.assertAlmostEqual(phi[i]+response.linear[i],(energies[1]-energies[0])/2e-6,delta=2e-9)

    def test_relaxed_force_torque_cell_derivatives_and_exclusion_charge_shift(self):
        from matterweave.rotation import multiply
        for slab in (False,True):
            s = system(slab)
            p = LongRangeQEq(((1,-1.,10.),(2,1.,12.)),direct(slab),tolerance=1e-12)
            result = evaluate(s,[p],virial=True)
            for i,a in product(range(2),range(3)):
                energies,rotations = [],[]
                for sign in (-1,1):
                    x = [list(row) for row in s.positions]
                    x[i][a] += sign*1e-6
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                    q = list(s.quaternions)
                    turn = (cos(1e-6/2),*(sign*sin(1e-6/2) if b == a else 0. for b in range(3)))
                    q[i] = multiply(turn,q[i])
                    rotations.append(evaluate(replace(s,quaternions=q),[p]).energy)
                self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=3e-9)
                self.assertAlmostEqual(result.torques[i][a],-(rotations[1]-rotations[0])/2e-6,delta=3e-9)
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                if slab and k >= 4:
                    continue
                energies = []
                for sign in (-1,1):
                    h = sign*1e-6
                    x = [tuple(v+h*row[b] if c == a else v for c,v in enumerate(row)) for row in s.positions]
                    v = [tuple(z+h*row[b] if c == a else z for c,z in enumerate(row)) for row in s.cell.vectors]
                    cell = Cell((v[0][0],v[1][1],v[2][2]),(v[1][0],v[2][0],v[2][1]),s.cell.periodic)
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                work = result.virial[k] if k < 3 else result.virial_lower[k-3]
                self.assertAlmostEqual(work,-(energies[1]-energies[0])/2e-6,delta=3e-9)
        # With the charge-charge component disabled, changing one bare mixed
        # exclusion gives an exact analytic change of the neutral dimer charge.
        s,pair = system(),direct(include_charge_charge=False)
        p = LongRangeQEq(((1,0.,10.),(2,0.,12.)),pair,tolerance=1e-12)
        before = p.solve(s).charges
        selected = replace(pair,special_bonds=SpecialBonds(((0,1),),(1.,)*3,(.3,1.,1.)))
        after = replace(p,electrostatics=selected).solve(s).charges
        moments = pair.space_dipoles(s)
        delta = s.displacement(0,1)
        difference = -(.3-1.)*sum((a+b)*d for a,b,d in zip(*moments,delta))/sum(d*d for d in delta)**1.5
        self.assertAlmostEqual(after[0]-before[0],difference/22.,delta=1e-16)


@skipUnless(np is not None,'requires arrays extra')
class PolarMeshPersistence(TestCase):
    def test_mesh_response_gradient_and_exact_rotating_continuation(self):
        from matterweave import DipolePPPM,NoseHoover,TriclinicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        for slab in (False,True):
            s = system(slab)
            base = direct(slab)
            mesh = DipolePPPM(base.cutoff,base.dipoles,alpha=base.alpha,mesh=(32,32,48),order=6,
                             slab_factor=base.slab_factor,neutralizing_background=True)
            p = LongRangeQEq(((1,-1.,10.),(2,1.,12.)),mesh,tolerance=1e-12)
            a,b = evaluate(s,[p],virial=True),evaluate(s,[replace(p,electrostatics=base)],virial=True)
            np.testing.assert_allclose(a.charges,b.charges,rtol=0,atol=2e-7)
            np.testing.assert_allclose(a.forces,b.forces,rtol=0,atol=2e-6)
            response = DipoleChargeResponse(s,mesh)
            for i in range(2):
                energies = []
                for sign in (-1,1):
                    q = list(s.charges)
                    q[i] += sign*1e-6
                    energies.append(evaluate(replace(s,charges=q),[mesh]).energy)
                self.assertAlmostEqual(response(s.charges)[i]+response.linear[i],(energies[1]-energies[0])/2e-6,delta=2e-9)
            baths = ({},dict(nvt=NoseHoover(.1,.3))) if slab else ({},dict(npt=TriclinicNPT(.1,.001,.3,1.)))
            for bath in baths:
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                    charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[p],dt=.0001,steps=6,pressure=True,**bath))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'polar.npz'
                    for split in (0,2):
                        save_checkpoint(path,frames[split])
                        actual = list(restart(path,steps=6-split,pressure=True))
                        self.assertEqual(len(actual),len(frames[split:]))
                        for a,b in zip(actual,frames[split:]):
                            for key in ('positions','velocities','forces','quaternions','angular_momenta','torques','charges'):
                                np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                            self.assertEqual(a.settings.cell,b.settings.cell)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

"""Long-range dipole response and relaxed Ewald/FFT charge-polarization work."""

from dataclasses import replace
from itertools import product
from math import cos,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,DipoleEwald,DipolePPPM,ImageSpecialBonds,InducedDipoles,
    PeriodicImages,PolarizableQEq,SpecialBonds,evaluate)
from matterweave.dipole_response import DipoleResponse
from matterweave.rotation import multiply,to_body
from tests.test_induced_dipoles import system

try:
    import numpy as np
except ImportError:
    np = None


def cases(mesh=True):
    s = system()
    dipoles = ((1,.02,.01,.03),(2,-.01,.04,.02))
    special = SpecialBonds(((0,1),(1,2)),lj=(1.,)*3,coul=(.2,.4,.6))
    for cls in ((DipoleEwald,DipolePPPM) if mesh else (DipoleEwald,)):
        if cls is DipolePPPM and np is None:
            continue
        options = dict(mesh=(12,14,16),order=4) if cls is DipolePPPM else dict(kmax=3)
        base = cls(3.,dipoles,alpha=.8,neutralizing_background=True,**options)
        yield cls.__name__+'-plain',s,base
        yield cls.__name__+'-weighted-noqq',s,replace(base,cutoff=1.1,special_bonds=special,include_charge_charge=False)
        slab = replace(s,cell=Cell((10.,10.,8.),(.3,0.,0.),(True,True,False)),charges=(.1,-.2,.2))
        yield cls.__name__+'-charged-slab',slab,replace(base,slab_factor=3.)
        primitive = replace(s,cell=Cell((2.4,2.6,2.8)),
            positions=((.2,.3,.4),(1.1,.9,.7),(1.6,1.8,1.9)))
        graph = ImageSpecialBonds(((0,1,1,0,0),),coul=(.2,.4,.6))
        yield cls.__name__+'-images',primitive,PeriodicImages(replace(base,cutoff=3.1),image_special_bonds=graph)


def relabeled(s,model,moments):
    inner = model.pair if type(model) is PeriodicImages else model
    rows = tuple((i,*to_body(q,mu)) for i,(q,mu) in enumerate(zip(s.quaternions,moments),1))
    inner = replace(inner,dipoles=rows)
    kernel = replace(model,pair=inner) if type(model) is PeriodicImages else inner
    return replace(s,types=tuple(range(1,len(s.ids)+1))),kernel


class PeriodicMultipoleResponse(TestCase):
    def test_complete_energy_identity_and_all_charge_moment_derivatives(self):
        for name,s,kernel in cases():
            with self.subTest(case=name):
                inner = kernel.pair if type(kernel) is PeriodicImages else kernel
                moments = inner.space_dipoles(s)
                response = DipoleResponse(s,kernel)
                electric,potential = response.apply(s.charges,moments)
                expected = evaluate(s,[kernel]).energy
                actual = .5*(sum(q*v for q,v in zip(s.charges,potential))-
                              sum(a*b for mu,e in zip(moments,electric) for a,b in zip(mu,e)))
                self.assertAlmostEqual(actual,expected,delta=3e-16)
                for i in range(3):
                    energies = [evaluate(replace(s,charges=tuple(q+(sign*1e-6 if j == i else 0.)
                        for j,q in enumerate(s.charges))),[kernel]).energy for sign in (-1,1)]
                    self.assertAlmostEqual(potential[i],(energies[1]-energies[0])/2e-6,delta=4e-11)
                    for a in range(3):
                        energies = []
                        for sign in (-1,1):
                            trial = [list(mu) for mu in moments]
                            trial[i][a] += sign*1e-6
                            state,model = relabeled(s,kernel,trial)
                            energies.append(evaluate(state,[model]).energy)
                        self.assertAlmostEqual(electric[i][a],-(energies[1]-energies[0])/2e-6,delta=4e-11)

    def test_relaxed_cartesian_rotation_and_charge_derivatives(self):
        for name,s,kernel in cases():
            with self.subTest(case=name):
                polar = InducedDipoles(((1,.04,.05,.06),(2,.02,.03,.04)),kernel,field=(.03,-.02,.01))
                target = .1 if 'charged-slab' in name else 0.
                joint = PolarizableQEq(((1,-.2,3.1),(2,.3,4.)),polar,total_charge=target)
                for p in (polar,joint):
                    result = evaluate(s,[p],virial=True)
                    for i,a in ((0,0),(1,2),(2,1)):
                        energies,rotations = [],[]
                        for sign in (-1,1):
                            positions = [list(x) for x in s.positions]
                            positions[i][a] += sign*1e-6
                            energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                            turn = (cos(5e-7),*(sin(sign*5e-7) if c == a else 0. for c in range(3)))
                            orientations = list(s.quaternions)
                            orientations[i] = multiply(turn,orientations[i])
                            rotations.append(evaluate(replace(s,quaternions=orientations),[p]).energy)
                        self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=2e-10)
                        self.assertAlmostEqual(result.torques[i][a],-(rotations[1]-rotations[0])/2e-6,delta=2e-10)
                    if p is joint:
                        self.assertAlmostEqual(sum(result.charges),target,delta=5e-17)
                    work = dict(zip(((0,0),(1,1),(2,2),(1,0),(2,0),(2,1)),
                                    (*result.virial[:3],*result.virial_lower)))
                    for (a,b),expected in work.items():
                        if 'slab' in name and a == 2 and b != 2:
                            continue
                        energies = []
                        for sign in (-1,1):
                            def strain(row):
                                return tuple(v+sign*1e-6*row[a] if c == b else v for c,v in enumerate(row))
                            vectors = [strain(row) for row in s.cell.vectors]
                            cell = Cell((vectors[0][0],vectors[1][1],vectors[2][2]),
                                (vectors[1][0],vectors[2][0],vectors[2][1]),s.cell.periodic)
                            energies.append(evaluate(replace(s,cell=cell,positions=[strain(x) for x in s.positions]),[p]).energy)
                        self.assertAlmostEqual(expected,-(energies[1]-energies[0])/2e-6,delta=2e-10)

    def test_neutrality_mesh_force_mode_and_zero_response_limits(self):
        s = system()
        kernel = DipoleEwald(3.,((1,0.,0.,0.),(2,0.,0.,0.)),kmax=2)
        p = InducedDipoles(((1,.1),(2,.1)),kernel)
        with self.assertRaisesRegex(ValueError,'neutrality'):
            p.solve(replace(s,charges=(.1,.1,.1)))
        with self.assertRaisesRegex(ValueError,'analytic mesh'):
            InducedDipoles(p.polarizabilities,DipolePPPM(3.,kernel.dipoles,differentiation='ik'))
        zero = replace(p,polarizabilities=((1,0.),(2,0.)))
        self.assertEqual(evaluate(s,[zero],virial=True),evaluate(s,[kernel],virial=True))


@skipUnless(np is not None,'requires arrays extra')
class PeriodicPolarizationPersistence(TestCase):
    def test_ewald_mesh_joint_and_fixed_charge_exact_nvt_restart(self):
        from matterweave import NoseHoover
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s = system()
        for name,state,kernel in list(cases())[::2]:
            polar = InducedDipoles(((1,.04,.05,.06),(2,.02,.03,.04)),kernel)
            for p in (polar,PolarizableQEq(((1,-.2,3.1),(2,.3,4.)),polar)):
                frames = list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,
                    charges=state.charges,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,
                    potentials=[p],dt=.001,steps=3,nvt=NoseHoover(.1,.3),pressure=True))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'long-range.npz'
                    save_checkpoint(path,frames[1])
                    actual = list(restart(path,steps=2,pressure=True))
                    for a,b in zip(actual,frames[1:]):
                        for attr in ('positions','forces','charges','quaternions','torques'):
                            np.testing.assert_array_equal(getattr(a,attr),getattr(b,attr))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

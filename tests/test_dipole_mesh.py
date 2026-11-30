"""FFT multipole gradients, full cell work, image sums and body continuation."""

from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,DipoleEwald,DipolePPPM,Ewald,PPPM,PeriodicImages,
                         SpecialBonds,State,evaluate)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.rotation import multiply
from matterweave.runfile import _parse

try:
    import numpy as np
except ImportError:
    np = None


def system(slab=False):
    return State((0,1),(1.,2.),((1.,1.,1.),(3.8,1.6,1.4)),((.01,0.,0.),(-.01,.003,.002)),
                 Cell((8.,9.,4. if slab else 10.),(.4,0.,0.) if slab else (.4,-.2,.3),
                      (True,True,not slab)),types=(1,2),charges=(.4,-.4),
                 semiaxes=((.5,.8,1.1),(.7,.6,.9)),quaternions=((.9,.2,.3,.1),(.8,-.1,.2,.3)),
                 angular_momenta=((.01,.02,.03),(-.01,.03,.01)))


def model(**options):
    return DipolePPPM(3.5,((1,.2,.3,.4),(2,.3,-.1,.2)),alpha=.7,mesh=(24,24,32),order=8,**options)


class MeshParameters(TestCase):
    def test_validation_and_registry_without_numpy(self):
        for options in (dict(mesh=(4,4)),dict(mesh=(True,8,8)),dict(mesh=(8.,8,8)),
                        dict(order=1),dict(order=9),dict(differentiation='finite'),
                        dict(alpha=0.),dict(slab_factor=True),dict(slab_factor=1.)):
            with self.assertRaises(ValueError):
                replace(model(),**options)
        p = model()
        spec = json.loads(json.dumps(potential_spec(p)))
        self.assertNotIn('kmax',spec)
        self.assertEqual(potential_from_spec(spec),p)
        s = system()
        # Optional null slab settings must survive the direct registry and
        # top-level run-file numeric validation for all electrostatic styles.
        for p in (p,DipoleEwald(3.5,p.dipoles),Ewald(3.5),PPPM(3.5)):
            data = dict(version=1,positions=s.positions,box=s.cell.lengths,charges=s.charges,
                        semiaxes=s.semiaxes,types=s.types,potentials=[potential_spec(p)])
            run = _parse(json.loads(json.dumps(data)))
            self.assertEqual(run.potentials[0],p)


@skipUnless(np is not None,'requires arrays extra')
class MeshPhysics(TestCase):
    def test_convergence_charges_dipoles_mixed_background_and_dielectric(self):
        s = system()
        for charges,inc,background in ((s.charges,True,False),((0.,0.),True,False),
                                       ((.4,.2),True,True),(s.charges,False,False)):
            s = replace(s,charges=charges)
            p = model(include_charge_charge=inc,neutralizing_background=background,dielectric=2.)
            direct = DipoleEwald(p.cutoff,p.dipoles,alpha=p.alpha,kmax=14,dielectric=2.,
                                include_charge_charge=inc,neutralizing_background=background)
            b = evaluate(s,[direct],virial=True)
            coarse = evaluate(s,[replace(p,mesh=(12,12,16))])
            for mode in ('analytic','ik'):
                r = evaluate(s,[replace(p,mesh=(40,40,48),differentiation=mode)],virial=True)
                self.assertAlmostEqual(r.energy,b.energy,delta=2e-9)
                for name in ('forces','torques','virial','virial_lower'):
                    np.testing.assert_allclose(getattr(r,name),getattr(b,name),atol=2e-8,rtol=0.)
                self.assertLess(abs(r.energy-b.energy),abs(coarse.energy-b.energy))
                if mode == 'ik':
                    np.testing.assert_allclose(np.sum(r.forces,axis=0),0.,atol=2e-15)

    def test_cartesian_orientation_and_all_nine_affine_derivatives(self):
        s,h = system(),1e-4
        for inc in (True,False):
            p = model(include_charge_charge=inc)
            r = evaluate(s,[p],virial=True)
            for i,axis in product(range(2),range(3)):
                values,turns = [],[]
                for sign in (-1,1):
                    x = np.array(s.positions)
                    x[i,axis] += sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                    turn = (cos(h/2),)+tuple(sign*sin(h/2) if a == axis else 0. for a in range(3))
                    q = list(s.quaternions)
                    q[i] = multiply(turn,q[i])
                    turns.append(evaluate(replace(s,quaternions=q),[p]).energy)
                self.assertAlmostEqual(r.forces[i][axis],-(values[1]-values[0])/(2*h),delta=2e-10)
                self.assertAlmostEqual(r.torques[i][axis],-(turns[1]-turns[0])/(2*h),delta=2e-10)
            tensor = dict(zip(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)),r.virial))
            tensor.update(zip(((1,0),(2,0),(2,1)),r.virial_lower))
            for a,b in product(range(3),repeat=2):
                values = []
                for sign in (-2,-1,1,2):
                    strain = np.eye(3)
                    strain[b,a] += sign*h
                    basis,upper = np.linalg.qr(strain@np.array(s.cell.vectors).T)
                    signs = np.sign(np.diag(upper))
                    basis,upper = basis*signs[None,:],signs[:,None]*upper
                    rotation = basis.T
                    w = np.sqrt(1.+np.trace(rotation))/2.
                    qrot = (w,(rotation[2,1]-rotation[1,2])/(4*w),
                            (rotation[0,2]-rotation[2,0])/(4*w),(rotation[1,0]-rotation[0,1])/(4*w))
                    cell = Cell(np.diag(upper),(upper[0,1],upper[0,2],upper[1,2]))
                    changed = replace(s,positions=np.array(s.positions)@strain.T@basis,cell=cell,
                                      quaternions=[multiply(qrot,q) for q in s.quaternions])
                    values.append(evaluate(changed,[p]).energy)
                derivative = (values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
                self.assertAlmostEqual(-derivative,tensor[a,b],delta=3e-10)

    def test_charge_only_composition_weights_and_mixed_only_linearity(self):
        s,p = system(),model()
        zero = replace(p,dipoles=((1,0.,0.,0.),(2,0.,0.,0.)))
        a = evaluate(s,[zero],virial=True)
        b = evaluate(s,[PPPM(p.cutoff,p.alpha,mesh=p.mesh,order=p.order)],virial=True)
        self.assertAlmostEqual(a.energy,b.energy,delta=3e-16)
        for name in ('forces','virial'):
            np.testing.assert_allclose(getattr(a,name),getattr(b,name),atol=3e-16,rtol=0.)
        full = evaluate(s,[p],virial=True)
        composed = evaluate(s,[replace(p,include_charge_charge=False),
            PPPM(p.cutoff,p.alpha,mesh=p.mesh,order=p.order)],virial=True)
        self.assertAlmostEqual(full.energy,composed.energy,delta=3e-16)
        for name in ('forces','torques','virial','virial_lower'):
            np.testing.assert_allclose(getattr(full,name),getattr(composed,name),atol=3e-16,rtol=0.)
        special = SpecialBonds(((0,1),),(1.,)*3,(.25,1.,1.))
        # Exclusions still correct a pair beyond the real cutoff.
        from matterweave import DipoleCut
        p = replace(p,cutoff=1.)
        a,b = evaluate(s,[p]),evaluate(s,[replace(p,special_bonds=special)])
        bare = evaluate(s,[DipoleCut(3.5,p.dipoles)])
        self.assertAlmostEqual(b.energy-a.energy,-.75*bare.energy,delta=3e-16)
        mixed = replace(p,include_charge_charge=False)
        unit = evaluate(s,[mixed])
        zero = evaluate(replace(s,charges=(0.,0.)),[mixed])
        large = evaluate(replace(s,charges=tuple(1e9*q for q in s.charges)),[mixed])
        self.assertAlmostEqual(large.energy/1e9,unit.energy-zero.energy+zero.energy/1e9,delta=2e-15)

    def test_primitive_cell_self_images_and_lorentz_energy(self):
        s = State((71,),(1.,),((.23,.37,.41),),((0.,0.,0.),),Cell((2.,2.,2.)),semiaxes=((.5,.5,.5),))
        p = PeriodicImages(DipolePPPM(3.53,((1,.2,-.3,.4),),alpha=1.3,
                                      mesh=(40,40,40),order=8))
        r = evaluate(s,[p],virial=True)
        expected = -2*pi*(.2**2+.3**2+.4**2)/(3*8)
        self.assertAlmostEqual(r.energy,expected,delta=2e-10)
        self.assertLess(np.max(abs(np.asarray(r.forces))),2e-9)
        self.assertLess(np.max(abs(np.asarray(r.torques))),2e-9)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)


@skipUnless(np is not None,'requires arrays extra')
class MeshRuns(TestCase):
    def test_all_ensembles_continuation_and_protocol(self):
        from matterweave import NoseHoover,Langevin,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT,AxisNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s,p = replace(system(),cell=Cell((8.,9.,10.))),replace(model(),mesh=(12,12,16),order=6)
        controls = [{},dict(nvt=NoseHoover(.02,.2)),dict(thermostat=Langevin(.02,.2,17,angmom=1.))]
        controls += [dict(npt=cls(.02,.001,.2,1.)) for cls in
                     (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT,AxisNPT)]
        for bath in controls:
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                potentials=[p],dt=.0001,steps=5,pressure=True,**bath))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'mesh.npz'
                save_checkpoint(path,frames[2])
                actual = list(restart(path,steps=3,pressure=True))
            self.assertEqual(len(actual),4)
            for a,b in zip(actual,frames[2:]):
                for name in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                self.assertEqual(a.extended_energy,b.extended_energy)
        for images in (False,True):
            pair = replace(p,cutoff=5.) if images else p
            data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                charges=s.charges,types=s.types,box=s.cell.lengths,semiaxes=s.semiaxes,
                quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                potentials=[potential_spec(PeriodicImages(pair) if images else pair)],dt=.0001,
                special_bonds=dict(bonds=[[0,1]],coul=[.25,1.,1.]),
                stages=[dict(name='heat',steps=3,nvt=dict(temperature=.02,tdamp=.2)),dict(name='free',steps=3)])
            with TemporaryDirectory() as tmp:
                source,path = Path(tmp)/'run.json',Path(tmp)/'run.npz'
                source.write_text(json.dumps(data))
                frames = list(run_protocol(read_run(source),pressure=True))
                save_checkpoint(path,frames[2])
                source.unlink()
                actual = list(restart(path,steps=None,pressure=True))
            self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                np.testing.assert_array_equal(a.forces,b.forces)
                np.testing.assert_array_equal(a.torques,b.torques)


if __name__ == '__main__':
    import unittest
    unittest.main()

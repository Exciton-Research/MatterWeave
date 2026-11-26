"""Periodic multipole energy, all force/torque/work derivatives and continuation."""

from dataclasses import replace
from itertools import product
import json
from math import cos,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (DipoleEwald,DipoleCut,Ewald,Cell,State,SpecialBonds,evaluate,
                         velocity_verlet,NoseHoover,Langevin)
from matterweave.native import potential_from_spec,potential_spec
from matterweave.rotation import multiply

try:
    import numpy as np
except ImportError:
    np = None


def state():
    return State([0,1],[1.,2.],[[1.,1.,1.],[3.8,1.6,1.4]],[[.1,0.,0.],[-.1,.03,.02]],
        Cell([16.]*3,[.4,-.2,.3]),types=[1,2],charges=[.4,-.4],semiaxes=[(.5,.8,1.1),(.7,.6,.9)],
        quaternions=[(.9,.2,.3,.1),(.8,-.1,.2,.3)],angular_momenta=[(.1,.2,.3),(-.1,.3,.1)])


def cut_model():
    return DipoleCut(6.,[(1,.2,.3,.4),(2,.3,-.1,.2)])


def model(**options):
    return DipoleEwald(6.,cut_model().dipoles,alpha=.5,kmax=5,**options)


class PeriodicMultipoles(TestCase):
    def test_independent_cubic_lattice_and_charge_only_limit(self):
        s = State([71],[1.],[(1.2,2.3,3.4)],[(0.,0.,0.)],Cell([12.]*3),semiaxes=[(.5,.5,.5)])
        p = DipoleEwald(5.8,[(1,.2,-.3,.4)],alpha=.6,kmax=15)
        actual = evaluate(s,[p])
        self.assertAlmostEqual(actual.energy,-2.*pi*(.2**2+.3**2+.4**2)/(3.*12.**3),delta=3e-16)
        self.assertLess(max(abs(v) for row in actual.forces+actual.torques for v in row),2e-16)
        s = state()
        p = replace(model(),dipoles=((1,0.,0.,0.),(2,0.,0.,0.)),dielectric=2.)
        special = SpecialBonds([(0,1)],lj=(1.,1.,1.),coul=(.25,1.,1.))
        for background in (False,True):
            s = replace(s,charges=[.4,-.3 if background else -.4])
            a = evaluate(s,[replace(p,neutralizing_background=background,special_bonds=special)],virial=True)
            b = evaluate(s,[Ewald(p.cutoff,p.alpha,p.kmax,p.dielectric,background,special)],virial=True)
            self.assertAlmostEqual(a.energy,b.energy,delta=2e-16)
            for first,second in ((a.virial,b.virial),*zip(a.forces,b.forces)):
                for x,y in zip(first,second):
                    self.assertAlmostEqual(x,y,delta=2e-16)
            self.assertEqual(a.torques,((0.,0.,0.),)*2)

    def test_complete_force_torque_and_cell_derivatives(self):
        s,h = state(),1e-5
        for p in (model(dielectric=2.3),model(include_charge_charge=False),
                  model(special_bonds=SpecialBonds([(0,1)],lj=(1.,1.,1.),coul=(.25,1.,1.))),
                  model(neutralizing_background=True)):
            s = replace(state(),charges=[.4,-.3]) if p.neutralizing_background else state()
            actual = evaluate(s,[p],virial=True)
            for i,axis in product(range(2),range(3)):
                values = []
                for sign in (-1,1):
                    x = [list(row) for row in s.positions]
                    x[i][axis] += sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(-(values[1]-values[0])/(2.*h),actual.forces[i][axis],delta=2e-11)
                values = []
                for sign in (-1,1):
                    turn = [cos(h/2.),0.,0.,0.]
                    turn[axis+1] = sign*sin(h/2.)
                    q = list(s.quaternions)
                    q[i] = multiply(turn,q[i])
                    values.append(evaluate(replace(s,quaternions=q),[p]).energy)
                self.assertAlmostEqual(-(values[1]-values[0])/(2.*h),actual.torques[i][axis],delta=2e-11)
            # Restricted-triclinic affine deformations exercise the diagonal
            # and lower shear moments. Rotation invariance fixes the other
            # three moments independently through the total body torque.
            for a,b in ((0,0),(1,1),(2,2),(1,0),(2,0),(2,1)):
                energies = []
                for sign in (-1,1):
                    rows = [list(row) for row in s.cell.vectors]
                    x = [list(row) for row in s.positions]
                    for row in rows+x:
                        row[b] += sign*h*row[a]
                    cell = Cell([rows[i][i] for i in range(3)],[rows[1][0],rows[2][0],rows[2][1]])
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                value = actual.virial[a] if a == b else actual.virial_lower[((1,0),(2,0),(2,1)).index((a,b))]
                self.assertAlmostEqual(-(energies[1]-energies[0])/(2.*h),value,delta=3e-11)
            for index,(upper,lower) in enumerate(((5,2),(4,1),(3,0))):
                sign = -1. if index == 1 else 1.
                self.assertAlmostEqual(sign*(actual.virial[upper]-actual.virial_lower[lower])+
                                       sum(t[index] for t in actual.torques),0.,delta=2e-16)

    def test_composition_weights_images_and_split_convergence(self):
        s,p = state(),model()
        actual = evaluate(s,[p],virial=True)
        composed = evaluate(s,[replace(p,include_charge_charge=False),Ewald(p.cutoff,p.alpha,p.kmax)],virial=True)
        self.assertAlmostEqual(actual.energy,composed.energy,delta=2e-16)
        for first,second in ((actual.virial,composed.virial),(actual.virial_lower,composed.virial_lower),
                             *zip(actual.forces,composed.forces),*zip(actual.torques,composed.torques)):
            for x,y in zip(first,second):
                self.assertAlmostEqual(x,y,delta=2e-16)
        weighted = replace(p,cutoff=2.,special_bonds=SpecialBonds([(0,1)],lj=(1.,1.,1.),coul=(.25,1.,1.)))
        full = evaluate(s,[replace(weighted,special_bonds=None)],virial=True)
        bare = evaluate(s,[cut_model()],virial=True)
        result = evaluate(s,[weighted],virial=True)
        self.assertAlmostEqual(result.energy-full.energy,-.75*bare.energy,delta=2e-16)
        for field in ('forces','torques'):
            for a,b,c in zip(getattr(result,field),getattr(full,field),getattr(bare,field)):
                for x,y,z in zip(a,b,c):
                    self.assertAlmostEqual(x-y,-.75*z,delta=2e-16)
        shifted = replace(s,positions=[s.positions[0],tuple(x+v for x,v in zip(s.positions[1],s.cell.cartesian((2.,-3.,1.))))])
        result = evaluate(shifted,[p],virial=True)
        self.assertAlmostEqual(result.energy,actual.energy,delta=3e-16)
        scaled = evaluate(s,[replace(p,dielectric=2.)],virial=True)
        self.assertEqual(scaled.energy,.5*actual.energy)
        for alpha in (.35,.5):
            result = evaluate(s,[replace(p,cutoff=7.,alpha=alpha,kmax=16)],virial=True)
            if alpha == .35:
                baseline = result
            else:
                self.assertAlmostEqual(result.energy,baseline.energy,delta=2e-11)
                for a,b in zip(result.forces,baseline.forces):
                    for x,y in zip(a,b):
                        self.assertAlmostEqual(x,y,delta=2e-11)

    def test_invalid_options_geometry_and_inactive_overlaps(self):
        for options in (dict(alpha=0.),dict(alpha=1e300),dict(cutoff=0.),dict(cutoff=1e-300),dict(kmax=True),
                        dict(kmax=0),dict(dielectric=-1.),dict(include_charge_charge=1),dict(neutralizing_background=1)):
            with self.assertRaises(ValueError):
                replace(model(),**options)
        for s in (replace(state(),cell=None),replace(state(),cell=Cell([16.]*3,periodic=(True,True,False))),
                  replace(state(),charges=[.4,-.3]),replace(state(),positions=[(0.,0.,0.)]*2)):
            with self.assertRaises(ValueError):
                evaluate(s,[model()])
        inactive = replace(state(),charges=[0.,0.],positions=[(0.,0.,0.)]*2)
        p = replace(model(),dipoles=((1,0.,0.,0.),(2,0.,0.,0.)))
        self.assertEqual(evaluate(inactive,[p]).energy,0.)
        with self.assertRaises(ValueError):
            evaluate(state(),[replace(model(),dipoles=((1,0.,0.,1.),))])
        from matterweave import ChargeEquilibration
        qeq = ChargeEquilibration([(1,1.,10.),(2,2.,10.)],cutoff=6.)
        with self.assertRaisesRegex(ValueError,'charge-dependent'):
            evaluate(state(),[qeq,model()])

    def test_mixed_only_energy_has_no_quadratic_charge_cancellation(self):
        s,p = replace(state(),charges=[1.,-1.]),model(include_charge_charge=False)
        unit = evaluate(s,[p])
        zero = evaluate(replace(s,charges=[0.,0.]),[p])
        large = evaluate(replace(s,charges=[1e9,-1e9]),[p])
        expected = zero.energy+1e9*(unit.energy-zero.energy)
        self.assertAlmostEqual(large.energy/expected,1.,delta=2e-15)
        for name in ('forces','torques'):
            for a,b,c in zip(getattr(unit,name),getattr(zero,name),getattr(large,name)):
                for x,y,z in zip(a,b,c):
                    self.assertAlmostEqual(z/1e9,x-y+y/1e9,delta=1e-15)

    def test_nve_energy_convergence_and_scalar_reversal(self):
        s,p = state(),model()
        errors = []
        for dt in (.004,.002):
            frames = list(velocity_verlet(s,[p],dt,round(.08/dt),virial=True))
            initial = frames[0][0].kinetic_energy+frames[0][1].energy
            errors.append(max(abs(current.kinetic_energy+ev.energy-initial) for current,ev in frames))
        self.assertLess(errors[1],.27*errors[0])
        last,_ = frames[-1]
        reverse = replace(last,velocities=[tuple(-x for x in row) for row in last.velocities],
                          angular_momenta=[tuple(-x for x in row) for row in last.angular_momenta])
        restored,_ = list(velocity_verlet(reverse,[p],.002,40))[-1]
        for name in ('positions','quaternions'):
            for a,b in zip(getattr(restored,name),getattr(s,name)):
                for x,y in zip(a,b):
                    self.assertAlmostEqual(x,y,delta=2e-13)


@skipUnless(np is not None,'requires arrays extra')
class PeriodicBodyRuns(TestCase):
    def test_nine_cell_derivatives_with_rotated_restricted_basis(self):
        # QR rotates each general strained lattice back to the restricted
        # representation without changing its physical energy. Rotate its
        # body frames too, so the laboratory dipoles remain fixed by strain.
        s,p,h = state(),model(),1e-4
        actual = evaluate(s,[p],virial=True)
        tensor = dict(zip(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)),actual.virial))
        tensor.update(zip(((1,0),(2,0),(2,1)),actual.virial_lower))
        for a,b in product(range(3),repeat=2):
            energies = []
            for sign in (-2,-1,1,2):
                strain = np.eye(3)
                strain[b,a] += sign*h
                basis,upper = np.linalg.qr(strain@np.array(s.cell.vectors).T)
                signs = np.sign(np.diag(upper))
                basis,upper = basis*signs[None,:],signs[:,None]*upper
                rotation = basis.T
                w = np.sqrt(1.+np.trace(rotation))/2.
                qrot = (w,(rotation[2,1]-rotation[1,2])/(4.*w),
                        (rotation[0,2]-rotation[2,0])/(4.*w),(rotation[1,0]-rotation[0,1])/(4.*w))
                cell = Cell(np.diag(upper),(upper[0,1],upper[0,2],upper[1,2]))
                changed = replace(s,positions=np.array(s.positions)@strain.T@basis,cell=cell,
                                  quaternions=[multiply(qrot,q) for q in s.quaternions])
                energies.append(evaluate(changed,[p]).energy)
            derivative = (energies[0]-8.*energies[1]+8.*energies[2]-energies[3])/(12.*h)
            self.assertAlmostEqual(-derivative,tensor[a,b],delta=3e-11)

    def test_thermal_and_cell_work_energy_convergence(self):
        from matterweave.array_md import periodic_md
        from matterweave.npt import IsotropicNPT,StressNPT
        s,p = replace(state(),cell=Cell([16.]*3)),model()
        for controls in (dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.00002,.3,2.)),
                         dict(npt=StressNPT(.1,.00002,.3,2.,deviatoric=(1e-5,-1e-5,0.,2e-6,-3e-6,1e-6)))):
            errors = []
            for dt in (.004,.002):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                    potentials=[p],dt=dt,steps=round(.08/dt),**controls))
                errors.append(max(abs(f.extended_energy-frames[0].extended_energy) for f in frames))
            self.assertLess(errors[1],.27*errors[0])

    def test_direct_and_mesh_charge_solvers_ignore_cell_scalar_types(self):
        from matterweave import PPPM
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s = replace(state(),cell=Cell([16.]*3))
        restored = replace(s,cell=Cell(np.array(s.cell.lengths),np.array(s.cell.tilts)))
        for p in (Ewald(6.,.5,5),model(),PPPM(cutoff=6.,alpha=.5,mesh=(12,12,12))):
            a,b = evaluate(s,[p],virial=True),evaluate(restored,[p],virial=True)
            self.assertEqual(a,b)
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                potentials=[p],dt=.002,steps=4,pressure=True))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[1])
                for a,b in zip(restart(path,steps=3,pressure=True),frames[1:]):
                    np.testing.assert_array_equal(a.forces,b.forces)
                    np.testing.assert_array_equal(a.positions,b.positions)
                    self.assertEqual(a.potential_energy,b.potential_energy)

    def test_scalar_arrays_and_every_ensemble_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.npt import IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
        s,p = replace(state(),cell=Cell([16.]*3)),model()
        scalar = list(velocity_verlet(s,[p],.002,6,virial=True))
        controls = [{},dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,517,angmom=1.))]
        controls += [dict(npt=cls(.1,.00002,.3,2.)) for cls in (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)]
        for control in controls:
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,
                potentials=[p],dt=.002,steps=6,pressure=True,**control))
            if not control:
                for (current,ev),frame in zip(scalar,frames):
                    np.testing.assert_allclose(current.positions,frame.positions,rtol=0.,atol=2e-15)
                    np.testing.assert_allclose(ev.forces,frame.forces,rtol=0.,atol=2e-15)
                    np.testing.assert_allclose(ev.torques,frame.torques,rtol=0.,atol=2e-15)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','quaternions','angular_momenta','torques'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                    self.assertEqual(a.extended_energy,b.extended_energy)

    def test_run_file_topology_protocol_and_registry(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s,p = state(),model()
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,types=s.types,
            box=s.cell.lengths,charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,
            angular_momenta=s.angular_momenta,potentials=[potential_spec(p)],dt=.002,
            special_bonds=dict(bonds=[[0,1]],coul=[.25,1.,1.]),
            stages=[dict(name='heat',steps=3,nvt=dict(temperature=.1,tdamp=.3)),dict(name='free',steps=3)])
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'restart.npz'
            source.write_text(json.dumps(data))
            run = read_run(source)
            self.assertIsInstance(run.potentials[0].special_bonds,SpecialBonds)
            frames = list(run_protocol(run,pressure=True))
            save_checkpoint(path,frames[2])
            source.unlink()
            for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.quaternions,b.quaternions)
                np.testing.assert_array_equal(a.forces,b.forces)
                np.testing.assert_array_equal(a.torques,b.torques)


if __name__ == '__main__':
    import unittest
    unittest.main()

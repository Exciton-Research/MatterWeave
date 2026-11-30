"""Vacuum-extended slab electrostatics, energy derivatives and continuation."""

from dataclasses import replace
from itertools import product
import json
from math import fsum, isfinite, pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from matterweave import AxisNPT, Cell, Ewald, NoseHoover, PPPM, PeriodicImages, SpecialBonds, State, evaluate
from matterweave.native import potential_from_spec, potential_spec
from matterweave.runfile import _parse

try:
    import numpy as np
except ImportError:
    np = None


def system(charged=False, tilted=False):
    return State((0,1,2,3), (1.,2.,1.,1.5),
                 ((1.,1.8,.3),(1.1,1.,1.),(2.2,1.1,1.5),(2.4,1.9,2.7)),
                 ((.01,0.,0.),(0.,.01,0.),(0.,0.,.01),(-.01,0.,0.)),
                 Cell((8.,7.,3.), (.6 if tilted else 0.,0.,0.), (True,True,False)),
                 charges=(1.,-1.,.5,.25 if charged else -.5))


def correction(s, factor, dielectric):
    # Independent, uncentered expression from the reference equations.
    q = fsum(s.charges)
    m = fsum(qi*p[2] for qi,p in zip(s.charges,s.positions))
    second = fsum(qi*p[2]**2 for qi,p in zip(s.charges,s.positions))
    c = 2*pi/(s.cell.volume*factor*dielectric)
    energy = c*(m*m-q*second-q*q*(s.cell.lengths[2]*factor)**2/12)
    force = tuple((0.,0.,-2*c*qi*(m-q*p[2])) for qi,p in zip(s.charges,s.positions))
    return energy, force, (energy,energy,-energy,0.,0.,0.)


class SlabParameters(TestCase):
    def test_parameters_and_geometry(self):
        for cls in (Ewald,PPPM):
            for factor in (True,False,0,1,-2,float('inf'),float('nan'),'3'):
                with self.subTest(cls=cls.__name__,factor=factor), self.assertRaises(ValueError):
                    cls(slab_factor=factor)
            p = cls(slab_factor=3.)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            with self.assertRaisesRegex(ValueError,'PeriodicImages'):
                PeriodicImages(p)
        p = Ewald(cutoff=2.5,slab_factor=3.)
        s = system()
        for cell in (None,Cell((8,7,3)),Cell((8,7,3),periodic=(False,True,False))):
            with self.assertRaisesRegex(ValueError,'periodic x/y and open z'):
                evaluate(replace(s,cell=cell),[p])
        for tilt in ((0.,.1,0.),(0.,0.,.1)):
            with self.assertRaisesRegex(ValueError,'only xy tilt'):
                evaluate(replace(s,cell=replace(s.cell,tilts=tilt)),[p])
        for z in (-.001,3.001):
            with self.assertRaisesRegex(ValueError,'physical z bounds'):
                evaluate(replace(s,positions=((1.,1.,z),)+s.positions[1:]),[p])
        with self.assertRaisesRegex(ValueError,'neutrality'):
            evaluate(system(charged=True),[p])
        # The ordinary solver retains its existing fully periodic contract.
        with self.assertRaisesRegex(ValueError,'fully periodic'):
            evaluate(s,[replace(p,slab_factor=None)])

    def test_analytic_neutral_and_charged_corrections(self):
        for charged,tilted,factor in product((False,True),(False,True),(2.,3.)):
            s = system(charged,tilted)
            p = Ewald(cutoff=2.5,alpha=.8,kmax=5,dielectric=2.,
                      neutralizing_background=charged,slab_factor=factor)
            padded = replace(s,cell=Cell((8.,7.,3.*factor),s.cell.tilts))
            base = evaluate(padded,[replace(p,slab_factor=None)],virial=True)
            actual = evaluate(s,[p],virial=True)
            energy,forces,virial = correction(s,factor,p.dielectric)
            self.assertAlmostEqual(actual.energy-base.energy,energy,delta=5e-16)
            for a,b,c in zip(sum(actual.forces,()),sum(base.forces,()),sum(forces,())):
                self.assertAlmostEqual(a-b,c,delta=5e-16)
            for a,b,c in zip(actual.virial,base.virial,virial):
                self.assertAlmostEqual(a-b,c,delta=5e-16)
            # No original geometry or solver parameters were changed.
            self.assertEqual(s.cell.periodic,(True,True,False))
            self.assertEqual(p.slab_factor,factor)

    def test_forces_normal_and_in_plane_cell_work(self):
        for charged in (False,True):
            s = system(charged,True)
            p = Ewald(cutoff=2.5,alpha=.8,kmax=5,slab_factor=3.,neutralizing_background=charged)
            r = evaluate(s,[p],virial=True)
            for i,axis in product(range(4),range(3)):
                energies = []
                for sign in (-1,1):
                    x = [list(row) for row in s.positions]
                    x[i][axis] += sign*1e-6
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(r.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=2e-9)
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1))):
                energies = []
                for sign in (-1,1):
                    h = sign*1e-6
                    x = [tuple(v+h*row[b] if axis == a else v for axis,v in enumerate(row)) for row in s.positions]
                    vectors = [tuple(v+h*row[b] if axis == a else v for axis,v in enumerate(row)) for row in s.cell.vectors]
                    cell = Cell((vectors[0][0],vectors[1][1],vectors[2][2]),
                                (vectors[1][0],0.,0.),s.cell.periodic)
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                self.assertAlmostEqual(r.virial[k],-(energies[1]-energies[0])/2e-6,delta=3e-9)

    def test_translation_exclusions_and_zero_charge(self):
        s = system(True,True)
        p = Ewald(cutoff=2.5,alpha=.8,kmax=5,slab_factor=3.,neutralizing_background=True)
        full = evaluate(s,[p],virial=True)
        for shift in ((0.,0.,.1),s.cell.vectors[1]):
            x = [tuple(a+b for a,b in zip(row,shift)) for row in s.positions]
            r = evaluate(replace(s,positions=x),[p],virial=True)
            self.assertAlmostEqual(r.energy,full.energy,delta=2e-15)
            for a,b in zip(sum(r.forces,()),sum(full.forces,())):
                self.assertAlmostEqual(a,b,delta=2e-15)
        special = SpecialBonds(((0,3),),lj=(1.,)*3,coul=(.25,1.,1.))
        excluded = evaluate(s,[replace(p,special_bonds=special)])
        delta = s.displacement(0,3)
        radius = sum(v*v for v in delta)**.5
        self.assertAlmostEqual(excluded.energy-full.energy,-.75*s.charges[0]*s.charges[3]/radius,delta=2e-15)
        zero = replace(s,charges=(0.,)*4,positions=((1.,1.,1.),)*4)
        self.assertEqual(evaluate(zero,[p]).energy,0.)

    def test_real_pairs_never_wrap_in_open_direction(self):
        # A small padding factor would create an erroneous real pair across
        # the extended z boundary if the reciprocal cell leaked into distances.
        s = State((0,1),(1.,1.),((1.,1.,.1),(1.,1.,2.9)),((0.,0.,0.),)*2,
                  Cell((8.,8.,3.),periodic=(True,True,False)),charges=(1.,-1.))
        from matterweave.electrostatics import _ewald_geometry, _ewald_real
        view = _ewald_geometry(s,1.1)
        forces = [[0.,0.,0.],[0.,0.,0.]]
        self.assertEqual(_ewald_real(view,1.,.8,1.,forces,None),0.)
        self.assertEqual(forces,[[0.,0.,0.],[0.,0.,0.]])
        # An open physical width does not limit the real-space cutoff, even
        # when the vacuum-extended width is also below twice that cutoff.
        thin = replace(s,cell=Cell((8.,8.,.1),periodic=(True,True,False)),
                       positions=((1.,1.,.01),(2.,1.,.09)))
        self.assertTrue(isfinite(evaluate(thin,[Ewald(cutoff=2.5,kmax=3,slab_factor=3.)]).energy))


@skipUnless(np is not None,'requires arrays extra')
class SlabArrays(TestCase):
    def test_serial_array_agreement_and_deleted_protocol_input(self):
        from matterweave import velocity_verlet
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = system(charged=True,tilted=True)
        p = Ewald(cutoff=2.5,kmax=5,slab_factor=3.,neutralizing_background=True)
        serial = list(velocity_verlet(s,[p],.0001,4))
        arrays = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,
                      charges=s.charges,potentials=[p],dt=.0001,steps=4))
        self.assertEqual(len(serial),len(arrays))
        for (a,result),b in zip(serial,arrays):
            np.testing.assert_allclose(a.positions,b.positions,atol=2e-15,rtol=0.)
            np.testing.assert_allclose(a.velocities,b.velocities,atol=2e-15,rtol=0.)
            np.testing.assert_allclose(result.forces,b.forces,atol=2e-15,rtol=0.)
        for p in (p,PPPM(cutoff=2.5,mesh=(16,16,24),slab_factor=3.,neutralizing_background=True)):
            data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                charges=s.charges,box=s.cell.lengths,tilts=s.cell.tilts,periodic=s.cell.periodic,
                potentials=[potential_spec(p)],dt=.0001,
                stages=[dict(name='thermal',steps=3,nvt=dict(temperature=.02,tdamp=.2)),
                        dict(name='free',steps=4)])
            with TemporaryDirectory() as tmp:
                source,path = Path(tmp)/'slab.json',Path(tmp)/'slab.npz'
                source.write_text(json.dumps(data))
                frames = list(run_protocol(read_run(source),pressure=True))
                save_checkpoint(path,frames[2])
                source.unlink()
                continued = list(restart(path,steps=None,pressure=True))
            self.assertEqual(len(continued),len(frames)-2)
            for a,b in zip(continued,frames[2:]):
                for name in ('positions','velocities','forces'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_mesh_convergence_and_energy_gradient(self):
        for charged,tilted in product((False,True),repeat=2):
            s = system(charged,tilted)
            direct = Ewald(cutoff=2.5,alpha=.8,kmax=10,slab_factor=3.,neutralizing_background=charged)
            expected = evaluate(s,[direct],virial=True)
            for mode in ('analytic','ik'):
                p = PPPM(cutoff=2.5,alpha=.8,mesh=(32,32,48),order=8,
                         slab_factor=3.,neutralizing_background=charged,differentiation=mode)
                actual = evaluate(s,[p],virial=True)
                self.assertAlmostEqual(actual.energy,expected.energy,delta=3e-8)
                np.testing.assert_allclose(actual.forces,expected.forces,atol=2e-7,rtol=0.)
                np.testing.assert_allclose(actual.virial,expected.virial,atol=3e-7,rtol=0.)
                if mode == 'ik':
                    np.testing.assert_allclose(np.sum(actual.forces,axis=0),0.,atol=2e-15)
                else:
                    for axis in range(3):
                        energies = []
                        for sign in (-1,1):
                            x = np.array(s.positions)
                            x[0,axis] += sign*1e-6
                            energies.append(evaluate(replace(s,positions=x),[p]).energy)
                        self.assertAlmostEqual(actual.forces[0][axis],-(energies[1]-energies[0])/2e-6,delta=2e-9)

    def test_restart_nve_nvt_xy_pressure_and_runfile(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart, save_checkpoint
        s = system()
        for p in (Ewald(cutoff=2.5,kmax=4,slab_factor=3.),
                  PPPM(cutoff=2.5,mesh=(16,16,24),slab_factor=3.)):
            for bath in ({},dict(nvt=NoseHoover(.02,.2)),
                         dict(npt=AxisNPT(.02,.001,.2,1.,axes=('x','y'),couple='xy'))):
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,
                    charges=s.charges,potentials=[p],dt=.0001,steps=5,pressure=True,**bath))
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'slab.npz'
                    save_checkpoint(path,frames[2])
                    continued = list(restart(path,steps=3,pressure=True))
                self.assertEqual(len(continued),4)
                for a,b in zip(continued,frames[2:]):
                    for name in ('positions','velocities','forces'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                    self.assertEqual(a.settings.box[2],3.)
                    self.assertEqual(a.settings.cell.periodic,(True,True,False))
        data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                    charges=s.charges,box=s.cell.lengths,periodic=s.cell.periodic,
                    special_bonds=dict(bonds=[[0,1]],coul=[0.,.5,1.]),
                    potentials=[dict(style='ewald',cutoff=2.5,kmax=4,slab_factor=3.)])
        run = _parse(json.loads(json.dumps(data)))
        self.assertEqual(run.potentials[0].special_bonds.coul,(0.,.5,1.))
        self.assertTrue(np.isfinite(evaluate(run.state,run.potentials).energy))


if __name__ == '__main__':
    import unittest
    unittest.main()

"""Independent hot/cold Drude baths, kinetic transforms and exact restart."""

from dataclasses import asdict,replace
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,DrudeLangevin,HarmonicBonds,State,drude_kinetics,velocity_verlet)

try:
    import numpy as np
except ImportError:
    np = None


def system():
    return State((10,20,30),(2.,.1,3.),((1.,1.,1.),(1.03,1.02,1.01),(3.,2.,1.)),
        ((.1,-.2,.3),(-.3,.4,-.1),(.2,.3,-.4)),Cell((10.,)*3))


class ReducedBaths(TestCase):
    def test_exact_reduced_drag_group_selection_and_source_zero_rule(self):
        s = system()
        zero = ((0.,)*3,)*3
        bath = DrudeLangevin(0.,.3,7,pairs=((10,20),),drude_temperature=0.,drude_damp=.02)
        for selected in (None,(10,),(10,20),(20,),(30,)):
            p = replace(bath,particles=selected)
            actual = p._forces(s,zero,.001,p._rows(s.ids))
            if selected == (20,):self.assertEqual(actual,zero)
            elif selected == (30,):self.assertEqual(actual[:2],zero[:2])
            else:
                mc,md = s.masses[:2]
                m = mc+md
                mu = mc*md/m
                for a in range(3):
                    com = (mc*s.velocities[0][a]+md*s.velocities[1][a])/m
                    relative = s.velocities[1][a]-s.velocities[0][a]
                    fc = -m/.3*com
                    fd = -mu/.02*relative
                    self.assertAlmostEqual(actual[0][a],mc/m*fc-fd,delta=2e-15)
                    self.assertAlmostEqual(actual[1][a],md/m*fc+fd,delta=2e-15)
        corrected = replace(bath,zero=True)
        actual = corrected._forces(s,zero,.001,corrected._rows(s.ids))
        for a in range(3):self.assertAlmostEqual(fsum(row[a] for row in actual),0.,delta=9e-16)
        # Source zero=yes removes complete COM bath force, including drag.
        single = replace(bath,zero=True,particles=(10,))
        forces = single._forces(s,zero,.001,single._rows(s.ids))
        for a in range(3):self.assertAlmostEqual(forces[0][a]+forces[1][a],0.,delta=8e-16)

    def test_kinetic_partition_and_explicit_degrees_of_freedom(self):
        s = system()
        k = drude_kinetics(s,((10,20),))
        total = .5*sum(m*sum(v*v for v in row) for m,row in zip(s.masses,s.velocities))
        self.assertAlmostEqual(k.com_kinetic+k.internal_kinetic,total,delta=2e-16)
        self.assertEqual((k.com_dof,k.internal_dof),(6,3))
        self.assertAlmostEqual(k.com_temperature,k.com_kinetic/3)
        self.assertAlmostEqual(k.internal_temperature,2*k.internal_kinetic/3)
        selected = drude_kinetics(s,((10,20),),particles=(10,),extra_com_dof=3)
        self.assertEqual(selected.com_dof,0)
        self.assertEqual(selected.com_temperature,0.)
        self.assertEqual(selected.internal_kinetic,k.internal_kinetic)
        self.assertEqual(drude_kinetics(s,((10,20),),particles=(20,)).internal_dof,0)

    def test_gaussian_variances_independent_streams_and_ramps(self):
        s = replace(system(),velocities=((0.,)*3,)*3)
        bath = DrudeLangevin(.3,.2,41,pairs=((10,20),),drude_temperature=.01,drude_damp=.04,drude_seed=42)
        zeros = ((0.,)*3,)*3
        com,internal = [],[]
        m = sum(s.masses[:2]);mu = s.masses[0]*s.masses[1]/m
        for step in range(2000):
            f = bath._forces(replace(s,step=step),zeros,.001,range(3))
            for a in range(3):
                com.append((f[0][a]+f[1][a])/(2*.3*m/.2/.001)**.5)
                internal.append((s.masses[0]/m*f[1][a]-s.masses[1]/m*f[0][a])/(2*.01*mu/.04/.001)**.5)
        n = len(com)
        for values in (com,internal):
            self.assertLess(abs(fsum(values)/n),.04)
            self.assertLess(abs(fsum(v*v for v in values)/n-1),.05)
        self.assertLess(abs(fsum(a*b for a,b in zip(com,internal))/n),.04)
        ramp = replace(bath,final_temperature=.6,ramp_steps=10,final_drude_temperature=.02)
        self.assertAlmostEqual(ramp.target(5),.45)
        self.assertAlmostEqual(ramp.internal_target(5),.015)
        self.assertEqual(ramp.internal_target(20),.02)
        driftless = replace(bath,zero=True)
        f = driftless._forces(s,zeros,.001,range(3))
        for a in range(3):self.assertAlmostEqual(fsum(row[a] for row in f),0.,delta=2e-14)

    def test_invalid_groups_pairs_temperatures_and_spin_controls(self):
        s = system()
        p = DrudeLangevin(.1,.3,7,pairs=((10,20),))
        for changes in (dict(pairs=()),dict(pairs=((10,20),(20,30))),dict(drude_temperature=-1.),
            dict(drude_damp=0.),dict(drude_seed=True),dict(final_drude_temperature=.2),dict(omega=True),dict(angmom=1.)):
            with self.assertRaises(ValueError):replace(p,**changes)
        with self.assertRaisesRegex(ValueError,'unknown particle'):
            replace(p,pairs=((10,40),))._rows(s.ids)
        with self.assertRaisesRegex(ValueError,'degrees of freedom'):
            p.kinetics(s,extra_com_dof=7)

    @skipUnless(np is not None,'requires arrays extra')
    def test_serial_array_warm_restart_and_deleted_protocol(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        scalar_frame, = periodic_md(((0.,)*3,)*2,((.1,0.,0.),(-.2,0.,0.)),(8.,)*3,steps=0)
        scalar_kinetic = drude_kinetics(scalar_frame,((0,1),))
        self.assertAlmostEqual(scalar_kinetic.com_kinetic+scalar_kinetic.internal_kinetic,.025)
        s = replace(system(),ids=(0,1,2))
        p = DrudeLangevin(.1,.3,7,pairs=((0,1),),drude_temperature=.001,drude_damp=.02,zero=True,
            final_temperature=.2,ramp_steps=10,final_drude_temperature=.002)
        bonds = HarmonicBonds(((0,1),),4.,0.)
        frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,bonds=bonds,
            thermostat=p,dt=.0001,steps=8,pressure=True))
        serial = list(velocity_verlet(s,[bonds],.0001,8,thermostat=p))
        for f,(state,result) in zip(frames,serial):
            np.testing.assert_allclose(f.positions,state.positions,atol=1e-14,rtol=0.)
            np.testing.assert_allclose(f.forces,result.forces,atol=1e-12,rtol=0.)
            self.assertEqual(p.kinetics(f),drude_kinetics(f,p.pairs))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'bath.npz'
            save_checkpoint(path,frames[3])
            actual = list(restart(path,steps=5,pressure=True))
            for a,b in zip(actual,frames[3:]):
                self.assertEqual(a.settings.thermostat,p)
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.velocities,b.velocities)
                np.testing.assert_array_equal(a.forces,b.forces)
            source = Path(tmp)/'run.json'
            bath = dict(style='langevin_drude',**asdict(p))
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                box=s.cell.lengths,dt=.0001,potentials=[dict(style='bonds',bonds=bonds.bonds,stiffness=4.,length=0.)],
                stages=[dict(name='warm',steps=4,thermostat=bath),dict(name='cold',steps=4,thermostat=bath)])))
            full = list(run_protocol(read_run(source)))
            save_checkpoint(path,full[2])
            source.unlink()
            for a,b in zip(restart(path,steps=6,pressure=True),full[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)


if __name__ == '__main__':
    import unittest
    unittest.main()

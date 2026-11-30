"""Collective angular velocity, singular axes and dimensionless rank decisions."""

from dataclasses import replace
from itertools import product
from math import cos,fsum,sin
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,group_rotation,group_angular_velocity,group_rotation_energy,
    GroupRotation,inertia_tensor,angular_momentum)
from tests.test_gyration import axes_cloud
from tests.test_mofff import system
from tests.test_mass_rotation import point_oracle

try:
    import numpy as np
except ImportError:
    np=None


def rotating(s,omega=(.1,-.2,.3)):
    mass=fsum(s.masses);center=tuple(fsum(m*row[k] for m,row in zip(s.masses,s.positions))/mass for k in range(3));relative=tuple(tuple(v-c for v,c in zip(row,center)) for row in s.positions);cross=lambda r:(omega[1]*r[2]-omega[2]*r[1],omega[2]*r[0]-omega[0]*r[2],omega[0]*r[1]-omega[1]*r[0]);return replace(s,velocities=tuple(cross(row) for row in relative))


def near_line():
    return rotating(State((17,23,41),(1.,)*3,((-1.,1e-4,0.),(1.,1e-4,0.),(0.,-2e-4,0.)),((0.,)*3,)*3))


class GroupRotationPhysics(TestCase):
    def test_closed_rigid_rotation_velocity_energy_and_rank(self):
        omega=(.1,-.2,.3);s=rotating(axes_cloud());r=group_rotation(s);self.assertIsInstance(r,GroupRotation);self.assertEqual(r.rank,3)
        for a,b in zip(r.angular_velocity,omega):self.assertAlmostEqual(a,b,delta=1e-16)
        self.assertAlmostEqual(r.kinetic_energy,s.kinetic_energy,delta=4e-16);self.assertEqual(group_angular_velocity(s),r.angular_velocity);self.assertEqual(group_rotation_energy(s),r.kinetic_energy)
        self.assertTrue(all(abs(v)<2e-16 for v in r.residual_angular_momentum));line=rotating(axes_cloud((1.,0.,0.)));r=group_rotation(line);self.assertEqual(r.rank,2)
        for a,b in zip(r.angular_velocity,(0.,-.2,.3)):self.assertAlmostEqual(a,b,delta=1e-16)
        self.assertAlmostEqual(r.kinetic_energy,line.kinetic_energy,delta=3e-17)

    def test_singular_rotated_rod_and_rotation_covariance(self):
        angle=.37;c=cos(angle);s=sin(angle);rotate=lambda v:(c*v[0]-s*v[1],s*v[0]+c*v[1],v[2]);base=rotating(axes_cloud((1.,0.,0.)));a=group_rotation(base);current=replace(base,positions=tuple(rotate(row) for row in base.positions),velocities=tuple(rotate(row) for row in base.velocities));b=group_rotation(current);self.assertEqual(b.rank,2)
        for x,y in zip(b.angular_velocity,rotate(a.angular_velocity)):self.assertAlmostEqual(x,y,delta=2e-16)
        self.assertAlmostEqual(a.kinetic_energy,b.kinetic_energy,delta=5e-17)

    def test_relative_rank_threshold_and_unit_covariance(self):
        base=near_line();a=group_rotation(base);self.assertEqual(a.rank,3);projected=group_rotation(base,eigen_tolerance=1e-6);self.assertEqual(projected.rank,2);self.assertEqual(projected.angular_velocity[0],0.);self.assertGreater(abs(projected.residual_angular_momentum[0]),1e-10)
        for original in (base,rotating(axes_cloud())):
            reference=group_rotation(original)
            for length,mass,velocity in product((1e-50,1.,1e50),(1e-50,1e50),(1e-50,1e50)):
                s=replace(original,positions=tuple(tuple(v*length for v in row) for row in original.positions),velocities=tuple(tuple(v*velocity for v in row) for row in original.velocities),masses=tuple(v*mass for v in original.masses));r=group_rotation(s);self.assertEqual(r.rank,3);tensor,momentum=point_oracle(s);expected=tuple(momentum[k]/tensor[k] for k in range(3))
                # The near-linear x moment subtracts nearly equal products.
                # Its condition number amplifies product rounding; compare
                # against exact moments of the actual scaled input floats.
                for x,y in zip(r.angular_velocity,expected):self.assertAlmostEqual((x/velocity)*length,(y/velocity)*length,delta=1e-13 if original is base else 3e-16)
                self.assertAlmostEqual(((r.kinetic_energy/mass)/velocity)/velocity,reference.kinetic_energy,delta=4e-16)
        extreme=State((1,2,3),(1.,)*3,((-1e150,1.,0.),(1e150,1.,0.),(0.,-2.,0.)),((0.,0.,1e-300),(0.,0.,1e-300),(0.,0.,-2e-300)));r=group_rotation(extreme,eigen_tolerance=0.);self.assertEqual(r.rank,3);self.assertAlmostEqual(r.angular_velocity[0]/1e-300,1.,delta=6e-16)

    def test_single_finite_spin_and_empty_groups(self):
        omega=(.1,.2,.3);sphere=State((17,),(2.,),((1.,2.,3.),),((.1,.2,.3),),radii=(.5,),angular_velocities=(omega,));self.assertEqual(group_rotation(sphere).rank,0);r=group_rotation(sphere,intrinsic=True);self.assertEqual(r.rank,3)
        for a,b in zip(r.angular_velocity,omega):self.assertAlmostEqual(a,b,delta=6e-17)
        self.assertAlmostEqual(r.kinetic_energy,sphere.rotational_kinetic_energy,delta=2e-18);self.assertEqual(group_rotation(sphere,ids=()).rank,0);self.assertEqual(group_angular_velocity(sphere,ids=()),(0.,)*3)

    def test_groups_boosts_limits_and_independent_numpy_solve(self):
        s=system();a=group_rotation(s);boosted=replace(s,velocities=tuple(tuple(v+d for v,d in zip(row,(2.,3.,4.))) for row in s.velocities))
        for x,y in zip(a.angular_velocity,group_angular_velocity(boosted)):self.assertAlmostEqual(x,y,delta=3e-15)
        for kwargs in (dict(ids=(999,)),dict(intrinsic=1),dict(max_atoms=1),dict(eigen_tolerance=1.),dict(eigen_tolerance=-1.)):
            with self.assertRaises(ValueError):group_rotation(s,**kwargs)
        if np is not None:
            xx,yy,zz,xy,yz,xz=inertia_tensor(s);matrix=np.array(((xx,xy,xz),(xy,yy,yz),(xz,yz,zz)));expected=np.linalg.solve(matrix,angular_momentum(s));np.testing.assert_allclose(a.angular_velocity,expected,rtol=1e-13,atol=1e-15)


@skipUnless(np is not None,'requires arrays extra')
class GroupRotationContinuation(TestCase):
    def test_collective_rotation_after_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return group_rotation(current),group_rotation(current,intrinsic=True)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

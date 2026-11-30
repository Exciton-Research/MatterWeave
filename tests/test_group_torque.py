#!/usr/bin/env python3
"""Collective rigid acceleration, singular projections and saved force phase."""

from dataclasses import replace
import json
from math import fsum
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import GroupTorqueDrive,State,Cell,evaluate,NoseHoover,Langevin,AxisNPT
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def cross(a,b):return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])


def square(omega=(.1,.2,.3)):
    positions=((-1.,-2.,0.),(-1.,2.,0.),(1.,-2.,0.),(1.,2.,0.));return State((4,9,2,7),(1.,)*4,positions,tuple(cross(omega,x) for x in positions),Cell((20.,)*3))


class GroupTorque(TestCase):
    def test_independent_dimer_tangential_and_centripetal_forces(self):
        s=State((0,1),(2.,)*2,((-3.,0.,0.),(3.,0.,0.)),((0.,-1.2,0.),(0.,1.2,0.)));p=GroupTorqueDrive((0.,0.,1.8));r=p.response(s);self.assertEqual(r.rank,2);self.assertAlmostEqual(r.angular_velocity[2],.4,places=15);self.assertAlmostEqual(r.angular_acceleration[2],.05,places=15)
        for actual,expected in zip(r.forces,((.96,-.3,0.),(-.96,.3,0.))):
            for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,places=14)
        self.assertAlmostEqual(r.power,1.8*.4,places=14);self.assertEqual(evaluate(s,[p]).energy,0.)

    def test_diagonal_euler_equation_for_anisotropic_rigid_rotation(self):
        omega=(.1,.2,.3);s=square(omega);p=GroupTorqueDrive((.7,-.4,.2));r=p.response(s);moments=(16.,4.,20.);inertial=cross(omega,tuple(I*w for I,w in zip(moments,omega)));alpha=tuple((T-u)/I for T,u,I in zip(p.torque,inertial,moments))
        for a,b in zip(r.angular_acceleration,alpha):self.assertAlmostEqual(a,b,places=15)
        for point,actual in zip(s.positions,r.forces):
            expected=tuple(a+b for a,b in zip(cross(alpha,point),cross(omega,cross(omega,point))))
            for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,places=14)
        for a,b in zip(r.applied_torque,p.torque):self.assertAlmostEqual(a,b,places=14)

    def test_translation_boost_permutation_and_intrinsic_spin_independence(self):
        s=square();p=GroupTorqueDrive((.7,-.4,.2));r=p.response(s);moved=replace(s,positions=tuple(tuple(x+d for x,d in zip(row,(13.,17.,19.))) for row in s.positions),velocities=tuple(tuple(v+b for v,b in zip(row,(.7,-.3,.2))) for row in s.velocities));q=p.response(moved)
        for a,b in zip(r.forces,q.forces):
            for x,y in zip(a,b):self.assertAlmostEqual(x,y,places=13)
        order=(3,1,0,2);permuted=replace(s,ids=tuple(s.ids[i] for i in order),positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order));self.assertEqual(p.response(permuted).forces,tuple(r.forces[i] for i in order));sphere=replace(s,radii=(.3,)*4,angular_velocities=((10.,20.,30.),)*4);self.assertEqual(p.response(sphere),r)
        for k in range(3):self.assertAlmostEqual(fsum(f[k] for f in r.forces),0.,places=14)

    def test_singular_modes_empty_groups_and_selected_torque(self):
        s=State((0,1),(1.,)*2,((-1.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2);p=GroupTorqueDrive((2.,0.,0.));r=p.response(s);self.assertEqual(r.applied_torque,(0.,)*3);self.assertEqual(r.residual_torque,(2.,0.,0.));self.assertEqual(r.rank,2);self.assertEqual(r.forces,((0.,)*3,)*2)
        for selected in ((),(0,)):
            q=replace(p,particles=selected).response(s);self.assertEqual(q.rank,0);self.assertEqual(q.forces,((0.,)*3,)*2)
        q=GroupTorqueDrive((0.,0.,1.),particles=(2,4,9)).response(square());self.assertEqual(q.forces[3],(0.,)*3);self.assertAlmostEqual(q.applied_torque[2],1.,places=13)

    def test_zero_requested_torque_retains_centripetal_acceleration(self):
        s=square((0.,0.,.3));p=GroupTorqueDrive((0.,)*3);r=p.response(s);self.assertTrue(any(any(f) for f in r.forces));self.assertAlmostEqual(r.power,0.,places=14)
        for point,f in zip(s.positions,r.forces):
            for x,v in zip(point,f):self.assertAlmostEqual(v,-.09*x,places=14)

    def test_step_formulas_full_force_moment_and_serialization(self):
        s=replace(square(),step=7);p=GroupTorqueDrive(('A*s',0.,'.2'),parameters=(('A',.01),),virial_mode='position');r=p.response(s);self.assertEqual(r.requested_torque,(.07,0.,.2));self.assertEqual(potential_from_spec(potential_spec(p)),p);result=evaluate(s,[p],virial=True);components=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))
        for actual,(a,b) in zip(result.virial+result.virial_lower,components):self.assertAlmostEqual(actual,fsum(x[a]*f[b] for x,f in zip(s.positions,r.forces)),places=14)
        self.assertEqual(evaluate(s,[replace(p,virial_mode='none')],virial=True).virial,(0.,)*6)

    def test_validation_and_shape_independent_velocity_dependence(self):
        for options in (dict(torque=(1.,2.)),dict(torque=(True,0.,0.)),dict(torque=('rc',0.,0.)),dict(torque=(0.,)*3,eigen_tolerance=1.),dict(torque=(0.,)*3,particles=(4,4)),dict(torque=(0.,)*3,virial_mode='force')):
            with self.assertRaises(ValueError):GroupTorqueDrive(**options)
        for p in (GroupTorqueDrive((0.,)*3,particles=(999,)),GroupTorqueDrive((0.,)*3,max_atoms=2)):
            with self.assertRaises(ValueError):evaluate(square(),[p])
        p=GroupTorqueDrive((0.,)*3);self.assertNotEqual(evaluate(square(),[p]).forces,evaluate(square((0.,)*3),[p]).forces)


@skipUnless(np is not None,'requires arrays extra')
class GroupTorqueFrames(TestCase):
    def test_point_sphere_body_ensembles_exact_cached_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=square();p=GroupTorqueDrive((.07,-.04,.02))
        with TemporaryDirectory() as tmp:
            for shape in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,quaternions=((1.,0.,0.,0.),)*4,angular_momenta=((.01,.02,.03),)*4)):
                for options in ({},dict(nvt=NoseHoover(.2,.3)),dict(thermostat=Langevin(.2,.3,93)),dict(npt=AxisNPT(.2,.001,.3,1.,axes=('z',)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],dt=.0002,steps=12,pressure=True,**shape,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[7]);after=list(restart(path,steps=5,pressure=True));self.assertEqual(len(after),6);self.assertIsNone(frames[-1].extended_energy)
                    for a,b in zip(after,frames[7:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(p.response(a),p.response(b))

    def test_deleted_input_protocol_preserves_group_drive_clock(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=square()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,potentials=[potential_spec(GroupTorqueDrive(('.001*s',0.,.02)))],dt=.0002,stages=[dict(name='nve',steps=8),dict(name='nvt',steps=8,nvt=dict(temperature=.2,tdamp=.3))])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[4]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[4:]))
            for a,b in zip(after,frames[4:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.velocities,b.velocities);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

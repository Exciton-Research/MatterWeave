"""Net force, torque origins, finite-body couples and independent virtual power."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import cos,sin,ulp
from unittest import TestCase,skipUnless

from matterweave import State,Cell,Evaluation,ForceMoments,force_moments,group_force,group_torque
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


FORCES=((.2,-.1,.3),(-.3,.1,.2),(.1,.4,-.2),(0.,-.2,.1))
TORQUES=((.01,.02,.03),(-.02,.01,.03),(.03,-.01,.02),(.02,.03,-.01))


def oracle(s,forces,torques=None,ids=None,origin=None,intrinsic=False):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;indices=tuple(i for i,pid in enumerate(s.ids) if ids is None or pid in ids);mass=sum(D(s.masses[i]) for i in indices);center=tuple(map(D,origin)) if origin is not None else tuple(sum(D(s.masses[i])*D(s.positions[i][k]) for i in indices)/mass for k in range(3)) if indices else (D(0),)*3;rows=tuple(tuple(D(v)-c for v,c in zip(s.positions[i],center)) for i in indices);forces=tuple(tuple(map(D,row)) for row in forces);torques=((D(0),)*3,)*len(s.ids) if torques is None else tuple(tuple(map(D,row)) for row in torques);net=tuple(sum(forces[i][k] for i in indices) for k in range(3));orbital=tuple(sum(row[a]*forces[i][b]-row[b]*forces[i][a] for i,row in zip(indices,rows)) for a,b in ((1,2),(2,0),(0,1)));spin=tuple(sum(torques[i][k] for i in indices) for k in range(3)) if intrinsic else (D(0),)*3;angular=s.spin_angular_velocities if intrinsic else None;angular=((0.,)*3,)*len(s.ids) if angular is None else angular;power=sum(forces[i][k]*D(s.velocities[i][k])+(torques[i][k]*D(angular[i][k]) if intrinsic else D(0)) for i in indices for k in range(3));return tuple(map(float,net)),tuple(map(float,orbital)),tuple(map(float,spin)),float(power)


class ForceMomentPhysics(TestCase):
    def test_closed_force_couple_and_rigid_rotation_power(self):
        s=State((17,-7),(1.,1.),((-1.,0.,0.),(1.,0.,0.)),((0.,-.3,0.),(0.,.3,0.)),radii=(.2,.2),angular_velocities=((0.,0.,.2),)*2);f=((0.,-2.,0.),(0.,2.,0.));t=((0.,0.,.1),)*2;r=force_moments(s,f,torques=t,intrinsic=True);self.assertIsInstance(r,ForceMoments);self.assertEqual(r.force,(0.,)*3);self.assertEqual(r.orbital_torque,(0.,0.,4.));self.assertEqual(r.intrinsic_torque,(0.,0.,.2));self.assertEqual(r.torque,(0.,0.,4.2));self.assertAlmostEqual(r.power,1.24,delta=3e-16);self.assertEqual(group_torque(s,f,torques=t),(0.,0.,4.));self.assertEqual(group_force(s,f,ids=(17,)),f[0]);self.assertEqual(force_moments(s,f).power,1.2)

    def test_literal_100_digit_selected_moments_and_evaluation_inputs(self):
        s=replace(system(),masses=(1.,2.,3.,4.),radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);evaluation=Evaluation(0.,FORCES,torques=TORQUES)
        for ids,origin,intrinsic in product((None,(0,2),(1,),()),(None,(.5,-.3,.2)),(False,True)):
            expected=oracle(s,FORCES,TORQUES,ids,origin,intrinsic);r=force_moments(s,evaluation,ids=ids,origin=origin,intrinsic=intrinsic)
            for actual,target in zip((r.force,r.orbital_torque,r.intrinsic_torque),expected[:3]):
                for a,b in zip(actual,target):self.assertAlmostEqual(a,b,delta=3e-16)
            self.assertAlmostEqual(r.power,expected[3],delta=1e-17);self.assertEqual(r.force,group_force(s,evaluation,ids=ids));self.assertEqual(r.torque,group_torque(s,evaluation,ids=ids,origin=origin,intrinsic=intrinsic))

    def test_origin_shift_and_boost_power_identities(self):
        s=system();r=force_moments(s,FORCES);d=(.2,-.3,.4);origin=tuple(a+b for a,b in zip(r.origin,d));shifted=force_moments(s,FORCES,origin=origin);fx,fy,fz=r.force;dx,dy,dz=d;expected=tuple(a-b for a,b in zip(r.torque,(dy*fz-dz*fy,dz*fx-dx*fz,dx*fy-dy*fx)))
        for a,b in zip(shifted.torque,expected):self.assertAlmostEqual(a,b,delta=3e-16)
        boosted=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,d)) for row in s.velocities));expected_power=r.power+sum(a*b for a,b in zip(d,r.force))
        # The boosted input velocities and net-force product round separately.
        # The literal 100-digit test checks the actual stored inputs above.
        self.assertAlmostEqual(force_moments(boosted,FORCES).power,expected_power,delta=3*ulp(expected_power))

    def test_large_translation_and_rotation_covariance(self):
        s=State(range(4),(1.,2.,1.,2.),((0.,1.,2.),(2.,3.,4.),(4.,1.,0.),(6.,3.,2.)),((0.,)*3,)*4);r=force_moments(s,FORCES);shift=2.**45;moved=replace(s,positions=tuple(tuple(v+shift for v in row) for row in s.positions));self.assertEqual(force_moments(moved,FORCES).torque,r.torque)
        angle=.37;c=cos(angle);si=sin(angle);rotate=lambda row:(c*row[0]-si*row[1],si*row[0]+c*row[1],row[2]);rotated=replace(s,positions=tuple(map(rotate,s.positions)));actual=force_moments(rotated,tuple(map(rotate,FORCES)))
        for a,b in zip(actual.torque,rotate(r.torque)):self.assertAlmostEqual(a,b,delta=4e-16)

    def test_body_world_angular_velocity_and_reciprocal_units(self):
        s=State((0,),(2.,),((1.,2.,3.),),((0.,)*3,),semiaxes=((1.,2.,3.),),angular_momenta=((.4*13*.1,.4*10*.2,.4*5*.3),));r=force_moments(s,((0.,)*3,),torques=((1.,2.,3.),),intrinsic=True);self.assertAlmostEqual(r.power,1.4,delta=3e-16);self.assertEqual(r.torque,(1.,2.,3.))
        for length,force in ((1e-200,1e200),(1e200,1e-200)):
            s=State((0,1),(1.,1.),((-length,0.,0.),(length,0.,0.)),((0.,-length,0.),(0.,length,0.)));r=force_moments(s,((0.,-force,0.),(0.,force,0.)));self.assertAlmostEqual(r.torque[2],2.,delta=3e-16);self.assertAlmostEqual(r.power,2.,delta=3e-16)

    def test_validation_and_independent_force_only_query(self):
        s=system()
        for kwargs in (dict(torques=()),dict(ids=(999,)),dict(origin=(float('nan'),0.,0.)),dict(intrinsic=1),dict(max_atoms=1)):
            with self.assertRaises(ValueError):force_moments(s,FORCES,**kwargs)
        for rows in (FORCES[:3],FORCES+((0.,)*3,),((float('inf'),0.,0.),)*4):
            with self.assertRaises(ValueError):group_force(s,rows)
        with self.assertRaises(ValueError):force_moments(s,Evaluation(0.,FORCES),torques=TORQUES)
        extreme=State((0,1),(1.,1.),((1e308,0.,0.),(-1e308,0.,0.)),((0.,)*3,)*2);self.assertEqual(group_force(extreme,((1.,0.,0.),(-1.,0.,0.))),(0.,)*3)
        self.assertEqual(force_moments(s,FORCES,ids=()).torque,(0.,)*3)


@skipUnless(np is not None,'requires arrays extra')
class ForceMomentContinuation(TestCase):
    def test_force_observables_after_exact_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);evaluation=Evaluation(frame.potential_energy,frame.forces,torques=frame.torques);return tuple(force_moments(current,evaluation,ids=ids,intrinsic=intrinsic) for ids,intrinsic in product((None,(0,2)),(False,True)))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

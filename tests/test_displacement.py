"""Unwrapped configuration moves, seeded offsets and rigid body orientations."""

from dataclasses import fields,replace
from decimal import Decimal,localcontext
from itertools import product
from math import cos,hypot,pi,sin,sqrt
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,NMPair,evaluate,displace_particles,translate_particles,
    displace_ramp,displace_random,rotate_particles,velocity_initialization)
from matterweave.rotation import multiply,to_space
from tests.test_mofff import system
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def rotation_oracle(positions,axis,angle,origin=(0.,0.,0.)):
    """100-digit Rodrigues matrix using stored double sine/cosine values."""
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;axis=tuple(map(D,axis));length=sum(v*v for v in axis).sqrt();x,y,z=(v/length for v in axis);c=D(cos(angle));s=D(sin(angle));a=1-c;matrix=((c+a*x*x,a*x*y-s*z,a*x*z+s*y),(a*y*x+s*z,c+a*y*y,a*y*z-s*x),(a*z*x-s*y,a*z*y+s*x,c+a*z*z));origin=tuple(map(D,origin));rows=[]
        for row in positions:
            delta=tuple(D(v)-p for v,p in zip(row,origin));rows.append(tuple(float(p+sum(r*v for r,v in zip(line,delta))) for p,line in zip(origin,matrix)))
        return tuple(rows)


class DisplacementPhysics(TestCase):
    def test_translation_fields_lattice_and_unselected_metadata(self):
        s=system();delta=(.25,-.5,.75);a=translate_particles(s,delta,ids=(0,2));b=displace_particles(s,(delta,)*4,ids=iter((0,2)));self.assertEqual(a,b)
        for i,row in enumerate(s.positions):self.assertEqual(a.positions[i],tuple(v+d for v,d in zip(row,delta)) if i in (0,2) else row)
        self.assertEqual(translate_particles(s,delta,lattice=(2.,3.,4.)).positions,translate_particles(s,(.5,-1.5,3.)).positions)
        for field in fields(s):
            if field.name!='positions':self.assertEqual(getattr(a,field.name),getattr(s,field.name))
        planar=translate_particles(s,(.25,-.5,100.),dimension=2);self.assertEqual(tuple(row[2] for row in planar.positions),tuple(row[2] for row in s.positions));self.assertIs(translate_particles(s,delta,ids=()),s)

    def test_clamped_ramp_generators_and_unwrapped_delta(self):
        s=State(range(5),(1.,)*5,tuple((0.,y,0.) for y in (-1.,0.,1.,2.,3.)),((0.,)*3,)*5);r=displace_ramp(s,'x',(-2.,4.),'y',(0.,2.),ids=iter((0,1,2,3,4)));self.assertEqual(tuple(row[0] for row in r.positions),(-2.,-2.,1.,4.,4.));self.assertEqual(tuple(row[1] for row in r.positions),(-1.,0.,1.,2.,3.))
        s=system();moved=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)));a=displace_ramp(s,'x',(-.1,.2),'y',(1.,4.));b=displace_ramp(moved,'x',(-.1,.2),'y',(1.,4.))
        for p0,p1,q0,q1 in zip(s.positions,a.positions,moved.positions,b.positions):self.assertAlmostEqual(p1[0]-p0[0],q1[0]-q0[0],delta=4e-15)
        self.assertNotEqual(b.positions,displace_ramp(moved,'x',(-.1,.2),'y',(1.,4.),wrapped=False).positions)

    def test_coordinate_random_streams_bounds_and_permutation(self):
        s=system();amp=(.2,-.1,.3);r=displace_random(s,amp,81797);raw=velocity_initialization(s,.2,81797,loop='geom',remove_linear=False).raw_velocities
        for mass,old,new,sample in zip(s.masses,s.positions,r.positions,raw):
            for a,b,v,bound in zip(old,new,sample,amp):self.assertAlmostEqual(b-a,2*bound*v*sqrt(mass),delta=5e-16);self.assertLessEqual(abs(b-a),abs(bound)+5e-16)
        other=permuted(s,(2,0,3,1));out=displace_random(other,amp,81797);self.assertEqual(dict(zip(s.ids,r.positions)),dict(zip(other.ids,out.positions)));self.assertEqual(displace_random(replace(s,masses=(2.,3.,4.,5.)),amp,81797).positions,r.positions)
        planar=displace_random(s,(.2,.1,0.),81797,dimension=2);self.assertEqual(tuple(row[2] for row in planar.positions),tuple(row[2] for row in s.positions))
        origin=State((0,),(1.,),((0.,)*3,),((0.,)*3,));self.assertTrue(all(abs(v)<=1e308 for v in displace_random(origin,(1e308,)*3,81797).positions[0]));self.assertNotEqual(displace_random(origin,(1e-200,)*3,81797).positions[0],(0.,)*3)

    def test_closed_rotation_quaternion_composition_and_fixed_spin(self):
        s=State((0,1),(1.,1.),((1.,0.,0.),(0.,1.,0.)),((.1,.2,.3),)*2,semiaxes=((.2,.3,.4),(0.,)*3),angular_momenta=((.01,.02,.03),(0.,)*3));r=rotate_particles(s,(0.,0.,1.),pi/2);expected=((0.,1.,0.),(-1.,0.,0.))
        for row,target in zip(r.positions,expected):
            for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=1e-16)
        q=(cos(pi/4),0.,0.,sin(pi/4));self.assertEqual(r.quaternions[0],multiply(q,s.quaternions[0]));self.assertEqual(r.quaternions[1],s.quaternions[1]);self.assertEqual(r.angular_momenta,s.angular_momenta);self.assertEqual(r.velocities,s.velocities);self.assertIs(rotate_particles(s,(0.,0.,1.),0.),s)
        about=rotate_particles(s,(0.,0.,1.),pi/2,origin=(1.,1.,0.));self.assertAlmostEqual(about.positions[0][0],2.,delta=3e-16);self.assertAlmostEqual(about.positions[0][1],1.,delta=3e-16)

    def test_100_digit_rotation_axis_and_length_range(self):
        s=replace(system(),cell=None);axis=(1.,2.,3.);angle=.37;origin=(.5,-.3,.2);r=rotate_particles(s,axis,angle,origin=origin);expected=rotation_oracle(s.positions,axis,angle,origin)
        for row,target in zip(r.positions,expected):
            for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=1e-15)
        for axis_scale in (1e-200,1e200):self.assertEqual(rotate_particles(s,(axis_scale,0.,0.),angle).positions,rotate_particles(s,(1.,0.,0.),angle).positions)
        for scale in (1e-200,1e200):
            scaled=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions));actual=rotate_particles(scaled,axis,angle);target=rotation_oracle(s.positions,axis,angle)
            for row,expected in zip(actual.positions,target):
                for a,b in zip(row,expected):self.assertAlmostEqual(a/scale,b,delta=2e-15)

    def test_open_force_covariance_and_two_dimensional_geometry(self):
        s=replace(system(),cell=None);p=NMPair(epsilon=.03);axis=(1.,2.,3.);angle=.37;unit=tuple(v/hypot(*axis) for v in axis);q=(cos(angle/2),*(v*sin(angle/2) for v in unit));a=evaluate(s,(p,));b=evaluate(rotate_particles(s,axis,angle),(p,));self.assertAlmostEqual(a.energy,b.energy,delta=2e-16)
        for row,target in zip(b.forces,(to_space(q,row) for row in a.forces)):
            for x,y in zip(row,target):self.assertAlmostEqual(x,y,delta=1e-15)
        planar=rotate_particles(s,(0.,0.,-1.),angle,dimension=2);self.assertEqual(tuple(row[2] for row in planar.positions),tuple(row[2] for row in s.positions))

    def test_invalid_fields_axes_groups_and_resource_limits(self):
        s=system()
        for function,args,kwargs in ((displace_particles,((),),{}),(translate_particles,((1.,2.,float('nan')),),{}),(translate_particles,((1.,2.,3.),),dict(max_atoms=1)),(translate_particles,((1.,2.,3.),),dict(lattice=(1.,0.,1.))),(displace_ramp,('x',(0.,1.),'y',(1.,1.)),{}),(displace_ramp,('z',(0.,1.),'y',(0.,1.)),dict(dimension=2)),(displace_random,((.1,)*3,0),{}),(displace_random,((.1,)*3,81797),dict(max_draws=4)),(displace_random,((.1,)*3,81797),dict(dimension=2)),(rotate_particles,((0.,)*3,.1),{}),(rotate_particles,((1.,0.,0.),.1),dict(dimension=2)),(rotate_particles,((0.,0.,1.),float('inf')),{}),(rotate_particles,((0.,0.,1.),.1),dict(ids=(999,)))):
            with self.assertRaises(ValueError):function(s,*args,**kwargs)


@skipUnless(np is not None,'requires arrays extra')
class DisplacementContinuation(TestCase):
    def test_identical_snapshot_transforms_after_exact_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return (translate_particles(current,(.1,-.2,.3)),displace_ramp(current,'x',(-.1,.2),'y',(1.,4.)),displace_random(current,(.1,.2,.3),81797),rotate_particles(current,(1.,2.,3.),.37,origin=(2.,2.,2.)))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

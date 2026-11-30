"""Independent parallel-axis moments, finite spin and rigid-rotation identities."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import cos,fsum,sin,sqrt
from unittest import TestCase,skipUnless

from matterweave import State,Cell,inertia_tensor,angular_momentum
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


def point_oracle(s,ids=None):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;indices=tuple(i for i,pid in enumerate(s.ids) if ids is None or pid in ids);mass=sum(D(s.masses[i]) for i in indices)
        if not mass:return (0.,)*6,(0.,)*3
        center=tuple(sum(D(s.masses[i])*D(s.positions[i][k]) for i in indices)/mass for k in range(3));tensor=[D(0)]*6;momentum=[D(0)]*3;axes=((0,0),(1,1),(2,2),(0,1),(1,2),(0,2))
        for i in indices:
            r=tuple(D(v)-c for v,c in zip(s.positions[i],center));v=tuple(map(D,s.velocities[i]));m=D(s.masses[i])
            for k,(a,b) in enumerate(axes):tensor[k]+=m*(sum(r[j]**2 for j in range(3) if j!=a) if a==b else -r[a]*r[b])
            for k,(a,b) in enumerate(((1,2),(2,0),(0,1))):momentum[k]+=m*(r[a]*v[b]-r[b]*v[a])
        return tuple(map(float,tensor)),tuple(map(float,momentum))


def multiply_tensor(tensor,omega):
    xx,yy,zz,xy,yz,xz=tensor;matrix=((xx,xy,xz),(xy,yy,yz),(xz,yz,zz))
    return tuple(fsum(a*b for a,b in zip(row,omega)) for row in matrix)


class MassRotationPhysics(TestCase):
    def test_100_digit_unwrapped_point_inertia_and_orbital_momentum(self):
        s=replace(system(),masses=(1.,2.,3.,4.));s=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)))
        for ids in (None,s.ids[::2],(),(s.ids[0],)):
            tensor,momentum=point_oracle(s,ids)
            for a,b in zip(inertia_tensor(s,ids=ids)+angular_momentum(s,ids=ids),tensor+momentum):self.assertAlmostEqual(a,b,delta=max(2e-15,abs(b)*4e-16))
        self.assertEqual(inertia_tensor(s),inertia_tensor(replace(s,cell=None)))

    def test_sphere_parallel_axis_terms_and_intrinsic_spin(self):
        s=replace(system(),radii=(.2,.3,.4,.5),angular_velocities=((.1,.2,.3),)*4);point,momentum=point_oracle(s);spin=fsum(.4*m*r*r for m,r in zip(s.masses,s.radii));expected=tuple(v+(spin if k<3 else 0.) for k,v in enumerate(point));l=tuple(v+spin*w for v,w in zip(momentum,(.1,.2,.3)))
        for a,b in zip(inertia_tensor(s)+angular_momentum(s),expected+l):self.assertAlmostEqual(a,b,delta=1e-15)
        for a,b in zip(inertia_tensor(s,intrinsic=False)+angular_momentum(s,intrinsic=False),point+momentum):self.assertAlmostEqual(a,b,delta=1e-15)
        one=replace(s,ids=(17,),positions=((2.,3.,4.),),velocities=((.2,.1,.3),),masses=(2.,),types=(1,),charges=(0.,),radii=(.5,),angular_velocities=((.1,.2,.3),));self.assertEqual(inertia_tensor(one),(.2,.2,.2,0.,0.,0.))

    def test_rotated_ellipsoid_intrinsic_tensor_and_stored_world_spin(self):
        angle=.37;c=cos(angle);s=sin(angle);mass=2.;a,b,d=.2,.3,.4;principal=(mass*(b*b+d*d)/5,mass*(a*a+d*d)/5,mass*(a*a+b*b)/5);state=State((17,),(mass,),((2.,3.,4.),),((.1,.2,.3),),semiaxes=((a,b,d),),quaternions=((cos(angle/2),0.,0.,sin(angle/2)),),angular_momenta=((.01,.02,.03),));expected=(c*c*principal[0]+s*s*principal[1],s*s*principal[0]+c*c*principal[1],principal[2],s*c*(principal[0]-principal[1]),0.,0.)
        for x,y in zip(inertia_tensor(state),expected):self.assertAlmostEqual(x,y,delta=6e-17)
        self.assertEqual(angular_momentum(state),(.01,.02,.03));self.assertEqual(angular_momentum(state,intrinsic=False),(0.,)*3)

    def test_rigid_rotation_identity_energy_and_velocity_boost(self):
        s=system();omega=(.1,-.2,.3);center=tuple(fsum(row[k] for row in s.positions)/4 for k in range(3));vectors=tuple(tuple(v-c for v,c in zip(row,center)) for row in s.positions);cross=lambda r:(omega[1]*r[2]-omega[2]*r[1],omega[2]*r[0]-omega[0]*r[2],omega[0]*r[1]-omega[1]*r[0]);s=replace(s,velocities=tuple(cross(row) for row in vectors),radii=(.2,)*4,angular_velocities=(omega,)*4);tensor=inertia_tensor(s);momentum=angular_momentum(s);expected=multiply_tensor(tensor,omega)
        for x,y in zip(momentum,expected):self.assertAlmostEqual(x,y,delta=4e-16*max(1.,abs(y)))
        self.assertAlmostEqual(s.kinetic_energy,.5*fsum(a*b for a,b in zip(momentum,omega)),delta=5e-17)
        boosted=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,(10.,20.,30.))) for row in s.velocities))
        for x,y in zip(angular_momentum(boosted),momentum):self.assertAlmostEqual(x,y,delta=6e-15)

    def test_dimensional_products_empty_groups_and_invalid_limits(self):
        s=system();base=inertia_tensor(s);momentum=angular_momentum(s)
        for length,mass,velocity in product((1e-50,1e50),(1e-50,1e50),(1e-50,1e50)):
            t=replace(s,positions=tuple(tuple(v*length for v in row) for row in s.positions),velocities=tuple(tuple(v*velocity for v in row) for row in s.velocities),masses=tuple(m*mass for m in s.masses),cell=None)
            for a,b in zip(inertia_tensor(t),base):self.assertAlmostEqual(((a/mass)/length)/length,b,delta=4e-15)
            for a,b in zip(angular_momentum(t),momentum):self.assertAlmostEqual(((a/mass)/length)/velocity,b,delta=2e-17)
        t=State(range(4),(2.5e307,)*4,tuple((x*1e-100,y*1e-100,0.) for x,y in product((-1.,1.),repeat=2)),((0.,)*3,)*4);self.assertAlmostEqual(inertia_tensor(t)[2]/2e108,1.,delta=4e-16)
        self.assertEqual(inertia_tensor(s,ids=()),(0.,)*6);self.assertEqual(angular_momentum(s,ids=()),(0.,)*3)
        for function in (inertia_tensor,angular_momentum):
            for kwargs in (dict(ids=(999,)),dict(intrinsic=1),dict(max_atoms=1),dict(max_atoms=True)):
                with self.assertRaises(ValueError):function(s,**kwargs)


@skipUnless(np is not None,'requires arrays extra')
class MassRotationContinuation(TestCase):
    def test_group_tensor_and_spin_after_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return inertia_tensor(current),angular_momentum(current)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

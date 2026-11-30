"""Selected momentum projections, energy restoration and centered velocity range."""

from dataclasses import fields,replace
from decimal import Decimal,localcontext
from itertools import product
from math import ulp
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,MomentumCorrection,momentum_correction,remove_momentum,
    center_of_mass_velocity,angular_momentum,kinetic_analysis,profile_kinetics)
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


def oracle(s,flags,angular,rescale):
    """100-digit full-rank inertia inverse and literal projection/rescaling."""
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;masses=tuple(map(D,s.masses));mass=sum(masses);positions=tuple(tuple(map(D,row)) for row in s.positions);old=tuple(tuple(map(D,row)) for row in s.velocities);center=tuple(sum(m*r[k] for m,r in zip(masses,positions))/mass for k in range(3));vcm=tuple(sum(m*v[k] for m,v in zip(masses,old))/mass for k in range(3));r=tuple(tuple(v-c for v,c in zip(row,center)) for row in positions);vel=tuple(tuple(v-c if active else v for v,c,active in zip(row,vcm,flags)) for row in old);omega=(D(0),)*3
        if angular:
            tensor=tuple(sum(m*(sum(v*v for k,v in enumerate(row) if k!=a) if a==b else -row[a]*row[b]) for m,row in zip(masses,r)) for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)));xx,yy,zz,xy,xz,yz=tensor;lx,ly,lz=tuple(sum(m*(row[a]*v[b]-row[b]*v[a]) for m,row,v in zip(masses,r,vel)) for a,b in ((1,2),(2,0),(0,1)));det=xx*yy*zz+2*xy*xz*yz-xx*yz*yz-yy*xz*xz-zz*xy*xy;omega=(((yy*zz-yz*yz)*lx+(xz*yz-xy*zz)*ly+(xy*yz-xz*yy)*lz)/det,((xz*yz-xy*zz)*lx+(xx*zz-xz*xz)*ly+(xy*xz-xx*yz)*lz)/det,((xy*yz-xz*yy)*lx+(xy*xz-xx*yz)*ly+(xx*yy-xy*xy)*lz)/det);wx,wy,wz=omega;vel=tuple(tuple(v-w for v,w in zip(row,(wy*z-wz*y,wz*x-wx*z,wx*y-wy*x))) for row,(x,y,z) in zip(vel,r))
        old_energy=sum(m*sum(v*v for v in row)/2 for m,row in zip(masses,old));new_energy=sum(m*sum(v*v for v in row)/2 for m,row in zip(masses,vel));scale=(old_energy/new_energy).sqrt() if rescale and new_energy else D(1);vel=tuple(tuple(v*scale for v in row) for row in vel);return tuple(tuple(map(float,row)) for row in vel),tuple(map(float,omega)),float(scale)


def disparate_rotation():
    """Exactly removable large rotation with two small independent thermal rows."""
    positions=((1.,0.,0.),(-1.,0.,0.),(0.,1.,0.),(0.,-1.,0.),(0.,0.,1.),(0.,0.,-1.),(0.,)*3,(0.,)*3);omega=1e150;velocities=tuple((-omega*y,omega*x,0.) for x,y,z in positions[:6])+((0.,0.,1e-150),(0.,0.,-1e-150));return State(range(8),(1.,)*8,positions,velocities)


class MomentumPhysics(TestCase):
    def test_100_digit_linear_angular_and_rescaling(self):
        s=replace(system(),masses=(1.,2.,3.,4.))
        for flags,angular,rescale in product(tuple(product((0,1),repeat=3)),(False,True),(False,True)):
            expected,omega,scale=oracle(s,flags,angular,rescale);r=momentum_correction(s,linear=flags,angular=angular,rescale=rescale);self.assertIsInstance(r,MomentumCorrection)
            for row,target in zip(r.state.velocities,expected):
                for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=3e-16)
            for a,b in zip(r.removed_angular_velocity,omega):self.assertAlmostEqual(a,b,delta=3e-16)
            self.assertAlmostEqual(r.rescale_factor/scale,1.,delta=5e-15)

    def test_selected_linear_components_spin_and_all_other_fields_preserved(self):
        base=replace(system(),removed_dof=1)
        for shape in ({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
            s=replace(base,**shape);r=momentum_correction(s,ids=(0,2),linear=(1,0,1),rescale=True);self.assertEqual(r.state.velocities[1],s.velocities[1]);self.assertEqual(r.state.velocities[3],s.velocities[3]);center=center_of_mass_velocity(r.state,ids=(0,2));self.assertAlmostEqual(center[0],0.,delta=2e-17);self.assertAlmostEqual(center[2],0.,delta=2e-17)
            for field in fields(s):
                if field.name!='velocities':self.assertEqual(getattr(r.state,field.name),getattr(s,field.name))
            self.assertAlmostEqual(r.kinetic_after/r.kinetic_before,1.,delta=5e-16)

    def test_rigid_rotation_linear_rank_and_zero_remaining_energy(self):
        s=State((0,1),(1.,1.),((-1.,0.,0.),(1.,0.,0.)),((.5,-.25,.125),(.5,.25,-.125)));r=momentum_correction(s,angular=True,rescale=True);self.assertEqual(r.state.velocities,((0.,)*3,)*2);self.assertEqual(r.rescale_factor,1.);self.assertEqual(r.kinetic_after,0.);self.assertGreater(r.kinetic_before,0.)
        singleton=State((0,),(1.,),(s.positions[0],),(s.velocities[0],));self.assertEqual(remove_momentum(singleton,angular=True).velocities,((0.,)*3,));r=momentum_correction(s,ids=());self.assertIs(r.state,s);self.assertEqual(r.kinetic_before,0.)
        raw=remove_momentum(s,linear=(0,0,0));self.assertIs(raw,s)

    def test_projection_energy_idempotence_and_large_common_boost(self):
        s=replace(system(),masses=(1.,2.,3.,4.));r=momentum_correction(s,angular=True);self.assertLess(r.kinetic_after,r.kinetic_before)
        for value in center_of_mass_velocity(r.state):self.assertAlmostEqual(value,0.,delta=4*ulp(max(abs(v) for row in s.velocities for v in row)))
        for value in angular_momentum(r.state,intrinsic=False):self.assertAlmostEqual(value,0.,delta=3e-16)
        twice=remove_momentum(r.state,angular=True)
        for a,b in zip(twice.velocities,r.state.velocities):
            for first,second in zip(a,b):self.assertAlmostEqual(first,second,delta=5e-17)
        exact=State(range(3),(1.,2.,1.),((0.,1.,2.),(2.,3.,4.),(4.,1.,0.)),((0.,1.,2.),(2.,3.,4.),(4.,1.,0.)));boost=2.**45;moved=replace(exact,velocities=tuple(tuple(v+boost for v in row) for row in exact.velocities));self.assertEqual(remove_momentum(exact).velocities,remove_momentum(moved).velocities)

    def test_disparate_thermal_rows_and_extreme_energy_ratio(self):
        s=disparate_rotation();r=momentum_correction(s,angular=True);self.assertEqual(r.state.velocities[:6],((0.,)*3,)*6);self.assertEqual(r.state.velocities[6:],s.velocities[6:]);self.assertEqual(r.kinetic_after,1e-300)
        restored=momentum_correction(s,angular=True,rescale=True);self.assertAlmostEqual(restored.kinetic_after/restored.kinetic_before,1.,delta=4e-16)
        with localcontext() as ctx:
            ctx.prec=100;factor=float((Decimal(r.kinetic_before)/Decimal(r.kinetic_after)).sqrt())
        self.assertAlmostEqual(restored.rescale_factor,factor,delta=ulp(factor))
        # Tiny rows share an axis with large, canceling components. They must
        # survive both global and binned COM subtraction.
        velocities=((1e150,0.,0.),(-1e150,0.,0.),(1e-150,0.,0.),(-1e-150,0.,0.));state=State(range(4),(1.,)*4,((1.,)*3,)*4,velocities,Cell((8.,)*3));self.assertEqual(remove_momentum(state).velocities,velocities);self.assertEqual(kinetic_analysis(state,remove_com=True).thermal_velocities,velocities);self.assertEqual(profile_kinetics(state,(1,1,1)).kinetics.thermal_velocities,velocities)

    def test_invalid_settings_and_velocity_range(self):
        s=system()
        for kwargs in (dict(linear=(1,2,0)),dict(linear=(1,0)),dict(linear=(1.,0,1)),dict(angular=1),dict(rescale=1),dict(eigen_tolerance=-1),dict(eigen_tolerance=1),dict(ids=(999,)),dict(max_atoms=1)):
            with self.assertRaises(ValueError):momentum_correction(s,**kwargs)
        extreme=State((0,1),(1e-309,)*2,((0.,)*3,)*2,((1e308,0.,0.),(-1e308,0.,0.)));self.assertEqual(remove_momentum(extreme).velocities,extreme.velocities)


@skipUnless(np is not None,'requires arrays extra')
class MomentumContinuation(TestCase):
    def test_identical_snapshot_correction_after_ensemble_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return tuple(momentum_correction(current,linear=flags,angular=angular,rescale=True) for flags,angular in (((1,1,1),False),((1,0,1),True)))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

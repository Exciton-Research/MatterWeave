"""Analytic mass moments, principal shapes and unwrapped coordinate semantics."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import cos,fsum,hypot,sin,sqrt
from unittest import TestCase,skipUnless

from matterweave import State,Cell,Gyration,gyration,center_of_mass,center_of_mass_velocity
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


def oracle(s,ids=None):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;indices=tuple(i for i,pid in enumerate(s.ids) if ids is None or pid in ids);mass=sum(D(s.masses[i]) for i in indices)
        if not mass:return 0.,(0.,)*3,(0.,)*6,(0.,)*3
        center=tuple(sum(D(s.masses[i])*D(s.positions[i][axis]) for i in indices)/mass for axis in range(3));velocity=tuple(sum(D(s.masses[i])*D(s.velocities[i][axis]) for i in indices)/mass for axis in range(3));pairs=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2));tensor=tuple(sum(D(s.masses[i])*(D(s.positions[i][a])-center[a])*(D(s.positions[i][b])-center[b]) for i in indices)/mass for a,b in pairs)
        return float(mass),tuple(map(float,center)),tuple(map(float,tensor)),tuple(map(float,velocity))


def axes_cloud(lengths=(1.,2.,3.)):
    positions=tuple(tuple(sign*length if k==axis else 0. for k in range(3)) for axis,length in enumerate(lengths) for sign in (-1.,1.))
    return State(range(6),(1.,)*6,positions,((0.,)*3,)*6)


class GyrationPhysics(TestCase):
    def test_100_digit_weighted_moments_and_group_centers(self):
        s=replace(system(),masses=(1.,2.,3.,4.))
        for ids in (None,s.ids[::2],(),(s.ids[1],)):
            mass,center,tensor,velocity=oracle(s,ids);r=gyration(s,ids=ids);self.assertIsInstance(r,Gyration);self.assertEqual(r.mass,mass)
            for a,b in zip(r.center+r.tensor+center_of_mass_velocity(s,ids=ids),center+tensor+velocity):self.assertAlmostEqual(a,b,delta=5e-16)
            self.assertEqual(center_of_mass(s,ids=ids),r.center);self.assertAlmostEqual(r.radius**2,fsum(tensor[:3]),delta=1e-15)
        s=State((1,2),(1.,3.),((0.,0.,0.),(2.,0.,0.)),((0.,)*3,)*2);r=gyration(s);self.assertEqual(r.center,(1.5,0.,0.));self.assertEqual(r.tensor,(.75,0.,0.,0.,0.,0.));self.assertEqual(r.eigenvalues,(.75,0.,0.));self.assertEqual(r.relative_anisotropy,1.)

    def test_analytic_axis_clouds_shape_order_and_zero_size(self):
        for lengths in ((1.,1.,1.),(1.,2.,3.),(0.,0.,3.),(1.,2.,0.)):
            r=gyration(axes_cloud(lengths));eigenvalues=tuple(sorted((length*length/3 for length in lengths),reverse=True))
            with localcontext() as ctx:
                ctx.prec=100;squares=tuple(Decimal(length)**2 for length in lengths);expected=float(Decimal('1.5')*sum(v*v for v in squares)/sum(squares)**2-Decimal('.5'))
            for a,b in zip(r.eigenvalues,eigenvalues):self.assertAlmostEqual(a,b,delta=5e-16)
            self.assertAlmostEqual(r.asphericity,eigenvalues[0]-.5*sum(eigenvalues[1:]),delta=5e-16);self.assertAlmostEqual(r.acylindricity,eigenvalues[1]-eigenvalues[2],delta=5e-16);self.assertAlmostEqual(r.relative_anisotropy,expected,delta=2e-16);self.assertEqual(r.shape[:3],r.eigenvalues)
        r=gyration(axes_cloud((0.,)*3));self.assertEqual(r.radius,0.);self.assertEqual(r.shape,(0.,)*6)

    def test_rotated_eigenvalues_translation_and_unwrapped_images(self):
        s=axes_cloud();a=gyration(s);theta=.37;rotate=lambda v:(cos(theta)*v[0]-sin(theta)*v[1],sin(theta)*v[0]+cos(theta)*v[1],v[2]);t=replace(s,positions=tuple(rotate(row) for row in s.positions));b=gyration(t)
        for x,y in zip(a.shape,b.shape):self.assertAlmostEqual(x,y,delta=2e-15)
        shift=(1e12,-1e12,1e12);translated=replace(s,positions=tuple(tuple(x+y for x,y in zip(row,shift)) for row in s.positions));self.assertEqual(gyration(translated).shape,a.shape);self.assertEqual(gyration(translated).center,shift)
        cell=Cell((4.,5.,6.),(.3,-.2,.4));t=replace(s,cell=cell,positions=tuple(tuple(x+y for x,y in zip(row,cell.cartesian((i,-i,i)))) for i,row in enumerate(s.positions)));r=gyration(t);mass,center,tensor,_=oracle(t)
        for x,y in zip(r.tensor,tensor):self.assertAlmostEqual(x,y,delta=3e-14)
        self.assertGreater(r.radius,a.radius);self.assertEqual(r,gyration(replace(t,cell=None)))

    def test_mass_length_scaling_tiny_eigenvalues_and_dominant_weights(self):
        s=axes_cloud();a=gyration(s)
        for length,mass in product((1e-100,1.,1e100),(1e-100,1e100)):
            t=replace(s,masses=tuple(v*mass for v in s.masses),positions=tuple(tuple(v*length for v in row) for row in s.positions));r=gyration(t)
            self.assertAlmostEqual(r.mass/mass,a.mass,delta=1e-15);self.assertAlmostEqual(r.radius/length,a.radius,delta=1e-15)
            for x,y in zip(r.tensor+r.shape[:5],a.tensor+a.shape[:5]):self.assertAlmostEqual((x/length)/length,y,delta=1e-15)
            self.assertAlmostEqual(r.relative_anisotropy,a.relative_anisotropy,delta=2e-16)
        r=gyration(axes_cloud((1.,1e-7,0.)));self.assertEqual(r.eigenvalues[1:],(0.,0.));self.assertGreater(gyration(axes_cloud((1.,1e-7,0.)),eigen_tolerance=0.).eigenvalues[1],0.)
        s=State((1,2),(1.,1e-300),((0.,)*3,(1e200,1e200,0.)),((0.,)*3,)*2);r=gyration(s);self.assertAlmostEqual(r.eigenvalues[0]/2e100,1.,delta=5e-16);self.assertEqual(r.eigenvalues[1:],(0.,0.));self.assertEqual(r.relative_anisotropy,1.)

    def test_empty_invalid_settings_and_tensor_representability(self):
        s=system();self.assertEqual(gyration(s,ids=()).shape,(0.,)*6);self.assertEqual(center_of_mass_velocity(s,ids=()),(0.,)*3)
        for kwargs in (dict(ids=(999,)),dict(ids=(0,0)),dict(max_atoms=1),dict(max_atoms=True),dict(eigen_tolerance=1.),dict(eigen_tolerance=-1.)):
            with self.assertRaises(ValueError):gyration(s,**kwargs)
        with self.assertRaises(ValueError):gyration(replace(s,masses=(1e308,)*4))
        with self.assertRaises(ValueError):gyration(axes_cloud((1e200,)*3))
        if np is not None:
            r=gyration(s);tensor=np.array([[r.tensor[0],r.tensor[3],r.tensor[4]],[r.tensor[3],r.tensor[1],r.tensor[5]],[r.tensor[4],r.tensor[5],r.tensor[2]]]);np.testing.assert_allclose(r.eigenvalues,np.linalg.eigvalsh(tensor)[::-1],rtol=1e-12,atol=1e-15)


@skipUnless(np is not None,'requires arrays extra')
class GyrationContinuation(TestCase):
    def test_shape_and_mass_centers_after_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return gyration(current),center_of_mass_velocity(current)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

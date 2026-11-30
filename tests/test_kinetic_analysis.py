"""Kinetic component selection, mass-weighted drift and explicit DOF checks."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from random import Random
from unittest import TestCase,skipUnless

from matterweave import State,Cell,KineticAnalysis,kinetic_analysis
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


def oracle(s,ids=None,axes=(True,True,True),remove_com=False,bias=None):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;indices=tuple(i for i,pid in enumerate(s.ids) if ids is None or pid in ids);mass=sum(D(s.masses[i]) for i in indices);bias=((0.,)*3,)*len(s.ids) if bias is None else bias;velocities=tuple(tuple(D(v)-D(b) for v,b in zip(s.velocities[i],bias[i])) for i in indices);mean=tuple(sum(D(s.masses[i])*row[k] for i,row in zip(indices,velocities))/mass for k in range(3)) if remove_com and indices else (D(0),)*3;rows=tuple(tuple(v-c if active else D(0) for v,c,active in zip(row,mean,axes)) for row in velocities);return tuple(float(sum(D(s.masses[i])*row[a]*row[b] for i,row in zip(indices,rows))) for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)))


class KineticPhysics(TestCase):
    def test_closed_tensor_factor_and_degrees_of_freedom(self):
        s=State((7,9),(1.,3.),((0.,)*3,)*2,((1.,2.,3.),(-1.,0.,1.)));r=kinetic_analysis(s);self.assertIsInstance(r,KineticAnalysis);self.assertEqual(r.tensor,(4.,4.,12.,2.,0.,6.));self.assertEqual(r.energy,10.);self.assertEqual(r.degrees_of_freedom,3.);self.assertAlmostEqual(r.temperature,20/3,delta=1e-15)
        p=kinetic_analysis(s,axes=(1,0,1),constraint_dof=1.,extra_dof=0.);self.assertEqual(p.tensor,(4.,0.,12.,0.,0.,0.));self.assertAlmostEqual(p.degrees_of_freedom,10/3,delta=5e-16);self.assertAlmostEqual(p.temperature,4.8,delta=1e-15)
        self.assertEqual(kinetic_analysis(s,axes=(0,0,0)).temperature,0.);self.assertEqual(kinetic_analysis(s,ids=(7,)).temperature,0.);self.assertEqual(kinetic_analysis(s,ids=(7,)).energy,7.);self.assertEqual(kinetic_analysis(s,ids=()).tensor,(0.,)*6)

    def test_100_digit_mass_and_bias_moments(self):
        rng=Random(59)
        for case in range(12):
            s=State(range(7),tuple(rng.uniform(.5,4) for i in range(7)),((0.,)*3,)*7,tuple(tuple(rng.uniform(-2,2) for k in range(3)) for i in range(7)));bias=tuple(tuple(rng.uniform(-.3,.3) for k in range(3)) for i in range(7))
            for axes,com,ids in product(((1,1,1),(1,0,1),(0,1,0)),(False,True),(None,(0,2,5))):
                expected=oracle(s,ids,axes,com,bias);actual=kinetic_analysis(s,ids=ids,axes=axes,remove_com=com,bias=bias)
                for a,b in zip(actual.tensor,expected):self.assertAlmostEqual(a,b,delta=8e-15)

    def test_common_boost_removal_and_explicit_streaming_field(self):
        s=State(range(3),(1.,2.,1.),((0.,)*3,)*3,((0.,1.,2.),(2.,3.,4.),(4.,1.,0.)));boost=2.**45;moved=replace(s,velocities=tuple(tuple(v+boost for v in row) for row in s.velocities));a=kinetic_analysis(s,remove_com=True);b=kinetic_analysis(moved,remove_com=True);self.assertEqual(a.tensor,b.tensor);self.assertEqual(a.thermal_velocities,b.thermal_velocities)
        bias=((.1,.2,.3),)*3;streamed=replace(s,velocities=tuple(tuple(v+b for v,b in zip(row,shift)) for row,shift in zip(s.velocities,bias)));r=kinetic_analysis(streamed,bias=bias)
        for x,y in zip(r.tensor,kinetic_analysis(s).tensor):self.assertAlmostEqual(x,y,delta=4e-15)
        partial=kinetic_analysis(s,ids=(0,2),remove_com=True);self.assertEqual(partial.thermal_velocities[1],(0.,)*3);self.assertEqual(partial.center_velocity,(2.,1.,1.))

    def test_two_dimensions_constraints_and_boltzmann_units(self):
        s=replace(system(),removed_dof=1);r=kinetic_analysis(s,dimension=2);self.assertEqual(r.axes,(True,True,False));self.assertEqual(r.degrees_of_freedom,5.);self.assertEqual(r.tensor[2],0.);self.assertEqual(r.temperature/2,kinetic_analysis(s,dimension=2,boltzmann=2.).temperature)
        with self.assertRaises(ValueError):kinetic_analysis(s,ids=(0,2))
        r=kinetic_analysis(s,ids=(0,2),constraint_dof=.5);self.assertEqual(r.degrees_of_freedom,2.5)
        self.assertEqual(kinetic_analysis(s,extra_dof=-1).degrees_of_freedom,12.)

    def test_finite_particle_spin_is_separate_from_translation(self):
        s=system();sphere=replace(s,radii=(.2,)*4,angular_velocities=((10.,20.,30.),)*4);body=replace(s,semiaxes=((.2,.3,.4),)*4,angular_momenta=((10.,20.,30.),)*4);self.assertEqual(kinetic_analysis(s),kinetic_analysis(sphere));self.assertEqual(kinetic_analysis(s),kinetic_analysis(body))

    def test_extreme_mass_velocity_products_and_invalid_inputs(self):
        for mass,speed in ((1e-200,1e200),(1e200,1e-200)):
            s=State((0,1),(mass,)*2,((0.,)*3,)*2,((speed,)*3,)*2);r=kinetic_analysis(s);expected=(mass*speed)*speed;self.assertAlmostEqual(r.tensor[0]/(2*expected),1.,delta=3e-16);self.assertAlmostEqual(r.temperature/(2*expected),1.,delta=3e-16)
        s=system()
        # Opposite large velocities have finite centered moments even when
        # their unweighted reference difference would overflow.
        extreme=State((0,1),(1e-309,)*2,((0.,)*3,)*2,((1e308,0.,0.),(-1e308,0.,0.)))
        r=kinetic_analysis(extreme,remove_com=True);self.assertEqual(r.center_velocity,(0.,)*3);self.assertEqual(r.thermal_velocities,extreme.velocities)
        scaled=kinetic_analysis(s,extra_dof=-1e300,boltzmann=1e-300);normal=kinetic_analysis(s,extra_dof=0.)
        self.assertAlmostEqual(scaled.temperature/(2*normal.energy),1.,delta=4e-16)
        for kwargs in (dict(dimension=1),dict(dimension=True),dict(axes=(1,2,0)),dict(axes=(1,0)),dict(axes=(1.,0,1)),dict(dimension=2,axes=(1,1,1)),dict(remove_com=1),dict(extra_dof=100),dict(constraint_dof=-1),dict(boltzmann=0),dict(bias=((0.,)*3,)),dict(max_atoms=1),dict(ids=(999,))):
            with self.assertRaises(ValueError):kinetic_analysis(s,**kwargs)


@skipUnless(np is not None,'requires arrays extra')
class KineticContinuation(TestCase):
    def test_selected_biased_moments_after_exact_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return tuple(kinetic_analysis(current,ids=ids,axes=axes,remove_com=com) for ids,axes,com in product((None,(0,2)),((1,1,1),(1,0,1)),(False,True)))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

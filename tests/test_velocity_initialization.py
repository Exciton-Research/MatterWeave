"""Seeded uniform/Gaussian creation, stream ordering and thermal normalization."""

from dataclasses import fields,replace
from decimal import Decimal,localcontext
from itertools import product
from math import fsum,nextafter,sqrt
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,VelocityInitialization,velocity_initialization,
    initialize_velocities,center_of_mass_velocity,angular_momentum)
from matterweave.velocity_initialization import _ParkMiller
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


def gaussian_oracle(seed,count):
    """100-digit polar equations using independent modular jump-ahead uniforms."""
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;modulus=2147483647;position=0;values=[]
        while len(values)<count:
            position+=1;a=D((1./modulus)*((seed*pow(16807,position,modulus))%modulus));position+=1;b=D((1./modulus)*((seed*pow(16807,position,modulus))%modulus));first=2*a-1;second=2*b-1;radius=first*first+second*second
            if not radius or radius>=1:continue
            factor=(-2*radius.ln()/radius).sqrt();values.extend((float(second*factor),float(first*factor)))
        return tuple(values[:count])


def permuted(s,order):
    return replace(s,ids=tuple(s.ids[i] for i in order),masses=tuple(s.masses[i] for i in order),positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order),types=tuple(s.types[i] for i in order),charges=tuple(s.charges[i] for i in order))


class VelocityInitializationPhysics(TestCase):
    def test_uniform_modular_jump_ahead_and_gaussian_literal_equations(self):
        budget=[10000];rng=_ParkMiller(1,budget)
        for n in range(1,10001):
            value=rng.uniform()
            if n in (1,2,3,100,10000):self.assertEqual(rng.seed,pow(16807,n,2147483647));self.assertEqual(value,(1./2147483647)*pow(16807,n,2147483647))
        self.assertEqual(rng.seed,1043618065);self.assertEqual(budget,[0]);rng=_ParkMiller(1,[1000]);expected=gaussian_oracle(1,12)
        for target in expected:self.assertAlmostEqual(rng.gaussian(),target,delta=1e-15)

    def test_created_temperature_momentum_and_spin_preservation(self):
        base=replace(system(),masses=(1.,2.,3.,4.))
        for geometry,distribution,loop,angular in product(({},dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),('uniform','gaussian'),('all','local','geom'),(False,True)):
            s=replace(base,**geometry);r=velocity_initialization(s,.2,71219,distribution=distribution,loop=loop,remove_angular=angular);self.assertIsInstance(r,VelocityInitialization);self.assertAlmostEqual(r.final_kinetics.temperature/.2,1.,delta=2e-15)
            for value in center_of_mass_velocity(r.state):self.assertAlmostEqual(value,0.,delta=4e-16)
            if angular:
                for value in angular_momentum(r.state,intrinsic=False):self.assertAlmostEqual(value,0.,delta=5e-15)
            for field in fields(s):
                if field.name!='velocities':self.assertEqual(getattr(r.state,field.name),getattr(s,field.name))

    def test_id_order_subset_streams_and_coordinate_bit_sensitivity(self):
        s=replace(system(),ids=(91,-7,2**55+1,18));order=(2,0,3,1);other=permuted(s,order)
        for loop in ('all','geom'):
            a=velocity_initialization(s,.1,81797,loop=loop,distribution='gaussian');b=velocity_initialization(other,.1,81797,loop=loop,distribution='gaussian');self.assertEqual(dict(zip(a.state.ids,a.raw_velocities)),dict(zip(b.state.ids,b.raw_velocities)))
        full=velocity_initialization(s,.1,81797,distribution='gaussian');partial=velocity_initialization(s,.1,81797,ids=s.ids[::2],distribution='gaussian')
        for i in (0,2):self.assertEqual(full.raw_velocities[i],partial.raw_velocities[i])
        for i in (1,3):self.assertEqual(partial.state.velocities[i],s.velocities[i])
        a=velocity_initialization(s,.1,81797,loop='geom');changed=replace(s,positions=((nextafter(s.positions[0][0],float('inf')),*s.positions[0][1:]),*s.positions[1:]));b=velocity_initialization(changed,.1,81797,loop='geom');self.assertNotEqual(a.raw_velocities[0],b.raw_velocities[0])

    def test_uniform_and_gaussian_raw_mass_weighted_statistics(self):
        size=4096;s=State(range(size),tuple(float((1+i%4)**2) for i in range(size)),((0.,)*3,)*size,((0.,)*3,)*size)
        for distribution,variance,tolerance in (('uniform',1/12,.004),('gaussian',1.,.06)):
            r=velocity_initialization(s,1.,81797,distribution=distribution);values=tuple(v*sqrt(m) for m,row in zip(s.masses,r.raw_velocities) for v in row);mean=fsum(values)/len(values);second=fsum(v*v for v in values)/len(values);self.assertLess(abs(mean),.04);self.assertLess(abs(second-variance),tolerance);self.assertAlmostEqual(r.final_kinetics.temperature,1.,delta=2e-15)
            if distribution=='uniform':self.assertTrue(all(-.5<value<.5 for value in values))

    def test_addition_two_dimensions_and_wrapped_geometry(self):
        s=system();plain=velocity_initialization(s,.2,71219);added=velocity_initialization(s,.2,71219,add=True);self.assertEqual(plain.generated_kinetics,added.generated_kinetics)
        for row,raw,old in zip(added.state.velocities,plain.state.velocities,s.velocities):self.assertEqual(row,tuple(a+b for a,b in zip(raw,old)))
        planar=replace(s,positions=tuple((x,y,0.) for x,y,z in s.positions));r=velocity_initialization(planar,.2,71219,dimension=2,remove_angular=True);self.assertTrue(all(row[2]==0. for row in r.state.velocities));self.assertAlmostEqual(r.final_kinetics.temperature,.2,delta=4e-16)
        binary=replace(s,positions=((1.,2.,3.),(2.,3.,4.),(3.,4.,5.),(4.,5.,6.)),cell=Cell((8.,)*3));moved=replace(binary,positions=tuple(tuple(a+b for a,b in zip(row,binary.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(binary.positions)));a=velocity_initialization(binary,.1,81797,loop='geom');b=velocity_initialization(moved,.1,81797,loop='geom');self.assertEqual(a.raw_velocities,b.raw_velocities);self.assertNotEqual(a.raw_velocities,velocity_initialization(moved,.1,81797,loop='geom',wrapped=False).raw_velocities)

    def test_extreme_masses_discarded_old_velocities_and_validation(self):
        s=system()
        for mass in (1e-309,1e308):
            r=velocity_initialization(replace(s,masses=(mass,)*4),.2,71219,distribution='gaussian');self.assertAlmostEqual(r.final_kinetics.temperature,.2,delta=5e-16)
        huge=replace(s,velocities=((1e308,)*3,)*4);self.assertAlmostEqual(velocity_initialization(huge,.2,71219).final_kinetics.temperature,.2,delta=3e-16)
        self.assertEqual(initialize_velocities(s,0.,71219).velocities,((0.,)*3,)*4);self.assertIs(velocity_initialization(s,1.,71219,ids=()).state,s)
        for seed in (0,-1,2147483647,True,1.5):
            with self.assertRaises(ValueError):velocity_initialization(s,1.,seed)
        self.assertAlmostEqual(velocity_initialization(s,1.,2147483647,loop='geom').final_kinetics.temperature,1.,delta=2e-15)
        for kwargs in (dict(distribution='bad'),dict(loop='mpi'),dict(max_atoms=1),dict(max_draws=1),dict(loop='local',max_draws=99),dict(loop='geom',max_draws=4),dict(remove_linear=1),dict(dimension=1),dict(eigen_tolerance=1),dict(ids=(999,)),dict(dimension=2,remove_angular=True)):
            with self.assertRaises(ValueError):velocity_initialization(s,1.,71219,**kwargs)


@skipUnless(np is not None,'requires arrays extra')
class VelocityInitializationContinuation(TestCase):
    def test_identical_seeded_initialization_after_exact_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return tuple(velocity_initialization(current,.1,81797,distribution='gaussian',loop=loop,add=add) for loop,add in (('all',False),('geom',True)))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

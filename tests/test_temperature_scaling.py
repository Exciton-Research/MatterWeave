"""Bias-preserving thermal rescaling and independent extreme temperature ratios."""

from dataclasses import fields,replace
from decimal import Decimal,localcontext
from itertools import product
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,TemperatureRescaling,temperature_rescaling,rescale_temperature,
    kinetic_analysis,center_of_mass_velocity,profile_kinetics,ramp_velocity_bias)
from tests.test_mofff import system

try:
    import numpy as np
except ImportError:
    np=None


def oracle(s,target,axes=(1,1,1),com=False,bias=None,ids=None):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;selected=tuple(i for i,pid in enumerate(s.ids) if ids is None or pid in ids);masses=tuple(D(s.masses[i]) for i in selected);mass=sum(masses);bias=((0.,)*3,)*len(s.ids) if bias is None else bias;velocities=tuple(tuple(D(v)-D(b) for v,b in zip(s.velocities[i],bias[i])) for i in selected);mean=tuple(sum(m*row[k] for m,row in zip(masses,velocities))/mass for k in range(3)) if com else (D(0),)*3;thermal=tuple(tuple(v-c if active else D(0) for v,c,active in zip(row,mean,axes)) for row in velocities);trace=sum(m*sum(v*v for v in row) for m,row in zip(masses,thermal));dof=D(sum(axes))*(len(selected)-1);temperature=trace/dof;factor=(D(target)/temperature).sqrt();result=[tuple(map(D,row)) for row in s.velocities]
        for i,row in zip(selected,thermal):result[i]=tuple(v+(factor-1)*u for v,u in zip(result[i],row))
        return tuple(tuple(map(float,row)) for row in result),float(factor)


class TemperatureScalingPhysics(TestCase):
    def test_closed_temperature_and_zero_target(self):
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((1.,0.,0.),(-1.,0.,0.)));r=temperature_rescaling(s,8/3);self.assertIsInstance(r,TemperatureRescaling);self.assertEqual(r.factor,2.);self.assertEqual(r.state.velocities,((2.,0.,0.),(-2.,0.,0.)));self.assertEqual(r.after.temperature,8/3);self.assertEqual(rescale_temperature(s,0.).velocities,((0.,)*3,)*2)
        stationary=replace(s,velocities=((0.,)*3,)*2);self.assertEqual(rescale_temperature(stationary,0.).velocities,stationary.velocities)
        with self.assertRaises(ValueError):rescale_temperature(stationary,1.)
        singleton=State((0,),(1.,),((0.,)*3,),((1.,2.,3.),));self.assertEqual(rescale_temperature(singleton,0.).velocities,((0.,)*3,))

    def test_100_digit_stored_input_rescaling_with_biases(self):
        s=replace(system(),masses=(1.,2.,3.,4.));ramp=ramp_velocity_bias(s,'x',(-.1,.2),'y',(1.,4.))
        for target,axes,com,bias,ids in product((.001,.1,10.),((1,1,1),(1,0,1)),(False,True),(None,ramp),(None,(0,2))):
            expected,factor=oracle(s,target,axes,com,bias,ids);r=temperature_rescaling(s,target,ids=ids,axes=axes,remove_com=com,bias=bias)
            for row,other in zip(r.state.velocities,expected):
                for a,b in zip(row,other):self.assertAlmostEqual(a,b,delta=5e-15)
            self.assertAlmostEqual(r.factor/factor,1.,delta=6e-16);self.assertAlmostEqual(r.after.temperature/target,1.,delta=3e-14)

    def test_streaming_center_inactive_axes_and_state_metadata(self):
        s=replace(system(),radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4);old=center_of_mass_velocity(s);r=temperature_rescaling(s,.3,remove_com=True)
        for a,b in zip(center_of_mass_velocity(r.state),old):self.assertAlmostEqual(a,b,delta=2e-16)
        r=temperature_rescaling(s,.3,ids=(0,2),axes=(1,0,1))
        for i,row in enumerate(s.velocities):
            if i not in (0,2):self.assertEqual(r.state.velocities[i],row)
            self.assertEqual(r.state.velocities[i][1],row[1])
        for field in fields(s):
            if field.name!='velocities':self.assertEqual(getattr(r.state,field.name),getattr(s,field.name))

    def test_extreme_temperature_ratios_without_losing_small_output(self):
        for speed,target in ((1e-100,2e200),(1e100,2e-200)):
            s=State((0,1),(1.,1.),((0.,)*3,)*2,((speed,)*3,)*2);r=temperature_rescaling(s,target);self.assertAlmostEqual(r.after.temperature/target,1.,delta=6e-16);expected=1e100 if speed<1. else 1e-100
            for row in r.state.velocities:
                for value in row:self.assertAlmostEqual(value/expected,1.,delta=3e-16)
        s=State(range(3),(1.,2.,1.),((0.,)*3,)*3,tuple((2.**45+v,0.,0.) for v in (0.,2.,4.)))
        with self.assertRaisesRegex(ValueError,'cannot be resolved'):temperature_rescaling(s,1e-300,remove_com=True)

    def test_generators_constraint_groups_and_empty_selection(self):
        s=system();bias=ramp_velocity_bias(s,'x',(-.1,.2),'y',(1.,4.));r=temperature_rescaling(s,.2,ids=iter((0,2)),axes=iter((1,0,1)),bias=(row for row in bias));self.assertAlmostEqual(r.after.temperature,.2,delta=3e-16)
        constrained=replace(s,removed_dof=1);r=temperature_rescaling(constrained,.2);self.assertEqual(r.before.degrees_of_freedom,8.);self.assertAlmostEqual(r.after.temperature,.2,delta=1e-16)
        self.assertIs(temperature_rescaling(constrained,1.,ids=()).state,constrained);self.assertEqual(kinetic_analysis(constrained,ids=()).temperature,0.);self.assertEqual(profile_kinetics(constrained,(2,1,1),ids=()).temperature,0.)

    def test_invalid_targets_and_kinetic_options(self):
        s=system()
        for target in (-1.,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):temperature_rescaling(s,target)
        for kwargs in (dict(ids=(999,)),dict(bias=()),dict(axes=(1,2,0)),dict(max_atoms=1),dict(extra_dof=100)):
            with self.assertRaises(ValueError):temperature_rescaling(s,.2,**kwargs)
        with self.assertRaises(ValueError):temperature_rescaling(s,.2,axes=(0,0,0))


@skipUnless(np is not None,'requires arrays extra')
class TemperatureScalingContinuation(TestCase):
    def test_identical_temperature_rescaling_after_exact_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),radii=frame.radii,angular_velocities=frame.angular_velocities,semiaxes=frame.semiaxes,quaternions=frame.quaternions,angular_momenta=frame.angular_momenta);return tuple(temperature_rescaling(current,.1,ids=ids,axes=axes,remove_com=com,bias=ramp_velocity_bias(current,'x',(-.1,.2),'y',(1.,4.))) for ids,axes,com in ((None,(1,1,1),False),((0,2),(1,0,1),True)))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

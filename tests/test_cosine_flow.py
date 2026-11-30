"""Cosine bias, source normalization and independent high-precision moments."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,cosine_flow_kinetics,cosine_viscosity
from tests.test_heat_exchange import fixture
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


PI='3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798214808651'


def cosine(z,length):
    D=Decimal;fraction=(D(z)/D(length))%1
    if fraction>D('.5'):fraction-=1
    if fraction<D('-.5'):fraction+=1
    angle=2*D(PI)*fraction;term=total=D(1)
    for k in range(1,100):
        term*=-angle*angle/D((2*k-1)*(2*k));total+=term
        if abs(term)<D('1e-105'):break
    return total


def literal(s,ids=None,extra_dof=3.,constraint_dof=0.,boltzmann=1.):
    with localcontext() as context:
        context.prec=100;D=Decimal;chosen=set(s.ids if ids is None else ids);indices=tuple(i for i,pid in enumerate(s.ids) if pid in chosen);mass=sum(D(s.masses[i]) for i in indices);c={i:cosine(s.positions[i][2],s.cell.lengths[2]) for i in indices};amplitude=sum(2*D(s.masses[i])*D(s.velocities[i][0])*c[i] for i in indices)/mass;thermal={i:(D(s.velocities[i][0])-amplitude*c[i],D(s.velocities[i][1]),D(s.velocities[i][2])) for i in indices};tensor=tuple(sum(D(s.masses[i])*thermal[i][a]*thermal[i][b] for i in indices) for a,b in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)));energy=sum(tensor[:3])/2;dof=3*len(indices)-extra_dof-constraint_dof;temperature=sum(tensor[:3])/(D(dof)*D(boltzmann)) if dof else D(0)
        return float(amplitude),tuple(map(float,tensor)),float(energy),float(temperature)


class CosineFlowPhysics(TestCase):
    def test_100_digit_amplitude_tensor_temperature_and_groups(self):
        s=fixture()
        for ids,extra,constraint,boltzmann in product((None,(0,2)),(0.,3.),(0.,1.),(.5,1.)):
            r=cosine_flow_kinetics(s,ids=ids,extra_dof=extra,constraint_dof=constraint,boltzmann=boltzmann);amplitude,tensor,energy,temperature=literal(s,ids,extra,constraint,boltzmann);self.assertAlmostEqual(r.amplitude,amplitude,delta=3e-17);self.assertAlmostEqual(r.energy,energy,delta=4e-18);self.assertAlmostEqual(r.temperature,temperature,delta=4e-18)
            for a,b in zip(r.tensor,tensor):self.assertAlmostEqual(a,b,delta=6e-18)
            self.assertEqual(r.vector,r.tensor+(r.amplitude,))

    def test_closed_uniform_phases_and_fixed_factor_two_not_least_squares(self):
        s=State(tuple(range(4)),(1.,)*4,tuple((1.,1.,z) for z in (0.,2.,4.,6.)),((2.,1.,0.),(0.,1.,0.),(-2.,1.,0.),(0.,1.,0.)),Cell((8.,)*3));r=cosine_flow_kinetics(s);self.assertEqual(r.amplitude,2.);self.assertEqual(r.energy,2.);self.assertAlmostEqual(r.temperature,4/9,delta=6e-17);self.assertLess(r.tensor[0],1e-30);self.assertEqual(r.tensor[1],4.)
        s=State((0,1),(1.,)*2,((1.,1.,0.),(1.,1.,4.)),((2.,0.,0.),(-2.,0.,0.)),Cell((8.,)*3));r=cosine_flow_kinetics(s);self.assertEqual(r.amplitude,4.);self.assertEqual(r.energy,4.)

    def test_empty_constraints_and_subset_degrees_of_freedom(self):
        s=fixture();r=cosine_flow_kinetics(s,ids=());self.assertEqual(r.amplitude,0.);self.assertEqual(r.vector,(0.,)*7);self.assertEqual(r.temperature,0.);self.assertEqual(r.bias,((0.,)*3,)*4);r=cosine_flow_kinetics(replace(s,removed_dof=2));self.assertEqual(r.degrees_of_freedom,7.)
        with self.assertRaises(ValueError):cosine_flow_kinetics(replace(s,removed_dof=2),ids=(0,2))
        self.assertEqual(cosine_flow_kinetics(replace(s,removed_dof=2),ids=(0,2),constraint_dof=1).degrees_of_freedom,2.)

    def test_permutation_shapes_unwrapped_periods_and_current_cell(self):
        s=fixture();r=cosine_flow_kinetics(s);order=(2,0,3,1);other=cosine_flow_kinetics(permuted(s,order));self.assertEqual(other.amplitude,r.amplitude);self.assertEqual(other.tensor,r.tensor);self.assertEqual(other.bias,tuple(r.bias[i] for i in order))
        for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):
            self.assertEqual(cosine_flow_kinetics(replace(s,**geometry)),r)
        planar=replace(s,positions=tuple((x,y,z) for (x,y,_),z in zip(s.positions,(0.,2.,4.,6.))),cell=Cell((8.,)*3));wound=replace(planar,positions=tuple((x,y,z+8*2**40) for x,y,z in planar.positions));self.assertEqual(cosine_flow_kinetics(wound),cosine_flow_kinetics(planar));self.assertNotEqual(cosine_flow_kinetics(replace(planar,cell=Cell((8.,8.,16.)))).amplitude,cosine_flow_kinetics(planar).amplitude)

    def test_dimensional_mass_normalization_bare_square_and_huge_phase(self):
        s=State((0,1),(1e308,)*2,((1.,1.,0.),(1.,1.,4.)),((.01,0.,0.),(-.01,0.,0.)),Cell((8.,)*3));r=cosine_flow_kinetics(s);self.assertEqual(r.amplitude,.02);self.assertAlmostEqual(r.energy/1e304,1.,delta=4e-16)
        s=replace(s,masses=(1e-300,1e300),velocities=((1e300,0.,0.),(0.,)*3));r=cosine_flow_kinetics(s);self.assertAlmostEqual(r.amplitude/2e-300,1.,delta=4e-16);self.assertAlmostEqual(r.energy/5e299,1.,delta=4e-16)
        s=replace(s,masses=(1.,)*2,positions=((1.,1.,0.),(1.,1.,5e307)),velocities=((.1,0.,0.),(-.1,0.,0.)),cell=Cell((8.,8.,1e308)));self.assertEqual(cosine_flow_kinetics(s).amplitude,.2)

    def test_viscosity_closed_signed_and_dimensional_range(self):
        with localcontext() as context:
            context.prec=100;D=Decimal;expected=float(D('.5')*D('.1')*D(8)**2/(4*D(PI)**2*D('.2')))
        self.assertAlmostEqual(cosine_viscosity(.2,.1,.5,8.),expected,delta=6e-17);self.assertEqual(cosine_viscosity(-.2,.1,.5,8.),-cosine_viscosity(.2,.1,.5,8.));self.assertAlmostEqual(cosine_viscosity(1.,1e-200,1e-200,1e200)*float(4*D(PI)**2),1.,delta=5e-16)

    def test_validation_and_bounded_selection(self):
        s=fixture()
        for options in (dict(ids=(99,)),dict(ids=(0,0)),dict(max_atoms=3),dict(boltzmann=0.),dict(extra_dof=100.)):
            with self.assertRaises(ValueError):cosine_flow_kinetics(s,**options)
        with self.assertRaises(ValueError):cosine_flow_kinetics(replace(s,cell=None))
        for args in ((0.,.1,1.,8.),(.1,float('nan'),1.,8.),(.1,.1,0.,8.),(.1,.1,1.,0.),(True,.1,1.,8.)):
            with self.assertRaises(ValueError):cosine_viscosity(*args)
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):cosine_flow_kinetics(s,ids=values(),max_atoms=3)
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class CosineFlowContinuation(TestCase):
    def test_analysis_after_all_ensemble_restarts_is_exact(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        def observe(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return cosine_flow_kinetics(current)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,84)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual([observe(f) for f in after],[observe(f) for f in frames[3:]])

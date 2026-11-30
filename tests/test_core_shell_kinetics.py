"""Pair-center temperature, laboratory tensors and internal-motion preservation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,core_shell_kinetics,core_shell_temperature_rescaling,rescale_core_shell_temperature
from tests.test_mofff import system
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():return replace(system(),masses=(1.,2.,3.,4.),cell=Cell((8.,9.,10.)))


def literal(s,pairs,ids=None,dimension=3,extra_dof=None,constraint_dof=0.,boltzmann=1.):
    with localcontext() as context:
        context.prec=100;D=Decimal;chosen=set(s.ids if ids is None else ids);lookup={pid:i for i,pid in enumerate(s.ids)};thermal=[tuple(map(D,row)) for row in s.velocities];active=[];internal=D(0)
        for first,second in pairs:
            if first not in chosen:continue
            i,j=lookup[first],lookup[second];m,n=map(D,(s.masses[i],s.masses[j]));center=tuple((m*D(a)+n*D(b))/(m+n) for a,b in zip(s.velocities[i],s.velocities[j]));thermal[i]=thermal[j]=center;active.append((first,second));internal+=m*n/(m+n)*sum((D(s.velocities[i][k])-D(s.velocities[j][k]))**2 for k in range(dimension))/2
        axes=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2));tensor=tuple(sum(D(s.masses[i])*thermal[i][a]*thermal[i][b] for i,pid in enumerate(s.ids) if pid in chosen) if a<dimension and b<dimension else D(0) for a,b in axes);laboratory=tuple(sum(D(s.masses[i])*D(s.velocities[i][a])*D(s.velocities[i][b]) for i,pid in enumerate(s.ids) if pid in chosen) if a<dimension and b<dimension else D(0) for a,b in axes);energy=sum(tensor[:3])/2;dof=D(dimension)*(len(chosen)-len(active))-D(dimension if extra_dof is None else extra_dof)-D(constraint_dof) if chosen else D(0);temperature=2*energy/(dof*D(boltzmann)) if dof else D(0);return dict(energy=float(energy),internal_energy=float(internal),degrees_of_freedom=float(dof),temperature=float(temperature),tensor=tuple(map(float,tensor)),source_tensor=tuple(map(float,laboratory)))


class CoreShellPhysics(TestCase):
    def test_100_digit_mixed_pairs_dimensions_constraints_and_groups(self):
        s=fixture()
        for pairs,ids,dimension,extra,boltzmann in product(((),((0,1),),((0,1),(2,3))),(None,()),(2,3),(0.,None),(.5,2.)):
            actual=core_shell_kinetics(s,pairs,ids=ids,dimension=dimension,extra_dof=extra,boltzmann=boltzmann);expected=literal(s,pairs,ids,dimension,extra,boltzmann=boltzmann)
            for name,value in expected.items():
                if isinstance(value,tuple):
                    for a,b in zip(getattr(actual,name),value):self.assertAlmostEqual(a,b,delta=2e-16)
                else:self.assertAlmostEqual(getattr(actual,name),value,delta=2e-16)
        for ids,constraint in (((0,1,2),1.),((0,1),0.),((2,3),0.)):
            actual=core_shell_kinetics(s,((0,1),),ids=ids,extra_dof=0.,constraint_dof=constraint);expected=literal(s,((0,1),),ids,extra_dof=0.,constraint_dof=constraint);self.assertAlmostEqual(actual.temperature,expected['temperature'],delta=1e-16)

    def test_thermal_and_laboratory_tensor_energy_decomposition(self):
        s=fixture();result=core_shell_kinetics(s,((0,1),(2,3)));self.assertAlmostEqual(sum(result.source_tensor[:3])/2,result.energy+result.internal_energy,delta=2e-16);self.assertNotEqual(result.source_tensor,result.tensor);self.assertEqual(result.source_tensor,result.laboratory_tensor);self.assertEqual(result.degrees_of_freedom,3.)
        for i,row in enumerate(result.thermal_velocities):
            for v,b,t in zip(s.velocities[i],result.bias_velocities[i],row):self.assertAlmostEqual(v,b+t,delta=3e-17)

    def test_rescaling_internal_motion_unselected_spin_and_two_dimensional_components(self):
        s=fixture();pairs=((0,1),);s=replace(s,radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4)
        for target,dimension in product((0.,.2,.8),(2,3)):
            result=core_shell_temperature_rescaling(s,iter(pairs),target,ids=iter((0,1,2)),dimension=dimension,extra_dof=0.);self.assertAlmostEqual(result.after.temperature,target,delta=8e-16);self.assertEqual(result.state.velocities[3],s.velocities[3]);self.assertEqual(result.state.angular_velocities,s.angular_velocities);self.assertAlmostEqual(result.after.internal_energy,result.before.internal_energy,delta=1e-16)
            for k in range(3):self.assertAlmostEqual(result.state.velocities[0][k]-result.state.velocities[1][k],s.velocities[0][k]-s.velocities[1][k],delta=2e-16)
            if dimension==2:self.assertEqual(tuple(row[2] for row in result.state.velocities),tuple(row[2] for row in s.velocities))
            self.assertEqual(rescale_core_shell_temperature(s,pairs,target,ids=(0,1,2),dimension=dimension,extra_dof=0.),result.state)

    def test_shapes_permutations_pair_direction_and_unpaired_ions(self):
        s=fixture();pairs=((0,1),);result=core_shell_kinetics(s,pairs);order=(2,0,3,1);other=core_shell_kinetics(permuted(s,order),pairs);self.assertAlmostEqual(other.temperature,result.temperature,delta=1e-16);self.assertEqual(other.thermal_velocities,tuple(result.thermal_velocities[i] for i in order));reverse=core_shell_kinetics(s,((1,0),));self.assertEqual(reverse.thermal_velocities,result.thermal_velocities);self.assertEqual(reverse.tensor,result.tensor)
        for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):self.assertEqual(core_shell_kinetics(replace(s,**geometry),pairs),result)
        boost=replace(s,velocities=tuple((x+2.,y-3.,z+4.) for x,y,z in s.velocities));self.assertAlmostEqual(core_shell_kinetics(boost,pairs).internal_energy,result.internal_energy,delta=5e-16);self.assertNotEqual(core_shell_kinetics(boost,pairs).temperature,result.temperature)

    def test_small_pair_center_in_large_internal_motion_and_mass_ranges(self):
        s=State((0,1),(1.,)*2,((1.,1.,1.),(2.,1.,1.)),((1e16+2.,0.,0.),(-1e16,0.,0.)));result=core_shell_kinetics(s,((0,1),),extra_dof=0.);self.assertEqual(result.thermal_velocities,((1.,0.,0.),)*2);self.assertEqual(result.energy,1.);self.assertEqual(result.temperature,2/3)
        s=replace(s,masses=(1e308,)*2,velocities=((.1,0.,0.),)*2);result=core_shell_kinetics(s,((0,1),),extra_dof=0.);expected=literal(s,((0,1),),extra_dof=0.);self.assertAlmostEqual(result.energy/expected['energy'],1.,delta=3e-16);self.assertEqual(result.internal_energy,0.)
        s=replace(s,masses=(1e-300,1e300),velocities=((1e300,0.,0.),(0.,)*3));result=core_shell_kinetics(s,((0,1),),extra_dof=0.);expected=literal(s,((0,1),),extra_dof=0.);self.assertEqual(result.thermal_velocities,((1e-300,0.,0.),)*2);self.assertAlmostEqual(result.internal_energy/expected['internal_energy'],1.,delta=4e-16)

    def test_empty_zero_temperature_dof_and_invalid_bounded_inputs(self):
        s=fixture();empty=core_shell_temperature_rescaling(s,(),.2,ids=());self.assertIs(empty.state,s);zero=replace(s,velocities=((0.,)*3,)*4)
        with self.assertRaises(ValueError):core_shell_temperature_rescaling(zero,((0,1),),.2)
        self.assertEqual(core_shell_temperature_rescaling(zero,((0,1),),0.).state,zero)
        for pairs,options in ((((0,1),(1,2)),{}),(((0,0),),{}),(((0,99),),{}),(((True,1),),{}),(((0,1,2),),{}),(((0,1),),dict(ids=(0,2))),(((0,1),),dict(dimension='bad')),(((0,1),),dict(dimension=True)),(((0,1),),dict(extra_dof=20)),(((0,1),),dict(max_atoms=3)),(((0,1),),dict(max_pairs=0))):
            with self.assertRaises(ValueError):core_shell_kinetics(s,pairs,**options)
        seen=[]
        def rows():
            for i in range(100):seen.append(i);yield (0,1)
        with self.assertRaises(ValueError):core_shell_kinetics(s,rows(),max_pairs=3)
        self.assertEqual(len(seen),4)
        seen=[]
        def columns():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):core_shell_kinetics(s,(columns(),))
        self.assertEqual(len(seen),3)
        seen=[]
        with self.assertRaises(ValueError):core_shell_kinetics(s,(),ids=columns(),max_atoms=3)
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class CoreShellContinuation(TestCase):
    def test_observations_and_rescaling_after_all_ensemble_shape_restarts(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();pairs=((0,1),(2,3))
        def observe(frame):
            state=replace(s,positions=frame.positions,velocities=frame.velocities);return core_shell_kinetics(state,pairs),core_shell_temperature_rescaling(state,pairs,.2).state.velocities
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual([observe(f) for f in after],[observe(f) for f in frames[3:]])

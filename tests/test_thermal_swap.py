"""Ranked kinetic exchanges, conservation and independent pair reflections."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,thermal_swap
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    coordinates=(.2,.8,1.5,4.2,4.8,5.5,2.7,7.1)
    return State(tuple(range(8)),(1.,2.,3.,4.,2.,1.,3.,2.),tuple((x,x,x) for x in coordinates),tuple((.1*(i+1),.03*(i-2),-.02*(i+2)) for i in range(8)),Cell((8.,)*3))


def literal(s,pairs):
    with localcontext() as context:
        context.prec=100;D=Decimal;velocities=list(s.velocities);transfers=[]
        for a,b in pairs:
            i=s.ids.index(a);j=s.ids.index(b);mi=D(s.masses[i]);mj=D(s.masses[j]);center=tuple((mi*D(v)+mj*D(w))/(mi+mj) for v,w in zip(s.velocities[i],s.velocities[j]));vi=tuple(2*c-D(v) for c,v in zip(center,s.velocities[i]));vj=tuple(2*c-D(v) for c,v in zip(center,s.velocities[j]));transfers.append(float(mj*sum(n*n-D(o)*D(o) for n,o in zip(vj,s.velocities[j]))/2));velocities[i]=tuple(map(float,vi));velocities[j]=tuple(map(float,vj))
        return tuple(velocities),tuple(transfers)


class ThermalSwapPhysics(TestCase):
    def test_100_digit_reflections_all_axes_selections_and_swap_counts(self):
        s=fixture()
        for axis,bins,swaps,ids in product('xyz',(4,8,12),(1,2,9),(None,(0,2,3,5))):
            r=thermal_swap(s,axis,bins,swaps=swaps,ids=ids);velocities,transfers=literal(s,r.pairs)
            for row,target in zip(r.state.velocities,velocities):
                for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=3e-16)
            for a,b in zip(r.pair_transfers,transfers):self.assertAlmostEqual(a,b,delta=3e-16)
            self.assertAlmostEqual(r.kinetic_change,0.,delta=2e-15)
            for change in r.momentum_change:self.assertAlmostEqual(change,0.,delta=2e-15)

    def test_closed_equal_and_unequal_masses_and_direction_of_transfer(self):
        s=State((0,1),(1.,)*2,((.2,0.,0.),(4.2,0.,0.)),((3.,0.,0.),(0.,)*3),Cell((8.,)*3));r=thermal_swap(s,'x',4);self.assertEqual(r.pairs,((0,1),));self.assertEqual(r.state.velocities,((0.,)*3,(3.,0.,0.)));self.assertEqual(r.energy_transfer,4.5);self.assertEqual(r.kinetic_change,0.);self.assertEqual(r.momentum_change,(0.,)*3)
        unequal=replace(s,masses=(1.,3.));r=thermal_swap(unequal,'x',4);self.assertEqual(r.state.velocities,((-1.5,0.,0.),(1.5,0.,0.)));self.assertEqual(r.energy_transfer,3.375);self.assertEqual(r.kinetic_change,0.);self.assertEqual(r.momentum_change,(0.,)*3)
        opposite=replace(s,velocities=tuple(reversed(s.velocities)));self.assertEqual(thermal_swap(opposite,'x',4).energy_transfer,-4.5)

    def test_ranking_laboratory_energy_ties_and_permutation(self):
        s=fixture();r=thermal_swap(s,'x',4,swaps=2);low=sorted((0,1,2),key=lambda i:-s.masses[i]*sum(v*v for v in s.velocities[i]));middle=sorted((3,4,5),key=lambda i:s.masses[i]*sum(v*v for v in s.velocities[i]));self.assertEqual(r.pairs,tuple(zip(low[:2],middle[:2])));order=(7,4,2,0,6,1,5,3);other=thermal_swap(permuted(s,order),'x',4,swaps=2);self.assertEqual(other.pairs,r.pairs);self.assertEqual(other.state.velocities,tuple(r.state.velocities[i] for i in order));self.assertEqual(other.energy_transfer,r.energy_transfer)
        tied=replace(s,masses=(1.,)*8,velocities=((.1,.2,.3),)*8);self.assertEqual(thermal_swap(tied,'x',4,swaps=2).pairs,((0,3),(1,4)))

    def test_boundaries_wrapping_nonperiodic_and_empty_reservoirs(self):
        s=fixture();s=replace(s,positions=((0.,0.,0.),(2.,0.,0.),(4.,0.,0.),(6.,0.,0.),(8.,0.,0.),(-8.,0.,0.),(20.,0.,0.),(28.,0.,0.)));r=thermal_swap(s,'x',4,swaps=9);self.assertEqual(set(a for a,b in r.pairs),{0,4,5});self.assertEqual(set(b for a,b in r.pairs),{2,6,7});r=thermal_swap(s,'x',4,wrapped=False);self.assertEqual(r.pairs,((0,2),));fixed=replace(s,cell=Cell((8.,)*3,periodic=(False,True,True)));self.assertEqual(thermal_swap(fixed,'x',4).pairs,((0,2),));self.assertIs(thermal_swap(s,'x',4,ids=()).state,s);self.assertIs(thermal_swap(s,'x',4,ids=(0,)).state,s)

    def test_shapes_spin_metadata_and_clock_are_unchanged(self):
        s=fixture()
        for geometry in ({},dict(radii=(.2,)*8,angular_velocities=((.1,.2,.3),)*8),dict(semiaxes=((.2,.3,.4),)*8,quaternions=((.7,.7,.2,0.),)*8,angular_momenta=((.1,.2,.3),)*8)):
            current=replace(s,**geometry,step=27,removed_dof=2);r=thermal_swap(current,'x',4)
            for field in ('radii','angular_velocities','semiaxes','quaternions','angular_momenta','positions','charges','cell','step','removed_dof'):self.assertEqual(getattr(r.state,field),getattr(current,field))

    def test_local_centers_mass_overflow_square_overflow_and_source_sentinel(self):
        s=State((0,1),(1.,3.),((.2,0.,0.),(4.2,0.,0.)),((2.**40+3.,0.,0.),(2.**40,0.,0.)),Cell((8.,)*3));r=thermal_swap(s,'x',4);expected,_=literal(s,r.pairs);self.assertEqual(r.state.velocities,expected);self.assertEqual(r.momentum_change,(0.,)*3);self.assertEqual(r.kinetic_change,0.)
        s=replace(s,velocities=((2.**53+4.,0.,0.),(2.**53,0.,0.)));r=thermal_swap(s,'x',4);self.assertEqual(r.state.velocities,((2.**53-2.,0.,0.),(2.**53+2.,0.,0.)));self.assertEqual(r.kinetic_change,0.);self.assertEqual(r.momentum_change,(0.,)*3)
        s=replace(s,masses=(1e308,)*2,velocities=((.5,0.,0.),(.25,0.,0.)));r=thermal_swap(s,'x',4);self.assertEqual(r.state.velocities,tuple(reversed(s.velocities)));self.assertAlmostEqual(r.energy_transfer/9.375e306,1.,delta=3e-16)
        s=replace(s,masses=(1e-200,)*2,velocities=((2e200,0.,0.),(1e200,0.,0.)));r=thermal_swap(s,'x',4);self.assertEqual(r.state.velocities,tuple(reversed(s.velocities)));self.assertAlmostEqual(r.energy_transfer/1.5e200,1.,delta=5e-16)
        s=replace(s,masses=(2.,)*2,velocities=((2e5,0.,0.),(1e5,0.,0.)));r=thermal_swap(s,'x',4);self.assertEqual(r.energy_transfer,3e10);self.assertEqual(len(r.pairs),1)

    def test_validation_and_bounded_selection(self):
        s=fixture()
        for options in (dict(axis='q'),dict(bins=2),dict(bins=3),dict(bins=True),dict(bins=10**1000),dict(swaps=0),dict(swaps=True),dict(ids=(99,)),dict(ids=(0,0)),dict(wrapped=1),dict(max_atoms=7)):
            with self.assertRaises(ValueError):thermal_swap(s,**options)
        for cell in (None,Cell((8.,)*3,(1.,0.,0.))):
            with self.assertRaises(ValueError):thermal_swap(replace(s,cell=cell))
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):thermal_swap(s,ids=values(),max_atoms=3)
        self.assertEqual(len(seen),4)
        huge=replace(s,masses=(1e308,)*8,velocities=((1e308,0.,0.),)*8)
        with self.assertRaises(ValueError):thermal_swap(huge,'x',4)


@skipUnless(np is not None,'requires arrays extra')
class ThermalSwapContinuation(TestCase):
    def test_snapshot_exchange_after_all_ensemble_restarts_is_exact(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        def observe(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));result=thermal_swap(current,'x',4,swaps=2);return result.state.velocities,result.pairs,result.energy_transfer,result.kinetic_change,result.momentum_change
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*8),dict(semiaxes=((.2,.3,.4),)*8,angular_momenta=((.01,.02,.03),)*8)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.003),),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual([observe(f) for f in after],[observe(f) for f in frames[3:]])

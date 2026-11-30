"""Component-selective momentum transfer and independent elastic reflections."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,momentum_swap
from tests.test_thermal_swap import fixture as thermal_fixture
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    s=thermal_fixture()
    return replace(s,velocities=tuple(tuple((-.1 if 3<=i<=5 else .1)*(i+1)*scale for scale in (1.,.7,.3)) for i in range(8)))


def literal(s,pairs,component):
    with localcontext() as context:
        context.prec=100;D=Decimal;velocities=list(s.velocities);transfers=[]
        for a,b in pairs:
            i=s.ids.index(a);j=s.ids.index(b);mi=D(s.masses[i]);mj=D(s.masses[j]);vi=D(s.velocities[i][component]);vj=D(s.velocities[j][component]);center=(mi*vi+mj*vj)/(mi+mj);ni=2*center-vi;nj=2*center-vj;first=list(s.velocities[i]);second=list(s.velocities[j]);first[component]=float(ni);second[component]=float(nj);velocities[i]=tuple(first);velocities[j]=tuple(second);transfers.append(float(mi*(ni-vi)))
        return tuple(velocities),tuple(transfers)


class MomentumSwapPhysics(TestCase):
    def test_100_digit_reflections_all_axis_pairs_targets_and_counts(self):
        s=fixture()
        for axis,velocity_axis,target,swaps in product('xyz','xyz',(None,.2,.6),(1,2,9)):
            r=momentum_swap(s,velocity_axis,axis,4,target=target,swaps=swaps);velocities,transfers=literal(s,r.pairs,'xyz'.index(velocity_axis))
            for row,expected in zip(r.state.velocities,velocities):
                for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=3e-16)
            for a,b in zip(r.pair_transfers,transfers):self.assertAlmostEqual(a,b,delta=6e-16)
            self.assertAlmostEqual(r.kinetic_change,0.,delta=3e-15)
            for v in r.momentum_change:self.assertAlmostEqual(v,0.,delta=3e-15)

    def test_closed_equal_unequal_masses_and_source_sign(self):
        s=State((0,1),(1.,)*2,((.2,0.,0.),(4.2,0.,0.)),((3.,2.,1.),(-1.,4.,5.)),Cell((8.,)*3));r=momentum_swap(s,'x','x',4);self.assertEqual(r.state.velocities,((-1.,2.,1.),(3.,4.,5.)));self.assertEqual(r.momentum_transfer,-4.);self.assertEqual(r.kinetic_change,0.);self.assertEqual(r.momentum_change,(0.,)*3)
        r=momentum_swap(replace(s,masses=(1.,3.)),'x','x',4);self.assertEqual(r.state.velocities,((-3.,2.,1.),(1.,4.,5.)));self.assertEqual(r.momentum_transfer,-6.);self.assertEqual(r.kinetic_change,0.);self.assertEqual(r.momentum_change,(0.,)*3)

    def test_rank_targets_signs_zero_components_ties_and_order(self):
        s=fixture()
        for target in (None,.2,.6,1e300):
            r=momentum_swap(s,'x','x',4,target=target,swaps=2);low=sorted((0,1,2),key=lambda i:-s.velocities[i][0] if target is None else abs(Decimal(s.velocities[i][0])-Decimal(target)));middle=sorted((3,4,5),key=lambda i:s.velocities[i][0] if target is None else abs(Decimal(s.velocities[i][0])+Decimal(target)))
            if target!=1e300:self.assertEqual(r.pairs,tuple(zip(low[:2],middle[:2])))
            else:self.assertEqual(r.pairs,((2,5),(1,4)))
            order=(7,4,2,0,6,1,5,3);other=momentum_swap(permuted(s,order),'x','x',4,target=target,swaps=2);self.assertEqual(other.pairs,r.pairs);self.assertEqual(other.state.velocities,tuple(r.state.velocities[i] for i in order));self.assertEqual(other.momentum_transfer,r.momentum_transfer)
        zero=replace(s,velocities=((0.,.1,.2),)*8);self.assertEqual(momentum_swap(zero,'x','x',4,swaps=2).pairs,((0,3),(1,4)));wrong=replace(s,velocities=tuple((-1.,0.,0.) if i<3 else (1.,0.,0.) for i in range(8)));self.assertIs(momentum_swap(wrong,'x','x',4).state,wrong)

    def test_wrapping_boundaries_and_empty_selections(self):
        s=fixture();wound=replace(s,positions=tuple((row[0]+8*(i-4),row[1],row[2]) for i,row in enumerate(s.positions)));self.assertEqual(momentum_swap(wound,'x','x',4,swaps=2).pairs,momentum_swap(s,'x','x',4,swaps=2).pairs);self.assertEqual(momentum_swap(wound,'x','x',4,wrapped=False).pairs,());self.assertEqual(momentum_swap(replace(wound,cell=Cell((8.,)*3,periodic=(False,True,True))),'x','x',4).pairs,());self.assertIs(momentum_swap(s,ids=()).state,s);self.assertIs(momentum_swap(s,ids=(0,)).state,s)
        boundary=replace(s,positions=((2.,0.,0.),(0.,0.,0.),(2.,0.,0.),(6.,0.,0.),(4.,0.,0.),(6.,0.,0.),(3.,0.,0.),(7.,0.,0.)));self.assertEqual(momentum_swap(boundary,'x','x',4,swaps=9).pairs,((1,4),))

    def test_finite_shapes_spin_and_metadata_preserved(self):
        s=fixture();baseline=momentum_swap(s,'x','z',4,swaps=2)
        for geometry in (dict(radii=(.2,)*8,angular_velocities=((.1,.2,.3),)*8),dict(semiaxes=((.2,.3,.4),)*8,quaternions=((.7,.7,.2,0.),)*8,angular_momenta=((.1,.2,.3),)*8)):
            current=replace(s,**geometry,step=27,removed_dof=2);r=momentum_swap(current,'x','z',4,swaps=2);self.assertEqual(r.state.velocities,baseline.state.velocities)
            for field in ('radii','angular_velocities','semiaxes','quaternions','angular_momenta','positions','charges','cell','step','removed_dof'):self.assertEqual(getattr(r.state,field),getattr(current,field))

    def test_mass_sum_overflow_large_targets_and_unrepresentable_absolute_energy(self):
        s=State((0,1),(1e308,)*2,((.2,0.,0.),(4.2,0.,0.)),((.1,0.,0.),(-.05,0.,0.)),Cell((8.,)*3));r=momentum_swap(s,'x','x',4);self.assertEqual(r.state.velocities,tuple(reversed(s.velocities)));self.assertAlmostEqual(r.momentum_transfer/(-1.5e307),1.,delta=3e-16)
        s=replace(s,masses=(1.,)*2,velocities=((1e200,0.,0.),(-1e200,0.,0.)));r=momentum_swap(s,'x','x',4);self.assertEqual(r.state.velocities,tuple(reversed(s.velocities)));self.assertEqual(r.kinetic_change,0.);self.assertEqual(r.momentum_transfer,-2e200)
        s=fixture();r=momentum_swap(s,'x','x',4,target=1e300,swaps=2);self.assertEqual(r.pairs,((2,5),(1,4)))

    def test_validation_and_bounded_ids(self):
        s=fixture()
        for options in (dict(axis='q'),dict(velocity_axis='q'),dict(bins=2),dict(bins=3),dict(bins=True),dict(bins=10**1000),dict(swaps=0),dict(target=0.),dict(target=-1.),dict(target=True),dict(target=float('inf')),dict(ids=(99,)),dict(ids=(0,0)),dict(wrapped=1),dict(max_atoms=7)):
            with self.assertRaises(ValueError):momentum_swap(s,**options)
        for cell in (None,Cell((8.,)*3,(1.,0.,0.))):
            with self.assertRaises(ValueError):momentum_swap(replace(s,cell=cell))
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):momentum_swap(s,ids=values(),max_atoms=3)
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class MomentumSwapContinuation(TestCase):
    def test_snapshot_exchange_after_all_ensemble_restarts_is_exact(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture()
        def observe(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));r=momentum_swap(current,'x','z',4,target=.4,swaps=2);return r.state.velocities,r.pairs,r.momentum_transfer,r.kinetic_change,r.momentum_change
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*8),dict(semiaxes=((.2,.3,.4),)*8,angular_momenta=((.01,.02,.03),)*8)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,82)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.003),),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual([observe(f) for f in after],[observe(f) for f in frames[3:]])

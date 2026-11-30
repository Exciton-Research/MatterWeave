"""Heat-current contractions, nonsymmetric tensors, ranges and continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,heat_flux
from tests.test_mofff import system
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


def fixture():return replace(system(),masses=(1.,2.,3.,4.),cell=Cell((8.,9.,10.)))


def fields(s,width=6):return tuple((i-1)*.3 for i in range(len(s.ids))),tuple(tuple((i+1)*(k-2)*.07 for k in range(width)) for i in range(len(s.ids)))


def literal(s,potential=None,stress=None,kinetic=None,ids=None,volume=None,stress_scale=1.):
    with localcontext() as context:
        context.prec=100;D=Decimal;chosen=set(s.ids if ids is None else ids);width=len(stress[0]) if stress else 6;slots=((0,3,4),(3,1,5),(4,5,2)) if width==6 else ((0,3,4),(6,1,5),(7,8,2));conv=[D(0)]*3;cond=[D(0)]*3
        for i,pid in enumerate(s.ids):
            if pid not in chosen:continue
            velocity=tuple(map(D,s.velocities[i]));energy=(D(kinetic[i]) if kinetic is not None else D(s.masses[i])*sum(v*v for v in velocity)/2)+(D(potential[i]) if potential is not None else D(0))
            for k in range(3):
                conv[k]+=energy*velocity[k]
                if stress is not None:cond[k]-=D(stress_scale)*sum(D(stress[i][j])*v for j,v in zip(slots[k],velocity))
        denominator=D(1)
        for v in s.cell.lengths if volume=='cell' else () if volume is None else (volume,):denominator*=D(v)
        return tuple(float((a+b)/denominator) for a,b in zip(conv,cond)),tuple(float(v/denominator) for v in conv),tuple(float(v/denominator) for v in cond)


class HeatFluxPhysics(TestCase):
    def test_100_digit_energy_stress_contractions_groups_and_normalization(self):
        s=fixture()
        for width,ids,volume,stress_scale,explicit in product((6,9),(None,s.ids[::2],(),(s.ids[1],)),(None,2.,'cell'),(.5,2.),(False,True)):
            pe,stress=fields(s,width);ke=(.1,.2,.3,.4) if explicit else None;actual=heat_flux(s,pe,stress,kinetic_energies=ke,ids=ids,volume=volume,stress_scale=stress_scale);expected=literal(s,pe,stress,ke,ids,volume,stress_scale);self.assertEqual(actual.stress_components,width);self.assertEqual(actual.vector,actual.total+actual.convective)
            for row,target in zip((actual.total,actual.convective,actual.conductive),expected):
                for a,b in zip(row,target):self.assertAlmostEqual(a,b,delta=4e-17)

    def test_nonsymmetric_centroid_contraction_uses_rows_without_transposition(self):
        s=State((0,),(1.,),((0.,)*3,),((1.,2.,3.),));stress=((1.,2.,3.,4.,5.,6.,7.,8.,9.),);actual=heat_flux(s,(2.,),stress,kinetic_energies=(0.,));self.assertEqual(actual.convective,(2.,4.,6.));self.assertEqual(actual.conductive,(-24.,-29.,-35.));self.assertEqual(actual.total,(-22.,-25.,-29.))

    def test_ideal_gas_zero_velocity_and_closed_convective_current(self):
        s=State((0,1),(2.,3.),((0.,)*3,)*2,((1.,2.,0.),(-1.,0.,2.)));result=heat_flux(s);self.assertEqual(result.convective,(-2.5,10.,15.));self.assertEqual(result.total,result.convective);self.assertEqual(result.conductive,(0.,)*3);self.assertEqual(heat_flux(replace(s,velocities=((0.,)*3,)*2),(1.,2.),((1.,)*6,)*2).vector,(0.,)*6)

    def test_order_shapes_velocity_reversal_and_explicit_input_alignment(self):
        s=fixture();pe,stress=fields(s,9);result=heat_flux(s,pe,stress);order=(2,0,3,1);other=heat_flux(permuted(s,order),tuple(pe[i] for i in order),tuple(stress[i] for i in order));self.assertEqual(other.total,result.total);self.assertEqual(other.convective,result.convective);self.assertEqual(other.conductive,result.conductive)
        reversed_state=replace(s,velocities=tuple(tuple(-v for v in row) for row in s.velocities));reverse=heat_flux(reversed_state,pe,stress);self.assertEqual(reverse.vector,tuple(-v for v in result.vector))
        for geometry in (dict(radii=(.2,)*4,angular_velocities=((.1,.2,.3),)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)):self.assertEqual(heat_flux(replace(s,**geometry),pe,stress),result)

    def test_factored_ranges_signed_cancellation_subnormal_sums_and_cell_volume(self):
        s=State((0,),(1.,),((0.,)*3,),((1e-308,0.,0.),));actual=heat_flux(s,(1e308,),kinetic_energies=(1e308,));expected=literal(s,(1e308,),kinetic=(1e308,));self.assertEqual(actual.total,expected[0])
        s=State((0,1),(1.,)*2,((0.,)*3,)*2,((2.,0.,0.),)*2);self.assertEqual(heat_flux(s,(1e308,-1e308),kinetic_energies=(0.,0.)).vector,(0.,)*6)
        tiny=nextafter(0.,1.);s=State(range(4),(1.,)*4,((0.,)*3,)*4,((.25,0.,0.),)*4);self.assertEqual(heat_flux(s,(tiny,)*4,kinetic_energies=(0.,)*4).total,(tiny,0.,0.))
        s=State((0,),(1e-200,),((0.,)*3,),((1e200,0.,0.),),Cell((1e200,)*3))
        for volume in (1e200,'cell'):
            actual=heat_flux(s,volume=volume);expected=literal(s,volume=volume);self.assertAlmostEqual(actual.total[0]/expected[0][0],1.,delta=5e-16)

    def test_validation_consistent_widths_known_ids_and_bounded_iterators(self):
        s=fixture()
        for pe,stress,options in (((1.,),None,{}),(None,((0.,)*6,),{}),(None,((0.,)*6,(0.,)*9,(0.,)*6,(0.,)*6),{}),((True,)*4,None,{}),(None,None,dict(kinetic_energies=(-1.,)*4)),(None,None,dict(ids=(99,))),(None,None,dict(ids=(0,0))),(None,None,dict(volume=0.)),(None,None,dict(volume='bad')),(None,None,dict(stress_scale=0.)),(None,None,dict(max_atoms=3))):
            with self.assertRaises(ValueError):heat_flux(s,pe,stress,**options)
        with self.assertRaises(ValueError):heat_flux(replace(s,cell=None),volume='cell')
        seen=[]
        def values():
            for i in range(100):seen.append(i);yield float(i)
        with self.assertRaises(ValueError):heat_flux(s,values())
        self.assertEqual(len(seen),5)
        seen=[]
        with self.assertRaises(ValueError):heat_flux(s,stress=(values(),(0.,)*6,(0.,)*6,(0.,)*6))
        self.assertEqual(len(seen),10)
        seen=[]
        def ids():
            for i in range(100):seen.append(i);yield i
        with self.assertRaises(ValueError):heat_flux(s,ids=ids(),max_atoms=3)
        self.assertEqual(len(seen),4)


@skipUnless(np is not None,'requires arrays extra')
class HeatFluxContinuation(TestCase):
    def test_all_ensemble_shape_checkpoint_observations_continue_exactly(self):
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=fixture();pe,stress=fields(s,9)
        def observe(frame):
            state=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return heat_flux(state,pe,stress),heat_flux(state,pe,stress,ids=(0,2),volume='cell')
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);after=list(restart(path,steps=5,pressure=True));self.assertEqual([observe(f) for f in after],[observe(f) for f in frames[3:]])

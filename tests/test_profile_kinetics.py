"""Mass-weighted spatial flow subtraction and independent per-bin DOF equations."""

from dataclasses import replace
from decimal import Decimal,localcontext,ROUND_FLOOR
from itertools import product
from math import fsum
from unittest import TestCase,skipUnless

from matterweave import State,Cell,ProfileKinetics,profile_kinetics,kinetic_analysis,deformation_velocity_bias

try:
    import numpy as np
except ImportError:
    np=None


def system():
    cell=Cell((8.,9.,10.),(.3,-.2,.4));positions=tuple(cell.cartesian(row) for row in product((.1,.35,.6,.85),(.25,.75),(.25,.75)));velocities=tuple((.03*(i%5)-.04,.02*(i%3)-.03,-.01*(i%4)+.02) for i in range(16));return State(range(16),tuple(float(1+i%3) for i in range(16)),positions,velocities,cell,types=tuple(1+i%2 for i in range(16)))


def oracle(s,bins,flags,ids=None,bias=None,extra=None,constraints=0.,dimension=3):
    """Literal 100-digit fractions, bin means and kinetic/DOF formulas."""
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;lx,ly,lz=map(D,s.cell.lengths);xy,xz,yz=map(D,s.cell.tilts);indices=tuple(i for i,pid in enumerate(s.ids) if ids is None or pid in ids);size=bins[0]*bins[1]*bins[2];members=[[] for k in range(size)];prefix=((0.,)*3,)*len(s.ids) if bias is None else bias;velocities={i:tuple(D(v)-D(b) for v,b in zip(s.velocities[i],prefix[i])) for i in indices};thermal={};means=[];moments=[];counts=[];temperatures=[];axes=((0,0),(1,1),(2,2),(0,1),(0,2),(1,2));streaming=sum(flags);extra=dimension-streaming if extra is None else extra;adjust=D(extra)+D(constraints)
        for i in indices:
            px,py,pz=map(D,s.positions[i]);z=pz/lz;y=(py-yz*z)/ly;x=(px-xy*y-xz*z)/lx;fractional=tuple(value-value.to_integral_value(rounding=ROUND_FLOOR) if periodic else value for value,periodic in zip((x,y,z),s.cell.periodic));slots=tuple(min(n-1,max(0,int((value*n).to_integral_value(rounding=ROUND_FLOOR)))) for value,n in zip(fractional,bins));members[slots[0]+bins[0]*(slots[1]+bins[1]*slots[2])].append(i)
        for group in members:
            mass=sum(D(s.masses[i]) for i in group);mean=tuple(sum(D(s.masses[i])*velocities[i][k] for i in group)/mass if active and group else D(0) for k,active in enumerate(flags));means.append(tuple(map(float,mean)));counts.append(len(group))
            for i in group:thermal[i]=tuple(v-m if k<dimension else D(0) for k,(v,m) in enumerate(zip(velocities[i],mean)))
            moment=tuple(sum(D(s.masses[i])*thermal[i][a]*thermal[i][b] for i in group) for a,b in axes);moments.append(moment);dof=(D(dimension)-adjust/len(indices))*len(group)-streaming if indices else D(-streaming);temperatures.append(float(sum(moment[:3])/dof) if group and dof>0 else 0.)
        tensor=tuple(float(sum(row[k] for row in moments)) for k in range(6));dof=D(dimension)*len(indices)-adjust-streaming*size if indices else D(0);temperature=float(sum(sum(row[:3]) for row in moments)/dof) if dof>0 else 0.;return tuple(counts),tuple(means),tensor,temperature,tuple(temperatures)


class ProfilePhysics(TestCase):
    def test_one_bin_com_and_no_streaming_closed_equivalences(self):
        s=system();r=profile_kinetics(s,(1,1,1));self.assertIsInstance(r,ProfileKinetics);expected=kinetic_analysis(s,remove_com=True)
        for a,b in zip(r.tensor,expected.tensor):self.assertAlmostEqual(a,b,delta=2e-18)
        self.assertEqual(r.degrees_of_freedom,expected.degrees_of_freedom);self.assertEqual(r.counts,(16,));self.assertEqual(r.assignments,(0,)*16)
        raw=profile_kinetics(s,(2,2,2),streaming_axes=(0,0,0));self.assertEqual(raw.kinetics,kinetic_analysis(s));self.assertEqual(raw.mean_velocities,((0.,)*3,)*8)
        closed=State((0,1),(1.,3.),((1.,)*3,(2.,)*3),((1.,2.,3.),(-1.,0.,1.)),Cell((8.,)*3));r=profile_kinetics(closed,(1,1,1),streaming_axes=(1,0,0));self.assertEqual(r.mean_velocities,((-.5,0.,0.),));self.assertEqual(r.tensor,(3.,4.,12.,3.,3.,6.));self.assertEqual(r.energy,9.5)

    def test_100_digit_bin_means_tensors_and_temperatures(self):
        s=system();bias=deformation_velocity_bias(s,(.1,-.04,.02,.03,-.01,.02))
        for bins,flags,ids,prefix in product(((2,1,1),(2,2,2)),((1,1,1),(1,0,1),(0,1,0),(0,0,0)),(None,s.ids[::2]),(None,bias)):
            expected=oracle(s,bins,flags,ids,prefix);r=profile_kinetics(s,bins,streaming_axes=flags,ids=ids,bias=prefix);self.assertEqual(r.counts,expected[0])
            for a,b in zip(r.tensor,expected[2]):self.assertAlmostEqual(a,b,delta=2e-17)
            self.assertAlmostEqual(r.temperature,expected[3],delta=2e-18)
            for a,b in zip(r.bin_temperatures,expected[4]):self.assertAlmostEqual(a,b,delta=3e-18)

    def test_bin_constraints_extra_dof_and_occupied_energy_identity(self):
        s=system();r=profile_kinetics(s,(2,2,2),streaming_axes=(1,0,1),extra_dof=.5,constraint_dof=2.);self.assertEqual(r.degrees_of_freedom,29.5);self.assertAlmostEqual(fsum(r.bin_degrees_of_freedom),r.degrees_of_freedom,delta=1e-14);self.assertAlmostEqual(fsum(d*t for d,t in zip(r.bin_degrees_of_freedom,r.bin_temperatures)),r.degrees_of_freedom*r.temperature,delta=2e-17);self.assertAlmostEqual(fsum(r.bin_energies),r.energy,delta=2e-18)
        r=profile_kinetics(s,(2,2,2),ids=s.ids[::2]);self.assertIn(0,r.counts);self.assertEqual(r.degrees_of_freedom,0.);self.assertEqual(r.temperature,0.);self.assertTrue(any(d<0 for d in r.bin_degrees_of_freedom));self.assertEqual(r.assignments[1],-1);self.assertEqual(r.kinetics.thermal_velocities[1],(0.,)*3)
        constrained=replace(s,removed_dof=2);self.assertEqual(profile_kinetics(constrained,(2,1,1)),profile_kinetics(s,(2,1,1),constraint_dof=2))
        with self.assertRaises(ValueError):profile_kinetics(constrained,(2,1,1),ids=(0,2))

    def test_periodic_images_nonperiodic_clamping_and_boost_invariance(self):
        s=system();moved=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)));a=profile_kinetics(s,(2,2,2));b=profile_kinetics(moved,(2,2,2));self.assertEqual(a.assignments,b.assignments);self.assertEqual(a.tensor,b.tensor)
        exact=State(range(4),(1.,2.,1.,2.),((1.,1.,1.),(2.,1.,1.),(5.,1.,1.),(6.,1.,1.)),((0.,1.,2.),(2.,3.,4.),(4.,1.,0.),(2.,1.,2.)),Cell((8.,)*3));boost=2.**45;shifted=replace(exact,velocities=tuple(tuple(v+boost for v in row) for row in exact.velocities));self.assertEqual(profile_kinetics(exact,(2,1,1)).tensor,profile_kinetics(shifted,(2,1,1)).tensor)
        cell=Cell((2.,3.,4.),periodic=(False,False,False));outside=State((0,1),(1.,1.),((-3.,-4.,-5.),(4.,5.,6.)),((0.,)*3,)*2,cell);self.assertEqual(profile_kinetics(outside,(2,1,1),streaming_axes=(1,0,0)).assignments,(0,1))

    def test_two_dimensions_empty_group_and_validation(self):
        s=system();r=profile_kinetics(s,(2,1,1),dimension=2);self.assertEqual(r.streaming_axes,(True,True,False));self.assertEqual(r.tensor[2],0.);self.assertEqual(r.degrees_of_freedom,28.)
        r=profile_kinetics(s,(2,2,2),ids=());self.assertEqual(r.counts,(0,)*8);self.assertEqual(r.array,((0,0.),)*8);self.assertEqual(r.temperature,0.)
        for state,bins,kwargs in ((replace(s,cell=None),(1,1,1),{}),(s,(0,1,1),{}),(s,(1,1),{}),(s,(1,1,True),{}),(s,(100,100,100),{}),(s,(2,2,2),dict(max_atoms=1)),(s,(2,2,2),dict(streaming_axes=(1,2,0))),(s,(2,2,2),dict(dimension=2)),(s,(2,2,2),dict(extra_dof=100)),(s,(2,2,2),dict(ids=(999,))),(s,(2,2,2),dict(bias=()))):
            with self.assertRaises(ValueError):profile_kinetics(state,bins,**kwargs)


@skipUnless(np is not None,'requires arrays extra')
class ProfileContinuation(TestCase):
    def test_binned_profiles_after_exact_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_mofff import system as four_sites
        s=replace(four_sites(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return tuple(profile_kinetics(current,(2,1,1),streaming_axes=flags,bias=deformation_velocity_bias(current,(.1,-.04,.02,.03,-.01,.02))) for flags in ((1,1,1),(1,0,0)))
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

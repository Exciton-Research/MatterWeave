"""Independent area work, lattice-face geometry and immutable physical continuation."""

from dataclasses import replace
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,HarmonicBonds,SoftCoreLennardJones,RadialMixture,PeriodicImages,test_area_perturbation,test_area_tension,evaluate
from tests.test_berendsen_pressure import system
from tests.test_softcore_lj import continuation

try:
    import numpy as np
except ImportError:
    np=None


class TestAreaLaw(TestCase):
    def test_exact_harmonic_area_work_and_surface_tension(self):
        s=State((0,1),(1.,1.),((0.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2,Cell((8.,9.,10.)));p=HarmonicBonds(((0,1),),2.,0.)
        for factor in (.8,.995,1.,1.005,1.2):
            a=test_area_perturbation(s,[p],.7,plane='yz',scale_factor=factor);expected=1/factor**2-1;self.assertAlmostEqual(a.delta_energy,expected,delta=6e-16);self.assertAlmostEqual(a.delta_area,90*(factor-1),delta=2e-15)
            if factor!=1:self.assertAlmostEqual(test_area_tension((a.delta_energy,)*3,.7,a.delta_area),expected/a.delta_area,delta=1e-14)
        a=test_area_perturbation(s,[p],.7,plane='yz',scale_factor=1.000001);self.assertAlmostEqual(a.delta_energy/a.delta_area,-2/90,delta=4e-8);self.assertAlmostEqual(test_area_tension((a.delta_energy,),.7,a.delta_area,interfaces=2),a.delta_energy/a.delta_area/2,delta=1e-17)

    def test_lattice_face_scaling_fractional_positions_and_preserved_fields(self):
        base=replace(system(),charges=(.3,-.2,.1,-.4),charge_velocities=(.01,)*4,step=17);p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.)
        for plane in ('xy','xz','yz'):
            for skew in (False,True):
                s=replace(base,cell=Cell((8.,9.,10.),(.6,-.3,.4) if skew else (0.,)*3));before=repr(s)
                for factor in (.8,1.,1.2):
                    a=test_area_perturbation(s,[p],.7,plane=plane,scale_factor=factor);self.assertEqual(repr(s),before);self.assertAlmostEqual(a.state.cell.volume/s.cell.volume,1.,delta=5e-16)
                    for old,new in zip(s.positions,a.state.positions):
                        for x,y in zip(s.cell.fractional(old),a.state.cell.fractional(new)):self.assertAlmostEqual(x,y,delta=2e-16)
                    axes=tuple('xyz'.index(c) for c in plane);u,v=(s.cell.vectors[i] for i in axes);area=sqrt(sum(x*x for x in (u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])));self.assertAlmostEqual(a.area,area,delta=2e-14)
                    for name in ('ids','masses','velocities','types','charges','charge_velocities','step'):self.assertEqual(getattr(a.state,name),getattr(s,name))
                    if factor==1:self.assertEqual(a.delta_energy,0.);self.assertEqual(a.state.positions,s.positions)

    def test_virial_derivative_typed_images_and_finite_extreme_geometry(self):
        s=replace(system(),types=(1,)*4);p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5);work=evaluate(s,[p],virial=True).virial
        for plane in ('xy','xz','yz'):
            h=1e-6;a=test_area_perturbation(s,[p],.7,plane=plane,scale_factor=1+h);b=test_area_perturbation(s,[p],.7,plane=plane,scale_factor=1-h);tangent=tuple('xyz'.index(c) for c in plane);normal=next(i for i in range(3) if i not in tangent);expected=work[normal]-.5*sum(work[i] for i in tangent);self.assertAlmostEqual((a.delta_energy-b.delta_energy)/(2*h),expected,delta=2e-10)
        for model in (RadialMixture(((1,1,p),)),PeriodicImages(p)):
            a=test_area_perturbation(s,[model],.7);self.assertEqual(a.delta_energy,evaluate(a.state,[model]).energy-evaluate(s,[model]).energy)
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((0.,)*3,)*2,Cell((1.,1.,5e-324)));a=test_area_perturbation(s,[HarmonicBonds(((0,1),),0.,0.)],.7,scale_factor=5e-324);self.assertEqual(a.state.cell.lengths[2],1.);self.assertEqual(a.delta_energy,0.)

    def test_invalid_inputs_and_normalization(self):
        s=system();p=SoftCoreLennardJones()
        for options in (dict(plane='yx'),dict(scale_factor=0.),dict(scale_factor=-1.),dict(scale_factor=True),dict(boltzmann=0.),dict(max_atoms=1)):
            with self.assertRaises(ValueError):test_area_perturbation(s,[p],.7,**options)
        for state in (replace(s,cell=None),replace(s,cell=Cell(s.cell.lengths,periodic=(True,True,False)))):
            with self.assertRaises(ValueError):test_area_perturbation(state,[p],.7)
        for options in (dict(delta_area=0.),dict(delta_area=1.,interfaces=0),dict(delta_area=1.,interfaces=1.5)):
            with self.assertRaises(ValueError):test_area_tension((1.,),.7,**options)
        self.assertEqual(test_area_tension((0.,0.),.7,1.),0.)


@skipUnless(np is not None,'NumPy is optional')
class TestAreaDynamics(TestCase):
    def test_observations_preserve_point_and_body_random_phase(self):
        from matterweave import Langevin
        from matterweave.array_md import periodic_md
        s=system();p=SoftCoreLennardJones(.2,1.1,.3,cutoff=3.5)
        for body in (False,True):
            geometry=dict(semiaxes=((.1,.2,.3),)*4,angular_momenta=((.001,.002,.003),)*4) if body else {};frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,potentials=[p],steps=7,dt=.001,pressure=True,thermostat=Langevin(.01,.3,42),**geometry))
            for frame in frames:
                state=replace(s,positions=tuple(map(tuple,frame.positions)),velocities=tuple(map(tuple,frame.velocities)),step=frame.step,**(dict(semiaxes=geometry['semiaxes'],quaternions=frame.quaternions,angular_momenta=frame.angular_momenta) if body else {}));before=repr(state);a=test_area_perturbation(state,[p],.7);self.assertEqual(repr(state),before)
                if body:self.assertEqual(state.quaternions,a.state.quaternions);self.assertEqual(state.angular_momenta,a.state.angular_momenta)
            with TemporaryDirectory() as tmp:continuation(Path(tmp)/'phase.npz',frames,mid=3)

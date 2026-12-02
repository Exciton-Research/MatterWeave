"""Analytic controls for smooth and cutoff-discontinuous EAM curvature."""

from math import sqrt
from unittest import TestCase,skipUnless

try:
    import numpy as np
except ImportError:
    np=None
if np is not None:
    from benchmarks.copper_ensemble_curvature import FrozenShear,table_second,cutoff_shell
    from matterweave import Cell,EAM
    from matterweave.array_eam import _ArrayEAM,_ArrayTable


@skipUnless(np is not None,'requires arrays extra')
class EnsembleCurvature(TestCase):
    def test_cubic_table_second_derivative_and_linear_extrapolation(self):
        from matterweave.eam import _Table
        x=np.arange(51)*.1;table=_ArrayTable(_Table(tuple(x*x),.1))
        np.testing.assert_allclose(table_second(table,np.array([.35,.72,1.21,4.61])),2.,atol=1e-11)
        np.testing.assert_array_equal(table_second(table,np.array([-.1,5.1])),0.)

    def test_analytic_many_body_curvature_and_conjugate_virial(self):
        rgrid=np.arange(31)*.1
        model=EAM(('X',),(tuple((np.arange(101)*.1)**2),),(tuple((3-rgrid)**2),),((0.,)*31,),.1,.1,3.,array_backend='numpy')
        x=np.array(((0.,0.,0.),(1.3,.7,.2)));cell=Cell((8.,)*3);delta=x[0]-x[1];r=np.linalg.norm(delta)
        rp=delta[0]*delta[1]/r;rpp=delta[1]**2/r-(delta[0]*delta[1])**2/r**3
        exact=24*(3-r)**2*rp**2-8*(3-r)**3*rpp
        frozen=FrozenShear(model,x,cell);value=frozen.evaluate(second=True);sweep=frozen.sweep([1e-3,1e-4],[.001,.01])
        self.assertAlmostEqual(value['energy'],2*(3-r)**4,places=11)
        self.assertAlmostEqual(value['regular'],exact,places=10)
        direct=_ArrayEAM(model,(1,1))(x,cell,True)
        self.assertAlmostEqual(value['first'],-direct.virial[3],places=11)
        self.assertAlmostEqual(sweep['energy_curvature_eV']['0.0001'],exact,delta=2e-6)
        self.assertAlmostEqual(sweep['virial_curvature_eV']['0.0001'],exact,delta=2e-6)
        self.assertEqual(sweep['cutoff_shell_eV'],{'0.001':0.,'0.01':0.})

    @staticmethod
    def linear_cutoff(jump=0.):
        r=np.arange(31)*.1;a=.7;rc=2.
        model=EAM(('X',),((0.,)*101,),((0.,)*31,),(tuple(r*(a*(r-rc)+jump)),),.1,.1,rc,array_backend='numpy')
        return model,a,rc

    def test_pair_outside_original_cutoff_is_retained_for_affine_crossing(self):
        model,a,rc=self.linear_cutoff();r=rc+1e-5
        x=np.array(((0.,0.,0.),(r/sqrt(2),r/sqrt(2),0.)))
        frozen=FrozenShear(model,x,Cell((8.,)*3));h=1e-4;value=frozen.sweep([h],[.001])
        def energy(gamma):
            radius=r*sqrt(1+gamma+gamma*gamma/2)
            return a*(radius-rc) if radius<rc else 0.
        def derivative(gamma):
            radius=r*sqrt(1+gamma+gamma*gamma/2)
            return a*r*r*(1+gamma)/(2*radius) if radius<rc else 0.
        self.assertEqual(value['regular_eV'],0.)
        self.assertEqual(value['cutoff_crossing_pairs']['0.0001'],1)
        self.assertAlmostEqual(value['energy_curvature_eV']['0.0001'],(energy(h)-2*energy(0)+energy(-h))/h**2,delta=1e-5)
        self.assertAlmostEqual(value['virial_curvature_eV']['0.0001'],(derivative(h)-derivative(-h))/(2*h),delta=1e-7)
        self.assertAlmostEqual(value['cutoff_shell_eV']['0.001'],-a*(r/2)**2/.002,delta=1e-9)

    def test_boundary_sign_matches_independent_uniform_radial_ensemble(self):
        a,rc,length=.7,2.,.1;n=20000;step=2*length/n
        r=rc-length+(np.arange(n)+.5)*step
        boundary=cutoff_shell(np.full(n,a),r/2,r,rc,.01)/n
        regular=a*(rc/8-length/16)
        exact=regular-a*rc**2/(8*length)
        def mean_energy(gamma):
            stretch=sqrt(1+gamma+gamma*gamma/2);lower=rc-length;upper=min(rc+length,rc/stretch)
            return a*(stretch*(upper*upper-lower*lower)/2-rc*(upper-lower))/(2*length)
        h=3e-4;finite=(mean_energy(h)-2*mean_energy(0)+mean_energy(-h))/h**2
        self.assertAlmostEqual(finite,exact,delta=2e-6)
        self.assertAlmostEqual(regular+boundary,exact,delta=4e-5)
        self.assertLess(boundary,0.)
        self.assertGreater(abs(regular-exact),3.)

    def test_energy_jump_is_not_silently_treated_as_force_only_boundary(self):
        model,_,_=self.linear_cutoff(.01)
        x=np.array(((0.,0.,0.),(1.,1.,0.)))
        with self.assertRaisesRegex(ValueError,'energy-jump'):
            FrozenShear(model,x,Cell((8.,)*3)).sweep([1e-4],[.001])

    def test_invalid_geometry_and_sweep_are_rejected(self):
        model,_,_=self.linear_cutoff();x=np.array(((0.,0.,0.),(1.,1.,0.)))
        with self.assertRaisesRegex(ValueError,'orthogonal'):FrozenShear(model,x,Cell((8.,)*3,(.1,0.,0.)))
        with self.assertRaisesRegex(ValueError,'half'):FrozenShear(model,x,Cell((4.,)*3))
        frozen=FrozenShear(model,x,Cell((8.,)*3))
        with self.assertRaisesRegex(ValueError,'outside'):frozen.evaluate(.01)
        for width in (0.,-1.,float('nan')):
            with self.assertRaises(ValueError):cutoff_shell(np.ones(2),np.ones(2),np.ones(2),2.,width)

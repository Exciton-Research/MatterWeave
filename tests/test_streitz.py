"""Slater integrals, charge minima, conservative work and oxide workflows."""

from dataclasses import replace
from itertools import product
from math import erfc,exp,fsum,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
import json

from matterweave import (StreitzMintmire,SlaterQEq,State,Cell,Coulomb,evaluate,velocity_verlet,
                         minimize,MinimizationSettings)
from matterweave.streitz import slater_integral,point_density
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


COEFFICIENTS = ((1,0.,10.328655,.968438,.763905),(2,5.484763,14.035715,2.143957,0.))


def model(cls=StreitzMintmire,**options):
    return cls(COEFFICIENTS,cutoff=8.,**options)


def cluster():
    return State([7,19,41,79],[27.,16.,27.,16.],[(5.,5.,5.),(6.9,5.2,5.1),(5.3,7.2,5.7),(7.6,7.3,5.4)],
                 [(0.,.01,0.),(.01,0.,0.),(0.,0.,.01),(-.01,0.,0.)],Cell([26.]*3),types=[1,2,1,2])


class SlaterPhysics(TestCase):
    def test_equal_density_integral_and_nearly_equal_limit(self):
        for zeta in (.1,1.,10.):
            self.assertEqual(slater_integral(zeta,zeta,0.),(5.*zeta/8.,0.))
            self.assertEqual(point_density(zeta,0.),(zeta,0.))
            for gap in (1e-4,1e-8,1e-12,1e-15):
                for r in (0.,1e-10,.1,1.,4.):
                    a,da = slater_integral(zeta,zeta,r)
                    b,db = slater_integral(zeta,zeta*(1.+gap),r)
                    self.assertAlmostEqual(a,b,delta=max(2e-14,abs(a)*gap))
                    self.assertAlmostEqual(da,db,delta=2e-14+abs(da)*(gap*2.+8e-15))
        for a,b,r in ((.968438,2.143957,1e-8),(.968438,2.143957,.1),(1.,1.000000001,1.),(1.,1.,1.)):
            h = 1e-5 if r > .01 else r*.01
            values = [slater_integral(a,b,r+step*h)[0] for step in (-2,-1,1,2)]
            derivative = (values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
            if r > .01:
                self.assertAlmostEqual(slater_integral(a,b,r)[1],derivative,delta=5e-11)
            else:
                self.assertAlmostEqual(slater_integral(a,b,r)[1]/r,-.3958387334651097,places=12)

    def test_independent_equal_exponent_dimer_charge_minimum(self):
        for cls in (StreitzMintmire,SlaterQEq):
            for mode in cls.summations:
                for width in (0.,2.):
                    p = cls(((1,3.,20.,1.,0.),(2,7.,25.,1.,0.)),cutoff=8.,alpha=.2,summation=mode,taper_width=width)
                    for r in (1.5,3.,6.5,7.5,7.9999,8.5):
                        if r < 8.:
                            ci = -exp(-2*r)*(1/r+11/8+3*r/4+r*r/6)
                            cic = -exp(-16)*(1/8+11/8+6+64/6)
                            dcic = exp(-16)*(1/64+2/8+2+7*8/6+64/3)
                            dcpoint = exp(-16)*(2+1/64+2/8)
                            x = max(0.,(r-8.+width)/width) if width else 0.
                            taper = (1-x)**3*(1+3*x+6*x*x)
                            kernel = erfc(.2*r)/r
                            if mode == 'cut':
                                kernel = (kernel+ci)*taper
                            elif mode == 'wolf':
                                correction = ci-cic-(r-8.)*(dcic if cls is StreitzMintmire else dcpoint)
                                kernel += -erfc(1.6)/8.+correction*taper
                            else:
                                correction = ci-cic-(r-8.)*dcic if cls is StreitzMintmire else ci
                                slope = -erfc(1.6)/64.-.4/sqrt(pi)*exp(-1.6**2)/8.
                                kernel += -erfc(1.6)/8.-(r-8.)*slope+correction*taper
                        else:
                            kernel = 0.
                        self_energy = erfc(1.6)/16.+.2/sqrt(pi)
                        denominator = 45.-4*p.coupling*self_energy-2*p.coupling*kernel
                        expected = 4./denominator
                        s = State([7,19],[1.,1.],[(0.,0.,0.),(r,0.,0.)],[(0.,0.,0.)]*2,types=[1,2])
                        result = evaluate(s,[p])
                        self.assertAlmostEqual(result.charges[0],expected,delta=3e-15)
                        self.assertAlmostEqual(result.energy,-8./denominator,delta=3e-14)

    def test_all_cartesian_and_strain_derivatives(self):
        s,h = cluster(),1e-5
        for cls in (StreitzMintmire,SlaterQEq):
            for mode,width in product(cls.summations,(0.,7.)):
                p = model(cls,summation=mode,taper_width=width,total_charge=.3)
                actual = evaluate(s,[p],virial=True)
                for i,a in product(range(4),range(3)):
                    energy = []
                    for sign in (-2,-1,1,2):
                        x = [list(row) for row in s.positions]
                        x[i][a] += sign*h
                        energy.append(evaluate(replace(s,positions=x),[p]).energy)
                    derivative = (energy[0]-8*energy[1]+8*energy[2]-energy[3])/(12*h)
                    self.assertAlmostEqual(-derivative,actual.forces[i][a],delta=4e-9)
                for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                    energy = []
                    for sign in (-2,-1,1,2):
                        x = [list(row) for row in s.positions]
                        for row in x:
                            row[b] += sign*h*row[a]
                        energy.append(evaluate(replace(s,positions=x),[p]).energy)
                    derivative = (energy[0]-8*energy[1]+8*energy[2]-energy[3])/(12*h)
                    self.assertAlmostEqual(-derivative,actual.virial[k],delta=1e-8)
                self.assertAlmostEqual(fsum(actual.charges),.3,places=14)
                self.assertEqual(p.solve(replace(s,charges=actual.charges)).iterations,0)
                self.assertEqual(evaluate(replace(s,charges=actual.charges),[replace(p,equilibrate_charges=False)],virial=True),actual)

    def test_fixed_external_charges_minimization_scaling_and_errors(self):
        s = replace(cluster(),charges=(0.,0.,.3,-.1))
        p = model(particles=(7,19),total_charge=.2)
        result = evaluate(s,[p],virial=True)
        self.assertEqual(result.charges[2:],(.3,-.1))
        self.assertAlmostEqual(fsum(result.charges[:2]),.2,places=15)
        scaled = evaluate(s,[replace(p,energy_scale=2.3)],virial=True)
        self.assertEqual(scaled.charges,result.charges)
        self.assertAlmostEqual(scaled.energy,2.3*result.energy,places=13)
        self.assertLess(minimize(s,[p],MinimizationSettings(maxiter=3)).evaluation.energy,result.energy)
        for options in (dict(coefficients=()),dict(alpha=-1.),dict(taper_width=9.),dict(summation='ewald'),
                        dict(coefficients=((1,0.,1.,1.,0.),)),dict(max_iterations=0)):
            with self.assertRaises(ValueError):
                replace(p,**options)
        with self.assertRaisesRegex(ValueError,'converge'):
            evaluate(cluster(),[model(max_iterations=1)])
        with self.assertRaises(ValueError):
            evaluate(s,[p,Coulomb(8.)])
        with self.assertRaises(ValueError):
            evaluate(s,[replace(p,particles=(7,123))])
        x = list(s.positions)
        x[1] = x[0]
        with self.assertRaisesRegex(ValueError,'overlapping'):
            evaluate(replace(s,positions=x),[p])
        for cls in (StreitzMintmire,SlaterQEq):
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'AlO'
                path.write_text('# coefficients\nAl 0 10.328655 0 .968438 .763905\nO 5.484763 14.035715 0 2.143957 0\n')
                loaded = cls.from_file(path,cutoff=8.)
                self.assertEqual(loaded,model(cls))
                self.assertEqual(potential_from_spec(potential_spec(loaded)),loaded)


@skipUnless(np is not None,'requires arrays extra')
class SlaterArrays(TestCase):
    def test_independent_fourier_integral_quadrature(self):
        nodes,weights = np.polynomial.legendre.leggauss(500)
        t = (nodes+1.)/2.
        k,w = t/(1.-t),weights/2./(1.-t)**2
        for a,b in ((1.,1.),(.968438,2.143957),(1.,1.+1e-12),(.1,3.)):
            density = (4*a*a/(k*k+4*a*a))**2*(4*b*b/(k*k+4*b*b))**2
            for r in (0.,1e-8,.001,.5,2.,4.):
                expected = 2./pi*np.sum(w*density*np.sinc(k*r/pi))
                self.assertAlmostEqual(slater_integral(a,b,r)[0],expected,delta=5e-10)

    def test_scalar_array_all_ensembles_and_exact_checkpoint(self):
        from matterweave import NoseHoover
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.npt import IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT
        s = cluster()
        controls = [{},dict(nvt=NoseHoover(.1,.3))]+[dict(npt=cls(.1,.00002,.3,2.)) for cls in
                   (IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT)]
        for p in (model(summation='wolf'),model(taper_width=2.),model(SlaterQEq),model(SlaterQEq,summation='dsf',taper_width=2.)):
            for bath in controls:
                frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,
                    potentials=[p],dt=1e-4,steps=5,pressure=True,**bath))
                if not bath:
                    for (current,result),frame in zip(velocity_verlet(s,[p],1e-4,5,virial=True),frames):
                        np.testing.assert_allclose(current.positions,frame.positions,rtol=0.,atol=2e-15)
                        np.testing.assert_allclose(result.forces,frame.forces,rtol=0.,atol=5e-13)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=3,pressure=True),frames[2:]):
                        for name in ('positions','velocities','forces','charges','npt_rates'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_file_protocol_restart_after_deletion(self):
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = cluster()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            field,source,checkpoint = root/'AlO',root/'run.json',root/'restart.npz'
            field.write_text('Al 0 10.328655 0 .968438 .763905\nO 5.484763 14.035715 0 2.143957 0\n')
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,box=s.cell.lengths,potentials=[dict(style='streitz',file='AlO',summation='dsf',cutoff=8.)],dt=1e-4,
                stages=[dict(name='heat',steps=3,nvt=dict(temperature=.1,tdamp=.3)),dict(name='free',steps=3)])))
            frames = list(run_protocol(read_run(source)))
            save_checkpoint(checkpoint,frames[2])
            field.unlink()
            source.unlink()
            for a,b in zip(restart(checkpoint,steps=None),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.charges,b.charges)
                np.testing.assert_array_equal(a.forces,b.forces)

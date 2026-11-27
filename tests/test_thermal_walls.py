"""Thermal scattering kernels, analytic moments, identity streams and restart."""

from dataclasses import replace
from itertools import product
import json
from math import fsum,log,pi,sqrt
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ThermalWalls,ReflectingWalls,State,Cell,evaluate
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def kernel(method,face='zlo'):
    axis = 'xyz'.index(face[0])
    wallvel = tuple(0. if i == axis else (.2 if i == (axis+1)%3 else -.1) for i in range(3))
    return ThermalWalls(((face,1.),),temperature=1.4,seed=1819,method=method,velocity=wallvel,
                        accommodation=(.2,.6,.8) if method == 'cll' else .35 if method == 'maxwell' else 1.)


class ThermalScattering(TestCase):
    def test_conditional_moments_and_maxwell_fraction(self):
        count = 10000
        for method,face in product(('diffusive','maxwell','cll'),('xhi','ylo','zlo')):
            p = kernel(method,face)
            axis = 'xyz'.index(face[0])
            sign = 1. if face.endswith('lo') else -1.
            incident = tuple(-sign*1.2 if i == axis else .4+.1*i for i in range(3))
            samples = [p.sample_velocity(incident,2.,face,i,5) for i in range(count)]
            self.assertTrue(all(row[axis]*sign > 0. for row in samples))
            theta = .7
            for i in range(3):
                if i == axis:
                    a = p.accommodation[i] if method == 'cll' else p.accommodation
                    mean = (1.-a)*incident[i]**2+2*a*theta
                    if method == 'cll':
                        retained = (1.-a)*incident[i]**2
                        variance = 4*a*theta*(retained+a*theta)
                    else:
                        variance = (1.-a)*incident[i]**4+a*8*theta**2-mean**2
                    observed = fsum(row[i]**2 for row in samples)/count
                    self.assertAlmostEqual(observed,mean,delta=8*sqrt(variance/count))
                else:
                    a = p.accommodation[i] if method == 'cll' else p.accommodation
                    mean = (1.-a)*incident[i]+a*p.velocity[i]
                    variance = a*(2.-a)*theta if method == 'cll' else a*theta+a*(1.-a)*(incident[i]-p.velocity[i])**2
                    observed = fsum(row[i] for row in samples)/count
                    self.assertAlmostEqual(observed,mean,delta=8*sqrt(variance/count))
                    observed_variance = fsum((row[i]-observed)**2 for row in samples)/count
                    self.assertAlmostEqual(observed_variance,variance,delta=.12*variance)
            if method == 'maxwell':
                fraction = sum(row[axis] != -incident[axis] for row in samples)/count
                self.assertAlmostEqual(fraction,.35,delta=8*sqrt(.35*.65/count))
                self.assertTrue(all(all(row[i] == incident[i] for i in range(3) if i != axis)
                                    for row in samples if row[axis] == -incident[axis]))

    def test_cll_stationary_flux_and_mass_scaling(self):
        p = kernel('cll')
        random = Random(8273)
        theta,count = .7,10000
        outgoing = []
        for i in range(count):
            incoming = (p.velocity[0]+sqrt(theta)*random.gauss(0.,1.),
                        p.velocity[1]+sqrt(theta)*random.gauss(0.,1.),
                        -sqrt(-2*theta*log(1-random.random())))
            outgoing.append(p.sample_velocity(incoming,2.,'zlo',i,9))
        for i in (0,1):
            self.assertAlmostEqual(fsum(v[i] for v in outgoing)/count,p.velocity[i],delta=.06)
            self.assertAlmostEqual(fsum((v[i]-p.velocity[i])**2 for v in outgoing)/count,theta,delta=.06)
        self.assertAlmostEqual(fsum(v[2]**2 for v in outgoing)/count,2*theta,delta=.1)
        self.assertEqual(p.sample_velocity((.3,.4,-1.),2.,'zlo',19,7),
                         replace(p,temperature=2.8).sample_velocity((.3,.4,-1.),4.,'zlo',19,7))

    def test_zero_temperature_accommodation_and_collision_backtracking(self):
        for method in ('maxwell','cll'):
            p = ThermalWalls((('zlo',1.),),method=method,accommodation=0.,seed=31)
            self.assertEqual(p.sample_velocity((.3,.4,-.2),1.,'zlo',7,12),(.3,.4,.2))
        p = replace(kernel('diffusive'),temperature=0.)
        self.assertEqual(p.sample_velocity((.3,.4,-.2),2.,'zlo',7,12),(*p.velocity[:2],0.))
        p = replace(kernel('cll'),temperature=0.)
        actual = p.sample_velocity((.3,.4,-.2),2.,'zlo',7,12)
        for i in (0,1):
            a = p.accommodation[i]
            self.assertAlmostEqual(actual[i],(1.-a)*(.3,.4)[i]+a*p.velocity[i])
        self.assertAlmostEqual(actual[2],sqrt(1.-p.accommodation[2])*.2)
        retro = ThermalWalls((('zlo',1.),),method='cll',temperature=.4,accommodation=(2.,2.,0.))
        self.assertEqual(retro.sample_velocity((.3,.4,-.2),2.,'zlo',7,12),(-.3,-.4,.2))
        p = kernel('diffusive')
        s = State((7,),(2.,),((2.003,3.004,.999),),((.3,.4,-.2),),step=12)
        result = p.reflect(s)
        elapsed = (.999-1.)/-.2
        self.assertEqual(result.velocities[0],p.sample_velocity(s.velocities[0],2.,'zlo',7,12))
        for i in range(3):
            hit = result.positions[0][i]-result.velocities[0][i]*elapsed
            self.assertAlmostEqual(hit,1. if i == 2 else s.positions[0][i]-s.velocities[0][i]*elapsed,places=14)

    def test_identity_streams_selection_spec_and_invalid_inputs(self):
        p = kernel('cll')
        s = State((7,19),(1.,2.),((2.,3.,.99),(3.,2.,.98)),((.1,.2,-.3),(.3,.2,-.4)),step=8)
        result = p.reflect(s)
        reordered = replace(s,ids=tuple(reversed(s.ids)),masses=tuple(reversed(s.masses)),
            positions=tuple(reversed(s.positions)),velocities=tuple(reversed(s.velocities)))
        other = p.reflect(reordered)
        self.assertEqual(result.velocities,tuple(reversed(other.velocities)))
        self.assertEqual(result.positions,tuple(reversed(other.positions)))
        selected = replace(p,particles=(7,)).reflect(s)
        self.assertEqual(selected.velocities[0],result.velocities[0])
        self.assertEqual(selected.velocities[1],s.velocities[1])
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        self.assertEqual(evaluate(s,[p],virial=True).virial,(0.,)*6)
        for options in (dict(seed=0),dict(temperature=-1.),dict(method='bad'),dict(mode='fold'),
                        dict(velocity=(0.,0.,.1)),dict(method='maxwell',accommodation=1.1),
                        dict(method='cll',accommodation=(.2,.3,-.1))):
            with self.assertRaises(ValueError):
                ThermalWalls(**options)
        with self.assertRaisesRegex(ValueError,'backtracking'):
            p.reflect(replace(s,velocities=((.1,.2,0.),(.3,.2,-.4))))


@skipUnless(np is not None,'requires arrays extra')
class ThermalWallRuns(TestCase):
    def test_scalar_array_and_exact_ensembles_for_all_bodies(self):
        from matterweave import NoseHoover,AxisNPT,velocity_verlet
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        cell = Cell((8.,)*3,periodic=(True,True,False))
        x,v = [(2.,2.,1.00001),(3.,3.,1.00002)],[(.1,.2,-.4),(-.1,.2,-.5)]
        for method in ('diffusive','maxwell','cll'):
            p = ThermalWalls((('zlo',1.),),temperature=.4,seed=938,method=method,
                             accommodation=1. if method == 'diffusive' else .5)
            for finite,bath in product(({},dict(radii=[.2,.3],angular_velocities=np.ones((2,3))*.1),
                                        dict(semiaxes=[(.2,.3,.4)]*2,angular_momenta=np.ones((2,3))*.01)),
                                       ({},dict(nvt=NoseHoover(.2,.2)),dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy')))):
                frames = list(periodic_md(x,v,cell,potentials=[p],dt=.0001,steps=6,pressure=True,**finite,**bath))
                if not finite and not bath:
                    s = State(range(2),(1.,1.),x,v,cell)
                    for (state,result),f in zip(velocity_verlet(s,[p],.0001,6,virial=True),frames):
                        np.testing.assert_allclose(state.positions,f.positions,rtol=0.,atol=1e-15)
                        np.testing.assert_array_equal(state.velocities,f.velocities)
                with TemporaryDirectory() as tmp:
                    path = Path(tmp)/'restart.npz'
                    save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for name in ('positions','velocities','forces','npt_rates','angular_momenta','angular_velocities'):
                            if getattr(a,name) is not None:
                                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))

    def test_run_protocol_restarts_before_a_future_random_collision(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        p = ThermalWalls((('zlo',1.),),temperature=.4,seed=938,method='cll',accommodation=(.3,.7,.8))
        data = dict(version=1,positions=[(2.,2.,1.00018)],velocities=[(.1,.2,-.4)],box=[8.]*3,
            periodic=[True,True,False],potentials=[potential_spec(p)],dt=.0001,
            stages=[dict(name='approach',steps=3),dict(name='scatter',steps=5)])
        with TemporaryDirectory() as tmp:
            source,checkpoint = Path(tmp)/'run.json',Path(tmp)/'restart.npz'
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            self.assertLess(frames[3].velocities[0,2],0.)
            self.assertGreater(frames[-1].velocities[0,2],0.)
            save_checkpoint(checkpoint,frames[2])
            source.unlink()
            for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.velocities,b.velocities)

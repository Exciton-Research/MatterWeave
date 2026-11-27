"""JKR branch inversion, tensile history, work derivatives and bridge restart."""

from dataclasses import replace
import json
from math import pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import JKRContact,JKRPlane,State,Cell,evaluate
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


def model():
    return JKRContact(young_modulus=1000.,poisson_ratio=.25,surface_energy=.2,tangential_stiffness=0.)


def spheres(overlap):
    return State((0,1),(1.,2.),((2.,2.,2.),(3.-overlap,2.,2.)),((0.,)*3,)*2,radii=(.4,.6))


class JKRLaw(TestCase):
    def test_implicit_radius_and_source_pull_off(self):
        p = model()
        R,E,gamma = .24,p._effective_modulus,p.surface_energy
        gap = (3.*pi*pi/16.)**(1./3)*(R*gamma*gamma/(E*E))**(1./3)
        self.assertAlmostEqual(p._contact_extension(R),gap,places=15)
        gap = p._contact_extension(R)
        for overlap in (-gap,-.9*gap,0.,.001,.01,.1,10.):
            a = p.contact_radius(overlap,R)
            recovered = a*a/R-2.*sqrt(pi*gamma*a/E)
            self.assertAlmostEqual(recovered,overlap,delta=2e-14*max(.01,abs(overlap)))
        # Pull-off follows the source's maximum-tensile-force threshold.
        a,force,energy,critical,damping = p._normal_response(-p._contact_extension(R),R,1.,0.)
        self.assertAlmostEqual(force,-3.*pi*gamma*R,places=13)
        self.assertAlmostEqual(critical,3.*pi*gamma*R,places=13)
        with self.assertRaisesRegex(ValueError,'pull-off'):
            p.contact_radius(-1.01*gap,R)
        # Scaling every length by c multiplies a and overlap by c when
        # gamma/E also scales by c.
        scaled = replace(p,surface_energy=.2*1e-6)
        self.assertAlmostEqual(scaled.contact_radius(.01*1e-6,R*1e-6)/1e-6,
                               p.contact_radius(.01,R),places=13)

    def test_formation_retention_detachment_and_recontact(self):
        p = model()
        gap = p._contact_extension(.24)
        fresh = spheres(-.5*gap)
        self.assertEqual(evaluate(fresh,[p]).forces,((0.,)*3,)*2)
        r = evaluate(spheres(.001),[p])
        self.assertEqual(len(r.contact_history),1)
        retained = replace(fresh,contact_history=r.contact_history)
        bridge = evaluate(retained,[p])
        self.assertLess(bridge.forces[1][0],0.)
        detached = evaluate(replace(spheres(-1.01*gap),contact_history=r.contact_history),[p])
        self.assertEqual(detached.contact_history,())
        self.assertEqual(detached.forces,((0.,)*3,)*2)
        again = evaluate(replace(fresh,contact_history=detached.contact_history),[p])
        self.assertEqual(again.forces,((0.,)*3,)*2)
        self.assertTrue(evaluate(spheres(.001),[p]).contact_history)
        # An empty spring vector still represents a retained tensile contact.
        zero = ((0,0,1)+(0.,)*7,)
        self.assertLess(evaluate(replace(fresh,contact_history=zero),[p]).forces[1][0],0.)

    def test_active_branch_energy_gradient_and_equilibrium(self):
        p = model()
        gap = p._contact_extension(.24)
        for overlap in (-.8*gap,0.,.02):
            s = replace(spheres(overlap),contact_history=((0,0,1)+(0.,)*7,))
            r = evaluate(s,[p],virial=True)
            h = 1e-6
            left = replace(s,positions=(s.positions[0],(s.positions[1][0]-h,2.,2.)))
            right = replace(s,positions=(s.positions[0],(s.positions[1][0]+h,2.,2.)))
            derivative = (evaluate(right,[p]).energy-evaluate(left,[p]).energy)/(2*h)
            self.assertAlmostEqual(r.forces[1][0],-derivative,delta=2e-8)
            self.assertAlmostEqual(r.virial[0],(1.-overlap)*r.forces[1][0],places=13)
        a = (9.*pi*p.surface_energy*.24**2/p._effective_modulus)**(1./3)
        overlap = a*a/.24-2.*sqrt(pi*p.surface_energy*a/p._effective_modulus)
        self.assertAlmostEqual(evaluate(spheres(overlap),[p]).forces[1][0],0.,places=12)

    def test_plane_selection_memory_and_validation(self):
        p = JKRPlane(young_modulus=1000.,poisson_ratio=.25,surface_energy=.2,particles=(19,))
        s = State((7,19),(1.,2.),((2.,2.,.499),(3.,2.,.499)),((0.,)*3,)*2,
                  Cell((8.,)*3,periodic=(True,True,False)),radii=(.5,.5))
        r = evaluate(s,[p],virial=True)
        self.assertEqual(r.forces[0],(0.,)*3)
        self.assertEqual(r.virial,(0.,)*6)
        self.assertEqual(r.contact_history[0][:3],(0,19,19))
        gap = p._contact_extension(.5)
        s = replace(s,positions=(s.positions[0],(3.,2.,.5+.5*gap)),contact_history=r.contact_history)
        self.assertLess(evaluate(s,[p]).forces[1][2],0.)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for params in (dict(surface_energy=0.),dict(surface_energy=-1.),dict(limit_damping=True),
                       dict(damping='coeff_restitution',normal_damping=.5)):
            with self.assertRaises(ValueError):
                JKRContact(**params)


@skipUnless(np is not None,'requires arrays extra')
class JKRContinuations(TestCase):
    def test_restart_from_a_tensile_bridge_through_future_pull_off(self):
        from matterweave import NoseHoover,AxisNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        p = model()
        s = replace(spheres(.002),cell=Cell((8.,)*3),velocities=((- .1,0.,0.),(.1,0.,0.)))
        for bath in ({},dict(nvt=NoseHoover(.01,2.)),dict(npt=AxisNPT(.01,.001,2.,10.,axes=('y','z'),couple='yz'))):
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,
                potentials=[p],dt=.0005,steps=100,pressure=True,**bath))
            self.assertGreater(frames[50].positions[1,0]-frames[50].positions[0,0],1.)
            self.assertTrue(frames[50].contact_history)
            self.assertFalse(frames[-1].contact_history)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'bridge.npz'
                save_checkpoint(path,frames[50])
                for a,b in zip(restart(path,steps=50,pressure=True),frames[50:]):
                    for key in ('positions','velocities','forces','angular_velocities','torques'):
                        np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.contact_history,b.contact_history)

    def test_protocol_retains_a_zero_spring_bridge_without_input(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        p,s = model(),spheres(.002)
        data = dict(version=1,positions=s.positions,velocities=[[-.1,0.,0.],[.1,0.,0.]],masses=s.masses,
            box=[8.]*3,radii=s.radii,potentials=[potential_spec(p)],dt=.0005,
            stages=[dict(name='separate',steps=40),dict(name='pull-off',steps=60)])
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'bridge.npz'
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            self.assertTrue(frames[50].contact_history)
            self.assertFalse(frames[-1].contact_history)
            save_checkpoint(path,frames[50])
            source.unlink()
            for a,b in zip(restart(path,steps=None,pressure=True),frames[50:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                self.assertEqual(a.contact_history,b.contact_history)

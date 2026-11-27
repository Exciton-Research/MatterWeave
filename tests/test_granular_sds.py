"""Rotational contact laws, angular momentum, memory ownership and restart."""

from dataclasses import replace
import json
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import GranularContact,GranularPlane,GranularSDS,GranularSDSPlane,State,Cell,evaluate,velocity_verlet
from matterweave.granular import _cross
from matterweave.granular_sds import _spring
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


def pair():
    return State((7,19),(1.,2.),((2.,2.,2.),(2.9,2.,2.)),((0.,)*3,)*2,
        radii=(.5,.5),angular_velocities=((1.,2.,3.),(0.,)*3))


class ModularContact(TestCase):
    def test_analytic_rolling_twisting_and_spring_energy(self):
        s = pair()
        p = GranularSDS(normal_stiffness=100.,tangential_stiffness=0.,friction=0.,
                       rolling=(20.,.4,10.),twisting=(3.,.2,10.))
        result = evaluate(s,[p],contact_dt=.01,virial=True)
        # n=-x, R_eff=.25: rolling torque=-R_eff^2*(k*dt+gamma)*omega_perp.
        expected = (-(3.*.01+.2),-.25**2*(20.*.01+.4)*2.,-.25**2*(20.*.01+.4)*3.)
        for value,want in zip(result.torques[0],expected):
            self.assertAlmostEqual(value,want,places=14)
        self.assertEqual(result.torques[1],tuple(-v for v in result.torques[0]))
        self.assertAlmostEqual(result.energy,.5*100.*.1**2+.5*20.*(.01*.25)**2*(2.**2+3.**2)+.5*3.*.01**2)
        self.assertEqual(result.contact_history[0][:3],(0,7,19))
        self.assertEqual(len(result.contact_history[0]),10)
        self.assertLess(sum(t*w for t,w in zip(result.torques[0],s.angular_velocities[0])),0.)

    def test_friction_caps_zero_stiffness_and_marshall(self):
        s = pair()
        for stiffness in (0.,10.):
            p = GranularSDS(normal_stiffness=100.,rolling=(stiffness,2.,.01),twisting=(stiffness,2.,.02))
            r = evaluate(s,[p],contact_dt=.1)
            rolling = sqrt(sum(v*v for v in r.torques[0][1:]))
            self.assertAlmostEqual(rolling,.25*.01*10.)
            self.assertAlmostEqual(abs(r.torques[0][0]),.02*10.)
        p = GranularSDS(normal_stiffness=100.,normal_damping=2.,tangential_damping=.5,
                       tangential_stiffness=30.,friction=10.,twisting='marshall')
        r = evaluate(s,[p],contact_dt=.001)
        a2 = .1*.25
        k,damping = .5*30.*a2,.5*(.5*2.*(2./3))*a2
        self.assertAlmostEqual(r.torques[0][0],-(k*.001+damping))

    def test_frame_rotation_pair_order_and_total_angular_momentum(self):
        p = GranularSDS(normal_stiffness=100.,tangential_stiffness=20.,friction=10.,
                       rolling=(10.,.2,10.),twisting=(10.,.2,10.))
        s = replace(pair(),velocities=((.1,.2,.3),(-.2,.1,-.1)))
        r = evaluate(s,[p],contact_dt=.001)
        s = replace(s,contact_history=r.contact_history)
        reverse = replace(s,ids=tuple(reversed(s.ids)),positions=tuple(reversed(s.positions)),
            velocities=tuple(reversed(s.velocities)),masses=tuple(reversed(s.masses)),
            angular_velocities=tuple(reversed(s.angular_velocities)))
        a,b = evaluate(s,[p],contact_dt=.001),evaluate(reverse,[p],contact_dt=.001)
        self.assertEqual(a.forces,tuple(reversed(b.forces)))
        self.assertEqual(a.torques,tuple(reversed(b.torques)))
        self.assertEqual(a.contact_history,b.contact_history)
        orbital = [_cross(x,f) for x,f in zip(s.positions,a.forces)]
        for i in range(3):
            self.assertAlmostEqual(sum(t[i]+l[i] for t,l in zip(a.torques,orbital)),0.,places=13)
        # A rigid Cartesian rotation transports both vector springs and torque;
        # the scalar twist remains unchanged.
        rotate = lambda v:(v[1],v[2],v[0])
        memory = tuple(row[:3]+rotate(row[3:6])+rotate(row[6:9])+(row[9],) for row in s.contact_history)
        rotated = replace(s,positions=tuple(map(rotate,s.positions)),velocities=tuple(map(rotate,s.velocities)),
            angular_velocities=tuple(map(rotate,s.angular_velocities)),contact_history=memory)
        c = evaluate(rotated,[p],contact_dt=.001)
        for one,two in zip(c.torques,map(rotate,a.torques)):
            for value,want in zip(one,two):
                self.assertAlmostEqual(value,want,places=14)
        # Changing the contact normal projects and rescales the remembered
        # rolling displacement before advancing it; it preserves its length.
        force,history,energy = _spring((0.,1.,0.),(0.,)*3,(.3,.4,0.),.01,2.,0.,100.)
        self.assertEqual(history,(.5,0.,0.))
        self.assertEqual(force,(-1.,0.,0.))
        self.assertEqual(energy,.25)

    def test_wall_memory_clear_model_ownership_and_json(self):
        wall = GranularSDSPlane(rolling=(10.,.2,.3),twisting=(10.,.2,.3),particles=(7,))
        s = replace(pair(),positions=((2.,2.,.49),(2.,2.,.49)),cell=Cell((8.,)*3,periodic=(True,True,False)))
        r = evaluate(s,[wall],contact_dt=.001,virial=True)
        self.assertEqual(r.forces[1],(0.,)*3)
        self.assertEqual(r.virial,(0.,)*6)
        self.assertEqual(r.contact_history[0][:3],(0,7,7))
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(wall)))),wall)
        remembered = replace(s,contact_history=r.contact_history)
        with self.assertRaisesRegex(ValueError,'original model'):
            evaluate(remembered,[GranularSDS()])
        with self.assertRaisesRegex(ValueError,'spring memory'):
            evaluate(remembered,[GranularPlane(history=True)])
        cleared = evaluate(replace(remembered,positions=((2.,2.,1.),(2.,2.,1.))),[wall],contact_dt=.001)
        self.assertEqual(cleared.contact_history,())
        for options in (dict(rolling=(1.,2.)),dict(rolling=(1.,-1.,.1)),dict(twisting='bad'),
                        dict(damping='bad'),dict(tangential='bad'),dict(lever_arm='overlap')):
            with self.assertRaises((ValueError,TypeError)):
                GranularSDS(**options)


@skipUnless(np is not None,'requires arrays extra')
class ModularContactRuns(TestCase):
    def test_ensembles_exact_restart_and_legacy_memory(self):
        from matterweave import NoseHoover,IsotropicNPT,AnisotropicNPT,TriclinicNPT,StressNPT,AxisNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s = replace(pair(),cell=Cell((8.,)*3))
        p = GranularSDS(normal_stiffness=100.,rolling=(10.,.2,.3),twisting='marshall',friction=.3)
        baths = ({},dict(nvt=NoseHoover(.2,.2)),dict(thermostat=Langevin(.2,.2,91,omega=True)),
            dict(npt=IsotropicNPT(.2,.001,.2,1.)),dict(npt=AnisotropicNPT(.2,.001,.2,1.)),
            dict(npt=TriclinicNPT(.2,.001,.2,1.)),dict(npt=StressNPT(.2,.001,.2,1.)),
            dict(npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy')))
        for bath in baths:
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,
                angular_velocities=s.angular_velocities,potentials=[p],steps=6,dt=.0001,pressure=True,**bath))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','torques','angular_velocities','npt_rates'):
                        if getattr(a,name) is not None:
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.contact_history,b.contact_history)
        # Old three-spring records and new seven-spring records coexist.
        mixed = list(velocity_verlet(s,[GranularContact(history=True),p],.0001,2))[-1][0]
        self.assertEqual({len(row) for row in mixed.contact_history},{6,10})
        frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,
            angular_velocities=s.angular_velocities,potentials=[GranularContact(history=True),p],
            steps=4,dt=.0001,pressure=True))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'mixed.npz'
            save_checkpoint(path,frames[2])
            for a,b in zip(restart(path,steps=2,pressure=True),frames[2:]):
                self.assertEqual(a.contact_history,b.contact_history)
                np.testing.assert_array_equal(a.angular_velocities,b.angular_velocities)

    def test_run_protocol_with_embedded_rotational_history(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s = replace(pair(),cell=Cell((8.,)*3))
        p = GranularSDS(rolling=(10.,.2,.3),twisting='marshall')
        data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,
            radii=s.radii,angular_velocities=s.angular_velocities,potentials=[potential_spec(p)],dt=.0001,
            stages=[dict(name='nve',steps=3),dict(name='nvt',steps=4,nvt=dict(temperature=.2,tdamp=.2))])
        with TemporaryDirectory() as tmp:
            source,path = Path(tmp)/'run.json',Path(tmp)/'restart.npz'
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source),pressure=True))
            save_checkpoint(path,frames[2])
            source.unlink()
            for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.angular_velocities,b.angular_velocities)
                self.assertEqual(a.contact_history,b.contact_history)

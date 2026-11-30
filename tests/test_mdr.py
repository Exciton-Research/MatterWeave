"""Independent MDR limits, nonlocal memory, dynamic inertia and continuation."""

from dataclasses import replace
import json
from math import acos,exp,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,MDRContact,GranularContact,evaluate,velocity_verlet
from matterweave.mdr import _nonadhesive,_adhesion,_partition
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np=None


def pair():
    return State((0,1),(1.,2.),((2.,2.,2.),(3.001,2.,2.)),((.5,.15,.03),(-.25,-.1,0.)),
        Cell((8.,)*3),radii=(.4,.6),angular_velocities=((.1,.2,.3),(-.2,.1,-.3)))


def model(**kwargs):
    return MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,tangential_stiffness=50.,
        tangential_damping=.5,friction=.4,rolling=(.1,.02,.1),twisting=(.1,.02,.1),**kwargs)


class MDRTests(TestCase):
    def test_independent_ellipse_and_hertz_limit(self):
        # An isolated rigid plane has one elliptical indenter and a documented
        # large-overlap wall multiplier; no contact history is needed elastically.
        m=MDRContact(young=1000.,yield_stress=1e8,walls=(('z',0.,'lower',None,(0.,)*3),))
        for delta in (.001,.02,.12):
            s=State((9,),(1.,),((2.,2.,.5-delta),),((0.,)*3,),radii=(.5,))
            a,b,t=2.,1.,delta/2.
            exact=.25*m.modulus*a*b*(acos(1-2*t)-(2-4*t)*sqrt(t-t*t))
            exact*=1+exp(10.7*delta/.5-10.)
            result=evaluate(s,(m,),virial=True)
            self.assertAlmostEqual(result.forces[0][2],exact,delta=2e-11)
            self.assertEqual(result.energy,0.)
            self.assertEqual(result.virial,(0.,)*6)
        for delta in (1e-9,1e-14,1e-24):
            hertz=4./3.*m.modulus*sqrt(.5)*delta**1.5
            self.assertAlmostEqual(_nonadhesive(delta,2.,1.,m.modulus)/hertz,1.,delta=2e-9)
        parts=_partition(.1,.1,.4,.6,0.,0.)
        self.assertAlmostEqual(parts[0],.1*(2*.6-.1)/(2*(.4+.6-.1)),delta=2e-17)
        self.assertAlmostEqual(sum(parts),.1,delta=2e-17)

    def test_adhesive_stable_root_and_detachment(self):
        # Prescribe the exact equilibrium radius through delta=g(a)-sqrt(c*a).
        A,B,E,gamma,a=2.,1.,1000.,.2,.25
        height=A*.5-A/B*sqrt(B*B*.25-a*a)
        delta=height-sqrt(2*pi*a*gamma/E)
        force,radius,shrinking=_adhesion(delta,A,B,E,gamma,.3)
        self.assertTrue(shrinking)
        self.assertAlmostEqual(radius,a,delta=2e-15)
        expected=_nonadhesive(height,A,B,E)+2*E*(delta-height)*a
        self.assertAlmostEqual(force,expected,delta=3e-13)
        self.assertEqual(_adhesion(-1.,A,B,E,gamma,.3),(0.,0.,True))
        force,radius,shrinking=_adhesion(height,A,B,E,gamma,a)
        self.assertFalse(shrinking)
        self.assertEqual(radius,a)

    def test_dynamic_radius_spin_and_particle_memory(self):
        m=model();s=pair()
        frames=list(velocity_verlet(s,(m,),.0001,100,virial=True))
        self.assertGreater(frames[-1][0].radii[0],s.radii[0])
        self.assertNotEqual(frames[-1][0].moments_of_inertia,s.moments_of_inertia)
        previous,result=frames[-2];current,force=frames[-1]
        for i in range(2):
            for a in range(3):
                expected=((previous.angular_velocities[i][a]+.00005*result.torques[i][a]/previous.moments_of_inertia[i])+
                    .00005*force.torques[i][a]/current.moments_of_inertia[i])
                self.assertEqual(current.angular_velocities[i][a],expected)
        properties=m.particle_properties(current)
        self.assertEqual(properties[0]['Ro'],.4)
        self.assertGreater(properties[0]['Acon1'],0.)
        self.assertLess(properties[0]['eps_bar'],0.)
        # Measuring an existing state does not accumulate plastic volume twice.
        measured=evaluate(current,(m,),virial=True)
        self.assertEqual(m.particle_properties(replace(current,contact_history=measured.contact_history)),properties)
        self.assertEqual(measured.updated_radii,current.radii)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(m)))),m)

    def test_screening_bulk_and_secondary_contact(self):
        m=MDRContact(young=1000.,yield_stress=1e6)
        s=State((2,8,19),(1.,)*3,((2.,2.,2.),(2.45,2.,2.),(2.9,2.,2.)),((0.,)*3,)*3,radii=(.5,)*3)
        result=evaluate(s,(m,),contact_dt=.001)
        outer=next(r for r in result.contact_history if r[1:3]==(2,19))
        self.assertAlmostEqual(outer[3+7+22],1./(1.+exp(-25.)),delta=2e-16)
        for v in result.forces[1]:self.assertAlmostEqual(v,0.,delta=3e-13)
        winding=replace(s,positions=((.2,2.,2.),(1.2,2.,2.),(2.2,2.,2.)),
            cell=Cell((3.,8.,8.)),radii=(.6,)*3)
        periodic=evaluate(winding,(m,),contact_dt=.001)
        self.assertEqual([r[3+7+22] for r in periodic.contact_history if r[1]!=r[2]],[0.]*3)
        # Free-surface growth closes an initially open transverse gap.
        wall=(('z',0.,'lower',None,(0.,)*3),)
        soft=MDRContact(young=1000.,yield_stress=2.,walls=wall)
        s=State((0,1),(1.,)*2,((2.,2.,.51),(3.001,2.,.51)),((0.,0.,-.8),)*2,
            Cell((8.,)*3,periodic=(True,True,False)),radii=(.5,)*2)
        states=list(velocity_verlet(s,(soft,),.0002,400))
        self.assertTrue(any(r[1:3]==(0,1) for r in states[-1][0].contact_history))
        self.assertGreater(min(states[-1][0].radii),.5005)
        confined=replace(soft,bulk_trigger=1.)
        states=list(velocity_verlet(s,(confined,),.0002,200))
        self.assertTrue(any(row[3+18+7+6]>0. for row in states[-1][0].contact_history if row[1]==row[2]))
        state,force=states[-1]
        measured=evaluate(state,(confined,))
        for a,b in zip(measured.forces,force.forces):
            for v,w in zip(a,b):self.assertAlmostEqual(v,w,delta=2e-13)

    def test_permutations_validation_and_memory_format(self):
        m=model();s,r=list(velocity_verlet(pair(),(m,),.0001,90))[-1]
        reverse=lambda values:tuple(reversed(values))
        alternate=replace(s,ids=reverse(s.ids),masses=reverse(s.masses),positions=reverse(s.positions),
            velocities=reverse(s.velocities),radii=reverse(s.radii),angular_velocities=reverse(s.angular_velocities))
        a=evaluate(s,(m,),contact_dt=.0001);b=evaluate(alternate,(m,),contact_dt=.0001)
        for row,other in zip(a.forces,reverse(b.forces)):
            for v,w in zip(row,other):self.assertAlmostEqual(v,w,delta=2e-13)
        self.assertEqual(a.contact_history,b.contact_history)
        for kwargs in (dict(young=0.),dict(poisson=.5),dict(yield_stress=0.),dict(surface_energy=-1.),
                       dict(bulk_trigger=1.1),dict(damping_type=True),dict(damping_type=3),dict(tangential='none'),
                       dict(walls=(('z',0.,'lower',0.,(0.,0.,1.)),))):
            with self.assertRaises(ValueError):MDRContact(**kwargs)
        with self.assertRaises(ValueError):evaluate(replace(pair(),radii=None,angular_velocities=None),(m,))
        with self.assertRaisesRegex(ValueError,'homogeneous'):evaluate(pair(),(m,GranularContact()))
        with self.assertRaisesRegex(ValueError,'original contact model'):
            evaluate(s,(replace(m,walls=(('z',0.,'lower',None,(0.,)*3),)),))
        with self.assertRaises(ValueError):replace(s,contact_history=(s.contact_history[0][:-1]+(0.,),))
        row=list(next(row for row in s.contact_history if row[1]==row[2]));row[3]=-1.
        corrupted=replace(s,contact_history=tuple(tuple(row) if r[:3]==tuple(row[:3]) else r for r in s.contact_history))
        with self.assertRaisesRegex(ValueError,'particle memory'):evaluate(corrupted,(m,))

    @skipUnless(np is not None,'requires arrays extra')
    def test_exact_restart_all_baths_and_dynamic_frames(self):
        from matterweave import NoseHoover,AxisNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=pair();m=model(surface_energy=.01)
        with TemporaryDirectory() as tmp:
            for controls in ({},{'nvt':NoseHoover(.1,.3)},
                    {'thermostat':Langevin(.1,.3,77,omega=True)},
                    {'npt':AxisNPT(.1,.001,.3,1.)}):
                with self.subTest(controls=controls):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,
                        angular_velocities=s.angular_velocities,potentials=(m,),dt=.0001,steps=100,pressure=True,**controls))
                    self.assertGreater(frames[-1].radii[0],frames[0].radii[0])
                    for mid in (14,65):
                        path=Path(tmp)/'restart.npz';save_checkpoint(path,frames[mid])
                        actual=list(restart(path,steps=100-mid,pressure=True))
                        self.assertEqual(len(actual),len(frames)-mid)
                        for a,b in zip(actual,frames[mid:]):
                            for name in ('positions','velocities','forces','radii','angular_velocities','torques'):
                                np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.contact_history,b.contact_history)
                            self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                            self.assertEqual(a.settings.cell,b.settings.cell)
                            self.assertIsNone(a.extended_energy)

    @skipUnless(np is not None,'requires arrays extra')
    def test_deleted_runfile_embedded_wall_protocol(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'run.json';path=root/'saved.npz'
            m=model(walls=(('z',0.,'lower',.02,(0.,)*3),))
            source.write_text(json.dumps(dict(version=1,positions=[[2,2,.51],[3.001,2,.51]],
                velocities=[[0,0,-.8],[0,0,-.8]],radii=[.5,.5],masses=[1,1],
                box=[8,8,8],periodic=[True,True,False],potentials=[potential_spec(m)],
                dt=.0002,stages=[dict(name='impact',steps=100),dict(name='bath',steps=8,
                    thermostat=dict(style='langevin',temperature=.1,damp=.3,seed=77,omega=True))])))
            frames=list(run_protocol(read_run(source),pressure=True))
            save_checkpoint(path,frames[80]);source.unlink()
            actual=list(restart(path,steps=None,pressure=True))
            self.assertEqual(len(actual),len(frames)-80)
            for a,b in zip(actual,frames[80:]):
                for name in ('positions','velocities','forces','radii','angular_velocities','torques'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.contact_history,b.contact_history)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

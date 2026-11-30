"""Exposed MDR Boolean faces retain stable leaf identity and finite motion."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (MDRContact,UnionRegion,IntersectionRegion,SphereRegion,PlaneRegion,
    BlockRegion,MovingRegion,State,Cell,evaluate,velocity_verlet,NoseHoover,Langevin)
from matterweave.native import potential_spec,potential_from_spec
from matterweave.region_boolean import _contact_sites,contact_events

try:
    import numpy as np
except ImportError:
    np=None


def state(point=(4.,4.,4.)):
    return State((0,),(1.,),(point,),((-.2,-.1,-.3),),Cell((12.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),))


class BooleanMDR(TestCase):
    def test_intersection_is_exactly_equivalent_to_separate_plane_walls(self):
        planes=(PlaneRegion((3.499,0.,0.),(1.,0.,0.)),PlaneRegion((0.,3.499,0.),(0.,1.,0.)));region=IntersectionRegion(planes);p=MDRContact(young=1000.,yield_stress=3.,region_walls=((region,None),));q=replace(p,region_walls=tuple((r,None) for r in planes));s=state();a=list(velocity_verlet(s,[p],.0002,80));b=list(velocity_verlet(s,[q],.0002,80));self.assertEqual(a,b);self.assertEqual(p.wall_count,2);self.assertEqual(p.contact_history_size,87)

    def test_union_hides_internal_faces_without_transfering_history(self):
        a=SphereRegion((4.,4.,4.),2.);b=SphereRegion((5.,4.,4.),2.);union=UnionRegion((a,b));p=MDRContact(young=1000.,yield_stress=1e8,region_walls=((union,None),));s=state((4.,5.51,4.));r=evaluate(s,[p]);events=_contact_sites(union,s.positions[0],velocities=False);self.assertTrue(events);self.assertTrue(all(len(row[3])==2 for row in events));self.assertEqual(p.wall_count,2)
        left=state((2.49,4.,4.));right=state((6.51,4.,4.));self.assertGreater(evaluate(left,[p]).forces[0][0],0.);self.assertLess(evaluate(right,[p]).forces[0][0],0.);middle=state((4.5,4.,4.));self.assertEqual(evaluate(middle,[p]).forces,((0.,0.,0.),));self.assertEqual(potential_from_spec(potential_spec(p)),p)
        active=evaluate(left,[p],contact_dt=.0002);cleared=evaluate(replace(middle,contact_history=active.contact_history,radii=active.updated_radii),[p],contact_dt=.0002);payload=cleared.contact_history[0][3:];self.assertEqual(payload[18:86],(0.,)*68)
        switched=evaluate(replace(right,contact_history=cleared.contact_history,radii=cleared.updated_radii),[p],contact_dt=.0002);payload=switched.contact_history[0][3:];self.assertEqual(payload[18:52],(0.,)*34);self.assertTrue(any(payload[52:86]))

    def test_nested_paths_and_legacy_contact_events_are_consistent(self):
        region=UnionRegion((IntersectionRegion((SphereRegion((4.,4.,4.),2.),PlaneRegion((3.,0.,0.),(1.,0.,0.)))),SphereRegion((6.,4.,4.),1.5)));point=(4.,5.6,4.);sites=_contact_sites(region,point);self.assertEqual(tuple(row[:3] for row in sites),contact_events(region,point));self.assertTrue(all(row[3][0] in (0,1) for row in sites));p=MDRContact(region_walls=((region,None),));self.assertEqual(p.wall_count,3);self.assertEqual(tuple(v[2] for v in p._region_facets),((0,0,0),(0,1,0),(1,0)));self.assertTrue(evaluate(state(point),[p]).contact_history)

    def test_independent_child_motion_and_confining_membership_validation(self):
        children=(MovingRegion(PlaneRegion((3.499,0.,0.),(1.,0.,0.)),displacement=('.00001*s',0.,0.)),MovingRegion(PlaneRegion((0.,3.499,0.),(0.,1.,0.)),origin=(4.,4.,4.),axis=(0.,0.,1.),angle='.00001*s'));region=IntersectionRegion(children);p=MDRContact(young=1000.,yield_stress=3.,region_walls=((region,None),),wall_dt=.0002);self.assertTrue(list(velocity_verlet(state(),[p],.0002,80))[-1][0].contact_history)
        with self.assertRaisesRegex(ValueError,'wall_dt'):replace(p,wall_dt=None)
        with self.assertRaises(ValueError):evaluate(state((1.,1.,1.)),[p])
        with self.assertRaisesRegex(ValueError,'nonperiodic'):evaluate(replace(state(),cell=Cell((12.,)*3)),[p])
        for invalid in (UnionRegion((SphereRegion(),SphereRegion((3.,0.,0.))),side='out'),MovingRegion(region)):
            with self.assertRaises(ValueError):MDRContact(region_walls=((invalid,None),),wall_dt=.0002)


@skipUnless(np is not None,'requires arrays extra')
class BooleanMDRFrames(TestCase):
    def test_exposed_leaf_motion_and_exact_ensemble_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=state();region=IntersectionRegion((MovingRegion(PlaneRegion((3.499,0.,0.),(1.,0.,0.)),displacement=('.000002*s',0.,0.)),MovingRegion(PlaneRegion((0.,3.499,0.),(0.,1.,0.)),origin=(4.,4.,4.),angle='.00001*s')));p=MDRContact(young=1000.,yield_stress=3.,region_walls=((region,None),),wall_dt=.0002)
        with TemporaryDirectory() as tmp:
            for options in ({},dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,93,omega=True))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=.0002,steps=60,pressure=True,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[40]);after=list(restart(path,steps=20,pressure=True));self.assertEqual(len(after),len(frames[40:]))
                for a,b in zip(after,frames[40:]):
                    for field in ('positions','velocities','forces','radii','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.contact_history,b.contact_history);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

"""Stable face histories in MDR blocks, prisms and closed cylinders."""

from dataclasses import replace
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (MDRContact,BlockRegion,PrismRegion,CylinderRegion,PlaneRegion,MovingRegion,
    State,Cell,evaluate,velocity_verlet,NoseHoover,Langevin)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def system():
    return State((0,),(1.,),((4.,4.,4.),),((.3,.2,-.4),),Cell((8.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),))


def material(**options):
    return MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,tangential_stiffness=50.,tangential_damping=.5,friction=.4,**options)


class MDRFacetPhysics(TestCase):
    def test_block_is_exactly_six_separate_cartesian_wall_histories(self):
        s=system();bounds=(3.499,4.501)*3;block=material(region_walls=((BlockRegion(bounds),None),));planes=material(walls=tuple((axis,position,side,None,(0.,)*3) for axis in 'xyz' for position,side in ((3.499,'lower'),(4.501,'upper'))));a=list(velocity_verlet(s,[block],.0002,30,virial=True));b=list(velocity_verlet(s,[planes],.0002,30,virial=True));self.assertEqual(a,b);self.assertEqual(block.wall_count,6);self.assertEqual(block.contact_history_size,223)

    def test_prism_equals_independent_plane_normals(self):
        s=system();bounds=(3.499,4.501)*3;prism=PrismRegion(bounds,(.01,.005,-.007));center=tuple(a+b for a,b in zip(bounds[::2],prism._cell.cartesian((.5,)*3)));s=replace(s,positions=(center,));contacts=prism.contacts(center);planes=tuple((PlaneRegion(tuple(x-d*n for x,n in zip(center,normal)),normal),.01) for d,normal in contacts);p=material(region_walls=((prism,.01),));q=material(region_walls=planes);a=list(velocity_verlet(s,[p],.0002,20));b=list(velocity_verlet(s,[q],.0002,20))
        for (first,r),(other,t) in zip(a,b):
            for row,expected in zip(r.forces,t.forces):
                for x,y in zip(row,expected):self.assertAlmostEqual(x,y,delta=2e-10)
        self.assertEqual(potential_from_spec(potential_spec(p)),p)

    def test_cylinder_cap_faces_are_flat_and_have_stable_distinct_memory(self):
        s=replace(system(),positions=((4.099,4.,4.),));cylinder=CylinderRegion(center=(4.,4.,4.),radius=.6,lower=3.499,upper=4.501);p=material(region_walls=((cylinder,None),));self.assertEqual(p.wall_count,3);self.assertEqual(p.contact_history_size,121);current=list(velocity_verlet(s,[p],.0002,30))[-1][0];self.assertTrue(current.contact_history);self.assertEqual(len(current.contact_history[0]),124)
        active=replace(s,positions=((4.099,4.,3.99),));cap=p._region_geometry(active,cylinder,face=1)[0];self.assertEqual(cap[3],(0.,0.,1.));self.assertEqual(cap[5],.5)

    def test_composite_translation_moves_every_face_and_validates_membership(self):
        s=system();region=MovingRegion(BlockRegion((3.499,4.501)*3),displacement=('.00001*s',0.,0.));p=material(region_walls=((region,None),),wall_dt=.0002);self.assertEqual(p.wall_count,6);state=list(velocity_verlet(s,[p],.0002,20))[-1][0];self.assertEqual(len(state.contact_history[0]),226)
        with self.assertRaises(ValueError):evaluate(replace(s,positions=((8.,4.,4.),)),[p])
        with self.assertRaisesRegex(ValueError,'nonperiodic'):evaluate(replace(s,cell=Cell((8.,)*3)),[p])
        for region in (BlockRegion(side='out'),PrismRegion(side='out'),CylinderRegion(lower=0.,side='out')):
            with self.assertRaises(ValueError):material(region_walls=((region,None),))


@skipUnless(np is not None,'requires arrays extra')
class MDRFacetArrays(TestCase):
    def test_composite_shape_baths_and_exact_face_history_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for base in (BlockRegion((3.499,4.501)*3),PrismRegion((3.499,4.501)*3),CylinderRegion(center=(4.,4.,4.),radius=.6,lower=3.499,upper=4.501)):
                point=(4.099,4.,4.) if type(base) is CylinderRegion else s.positions[0];p=material(region_walls=((MovingRegion(base,displacement=('.000002*s',0.,0.)),None),),wall_dt=.0002)
                for options in ({},dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,93,omega=True))):
                    frames=list(periodic_md((point,),s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=.0002,steps=8,pressure=True,**options));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=5,pressure=True));self.assertEqual(len(after),len(frames[3:]))
                    for a,b in zip(after,frames[3:]):
                        for field in ('positions','velocities','forces','radii','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.contact_history,b.contact_history);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

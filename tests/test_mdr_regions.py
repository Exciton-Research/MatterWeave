"""Curved and translating MDR surfaces retain nonlocal contact state."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (MDRContact,PlaneRegion,SphereRegion,CylinderRegion,MovingRegion,BlockRegion,
    State,Cell,evaluate,velocity_verlet,NoseHoover,Langevin)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np=None


def system():
    return State((0,),(1.,),((2.,2.,.49),),((.02,.01,-.02),),Cell((8.,)*3,periodic=(False,)*3),radii=(.5,),angular_velocities=((.1,.2,.3),))


class MDRSurfaces(TestCase):
    def test_arbitrary_plane_reproduces_cartesian_plane_with_all_memory(self):
        s=system();fixed=MDRContact(young=1000.,yield_stress=3.,normal_damping=.3,walls=(('z',0.,'lower',None,(0.,)*3),));region=replace(fixed,walls=(),region_walls=((PlaneRegion(),None),));a=list(velocity_verlet(s,[fixed],.0001,8,virial=True));b=list(velocity_verlet(s,[region],.0001,8,virial=True));self.assertEqual(a,b)

    def test_curved_wall_normal_force_matches_tangent_plane(self):
        s=replace(system(),positions=((2.51,2.,2.),));sphere=SphereRegion((2.,2.,2.),1.);cylinder=CylinderRegion(center=(2.,2.,2.),radius=1.);plane=PlaneRegion((3.,2.,2.),(-1.,0.,0.));base=MDRContact(young=1000.,yield_stress=1e8);expected=evaluate(s,[replace(base,region_walls=((plane,None),))],virial=True)
        for region in (sphere,cylinder):
            r=evaluate(s,[replace(base,region_walls=((region,None),))],virial=True);self.assertEqual(r.forces,expected.forces);self.assertEqual(r.virial,(0.,)*6)
        curved=replace(base,region_walls=((cylinder,None),));self.assertAlmostEqual(curved._region_geometry(s,cylinder)[0][5],2/3,delta=1e-16)
        outside=replace(s,positions=((3.49,2.,2.),));r=evaluate(outside,[replace(base,region_walls=((SphereRegion((2.,2.,2.),1.,'out'),None),))]);self.assertGreater(r.forces[0][0],0.)

    def test_translated_geometry_and_finite_difference_relative_velocity(self):
        s=replace(system(),step=4);motion=MovingRegion(PlaneRegion(),displacement=(0.,0.,'.00001*s*s'));p=MDRContact(young=1000.,yield_stress=3.,region_walls=((motion,None),),wall_dt=.001);row=p._region_geometry(s,motion)[0];self.assertAlmostEqual(row[4],.01016,delta=1e-16);self.assertAlmostEqual(row[7][2],-.09,delta=2e-17);initial=p._region_geometry(replace(s,step=0),motion)[0];self.assertEqual(initial[7],s.velocities[0]);shifted=replace(motion,start_step=3);self.assertAlmostEqual(p._region_geometry(s,shifted)[0][7][2],-.03,delta=2e-17);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)

    def test_memory_width_multiple_surfaces_and_validation(self):
        s=system();p=MDRContact(region_walls=((PlaneRegion(),None),(SphereRegion((2.,2.,2.),3.),.01)));self.assertEqual(p.wall_count,2);self.assertEqual(p.contact_history_size,87);result=evaluate(s,[p]);self.assertEqual(len(result.contact_history[0]),90)
        for kwargs in (dict(region_walls=((BlockRegion(side='out'),None),)),dict(region_walls=((CylinderRegion(lower=0.,side='out'),None),)),dict(region_walls=((MovingRegion(CylinderRegion(lower=0.,side='out'),angle='.01*s'),None),),wall_dt=.001),dict(region_walls=((MovingRegion(PlaneRegion()),None),)),dict(wall_dt=0.)):
            with self.assertRaises(ValueError):MDRContact(**kwargs)
        with self.assertRaisesRegex(ValueError,'match wall_dt'):list(velocity_verlet(s,[MDRContact(region_walls=((MovingRegion(PlaneRegion()),None),),wall_dt=.001)],.002,1))
        with self.assertRaisesRegex(ValueError,'nonperiodic'):evaluate(replace(s,cell=Cell((8.,)*3)),[MDRContact(region_walls=((SphereRegion(radius=10.),None),))])


@skipUnless(np is not None,'requires arrays extra')
class MDRSurfaceArrays(TestCase):
    def test_motion_exact_ensemble_continuation_and_json(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.runfile import read_run
        s=system();motion=MovingRegion(PlaneRegion(),displacement=(0.,0.,'.000002*s'));p=MDRContact(young=1000.,yield_stress=3.,region_walls=((motion,None),),wall_dt=.0001)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'run.json';path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,box=s.cell.lengths,periodic=s.cell.periodic,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[potential_spec(p)],dt=.0001,steps=6)));self.assertEqual(read_run(path).potentials,(p,))
            for bath in ({},dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,93,omega=True))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=.0001,steps=6,pressure=True,**bath));saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3]);after=list(restart(saved,steps=3,pressure=True));self.assertEqual(len(after),len(frames[3:]))
                for a,b in zip(after,frames[3:]):
                    for field in ('positions','velocities','forces','radii','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.contact_history,b.contact_history);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

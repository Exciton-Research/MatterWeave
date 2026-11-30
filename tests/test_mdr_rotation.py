"""Rigid MDR surface rotation uses raw angle differences at the contact point."""

from dataclasses import replace
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (MDRContact,MovingRegion,PlaneRegion,SphereRegion,BlockRegion,CylinderRegion,
    State,Cell,evaluate,velocity_verlet,NoseHoover,AxisNPT,Langevin)
from matterweave.native import potential_spec,potential_from_spec
from tests.test_mdr_facets import material,system

try:
    import numpy as np
except ImportError:
    np=None


class RotatingMDR(TestCase):
    def test_contact_point_velocity_preserves_full_angle_turns(self):
        region=MovingRegion(SphereRegion((0.,)*3,2.),angle='2*pi*s');p=material(region_walls=((region,None),),wall_dt=.001);s=State((0,),(1.,),((1.51,0.,0.),),((0.,)*3,),radii=(.5,),step=1);row=p._region_geometry(s,region)[0];self.assertAlmostEqual(row[7][1],-4*pi/.001,delta=1e-10);self.assertAlmostEqual(row[7][0],0.,delta=1e-10);self.assertEqual(p._region_geometry(replace(s,step=0),region)[0][7],(0.,)*3)

    def test_finite_angle_speed_when_bare_angle_difference_overflows(self):
        region=MovingRegion(SphereRegion((0.,)*3,2.),angle='1e308*cos(pi*s)');p=material(region_walls=((region,None),),wall_dt=1e308);s=State((0,),(1.,),((1.51,0.,0.),),((0.,)*3,),radii=(.5,),step=1);row=p._region_geometry(s,region)[0];self.assertAlmostEqual(row[7][1],4.,delta=2e-15)

    def test_constant_orientation_reproduces_a_direct_rotated_plane(self):
        region=MovingRegion(PlaneRegion((4.,4.,4.),(1.,0.,0.)),origin=(4.,4.,4.),axis=(0.,0.,1.),angle=pi/2);p=material(region_walls=((region,None),),wall_dt=.0002);q=material(region_walls=((PlaneRegion((4.,4.,4.),(0.,1.,0.)),None),));s=replace(system(),positions=((4.,4.49,4.),))
        for (_,a),(_,b) in zip(velocity_verlet(s,[p],.0002,5),velocity_verlet(s,[q],.0002,5)):
            for x,y in zip(a.forces[0],b.forces[0]):self.assertAlmostEqual(x,y,delta=3e-12)
        self.assertEqual(potential_from_spec(potential_spec(p)),p)

    def test_periodic_winding_uses_primary_cell_surface_velocity(self):
        region=MovingRegion(PlaneRegion(),axis=(0.,0.,1.),angle='.001*s');p=material(region_walls=((region,None),),wall_dt=.001);s=State((0,),(1.,),((9.,1.,.49),),((0.,)*3,),Cell((8.,)*3,periodic=(True,True,False)),radii=(.5,),step=1);row=p._region_geometry(s,region)[0];self.assertAlmostEqual(row[7][0],1.,delta=2e-15);self.assertAlmostEqual(row[7][1],-1.,delta=2e-15);self.assertEqual(row,p._region_geometry(replace(s,positions=((1.,1.,.49),)),region)[0])

    def test_current_periodic_invariance_and_particle_spin_convention(self):
        region=MovingRegion(CylinderRegion(center=(4.,)*3,radius=2.),origin=(4.,)*3,axis=(1.,0.,0.),angle='.001*s');p=material(region_walls=((region,None),),wall_dt=.0002);s=replace(system(),positions=((5.51,4.,4.),),cell=Cell((8.,)*3,periodic=(False,False,True)),step=1)
        with self.assertRaisesRegex(ValueError,'cylinder axis'):evaluate(s,[p])
        axial=replace(region,axis=(0.,0.,1.));p=replace(p,region_walls=((axial,None),));row=p._region_geometry(s,axial)[0];self.assertEqual(row[9],s.angular_velocities[0]);self.assertEqual(row[8],tuple(.5*w for w in s.angular_velocities[0]))


@skipUnless(np is not None,'requires arrays extra')
class RotatingMDRFrames(TestCase):
    def test_rotating_composite_baths_and_exact_saved_surface_phase(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();region=MovingRegion(BlockRegion((3.499,4.501)*3),origin=(4.,)*3,axis=(1.,2.,3.),angle='.00001*s',displacement=('.000001*s',0.,0.));p=material(region_walls=((region,None),),wall_dt=.0002)
        with TemporaryDirectory() as tmp:
            for options in ({},dict(nvt=NoseHoover(.1,.3)),dict(thermostat=Langevin(.1,.3,93,omega=True))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,radii=s.radii,angular_velocities=s.angular_velocities,potentials=[p],dt=.0002,steps=30,pressure=True,**options));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[20]);after=list(restart(path,steps=10,pressure=True));self.assertEqual(len(after),len(frames[20:]))
                for a,b in zip(after,frames[20:]):
                    for field in ('positions','velocities','forces','radii','angular_velocities','torques'):np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                    self.assertEqual(a.contact_history,b.contact_history);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

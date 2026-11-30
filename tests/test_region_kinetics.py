"""Region volumes, dynamic selections and spatial thermal rescaling."""

from dataclasses import fields,replace
from math import fsum
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,BlockRegion,SphereRegion,OpenRegion,MovingRegion,
    UnionRegion,IntersectionRegion,region_particle_ids,region_kinetics,rescale_region_temperature)

try:
    import numpy as np
except ImportError:
    np=None


def fixture():
    return State(range(5),(1.,2.,3.,4.,5.),tuple((x,0.,0.) for x in (-1.,0.,1.,2.,3.)),tuple((.1*(i+1),.2,-.1) for i in range(5)))


class RegionKineticPhysics(TestCase):
    def test_closed_boundary_complements_groups_and_open_faces(self):
        s=fixture();region=BlockRegion((0.,2.,-1.,1.,-1.,1.));self.assertEqual(region_particle_ids(s,region),(1,2,3));self.assertEqual(region_particle_ids(s,replace(region,side='out')),(0,4));self.assertEqual(region_particle_ids(s,region,ids=iter((0,2,4))),(2,));self.assertEqual(region_particle_ids(s,OpenRegion(region,(1,2))),(1,2,3));self.assertEqual(region_particle_ids(s,region,ids=()),())
        sphere=SphereRegion((0.,0.,0.),1.);self.assertEqual(region_particle_ids(s,sphere),(0,1,2));self.assertEqual(region_particle_ids(s,IntersectionRegion((region,sphere))),(1,2));self.assertEqual(region_particle_ids(s,UnionRegion((region,sphere))),(0,1,2,3))

    def test_dynamic_membership_uses_snapshot_step(self):
        s=fixture();moving=MovingRegion(BlockRegion((0.,1.,-1.,1.,-1.,1.)),displacement=('s',0.,0.));self.assertEqual(region_particle_ids(s,moving),(1,2));self.assertEqual(region_particle_ids(replace(s,step=1),moving),(2,3));self.assertEqual(region_particle_ids(s,moving,step=2),(3,4));self.assertEqual(region_particle_ids(replace(s,step=1),moving,step=0),(1,2))

    def test_primary_and_unwrapped_membership(self):
        s=replace(fixture(),cell=Cell((8.,)*3),positions=tuple((x+8.,1.,1.) for x in (1.,2.,3.,4.,5.)));r=BlockRegion((0.,3.,0.,2.,0.,2.));self.assertEqual(region_particle_ids(s,r),(0,1,2));self.assertEqual(region_particle_ids(s,r,wrapped=False),())

    def test_closed_kinetic_energy_and_constraint_boundary_convention(self):
        s=replace(fixture(),removed_dof=2);region=BlockRegion((0.,2.,-1.,1.,-1.,1.));r=region_kinetics(s,region);expected=fsum(.5*s.masses[i]*fsum(v*v for v in s.velocities[i]) for i in (1,2,3));self.assertEqual(r.ids,(1,2,3));self.assertEqual(r.degrees_of_freedom,6.);self.assertAlmostEqual(r.energy,expected,delta=6e-17);self.assertAlmostEqual(r.temperature,2*expected/6,delta=3e-17);self.assertEqual(region_kinetics(s,region,constraint_dof=1).degrees_of_freedom,5.)

    def test_rescaling_only_changes_current_region_velocities(self):
        s=fixture();region=BlockRegion((0.,2.,-1.,1.,-1.,1.));r=rescale_region_temperature(s,region,.2);self.assertAlmostEqual(r.after.temperature,.2,delta=6e-17)
        for i in (0,4):self.assertEqual(r.state.velocities[i],s.velocities[i])
        for field in fields(s):
            if field.name!='velocities':self.assertEqual(getattr(r.state,field.name),getattr(s,field.name))
        self.assertEqual(rescale_region_temperature(s,region,.2,ids=()).state,s)

    def test_invalid_regions_options_and_bounds(self):
        s=fixture();region=SphereRegion(radius=2.)
        for region_value,options in ((None,{}),(region,dict(max_atoms=1)),(region,dict(ids=(999,))),(region,dict(wrapped=1)),(region,dict(step=-1)),(region,dict(step=1.)),(region,dict(step=float('nan')))):
            with self.assertRaises(ValueError):region_particle_ids(s,region_value,**options)


@skipUnless(np is not None,'requires arrays extra')
class RegionKineticContinuation(TestCase):
    def test_moving_membership_uses_saved_step_after_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_mofff import system
        s=system();p=NMPair(epsilon=.03);region=MovingRegion(BlockRegion((2.,3.1,0.,8.,0.,8.)),displacement=('.125*s',0.,0.));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True))
        def observe(frame):
            state=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box),step=frame.step);return region_kinetics(state,region,extra_dof=0.),rescale_region_temperature(state,region,.2,extra_dof=0.)
        self.assertGreater(len(set(observe(frame)[0].ids for frame in frames)),1)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);self.assertEqual([observe(frame) for frame in restart(path,steps=5,pressure=True)],[observe(frame) for frame in frames[3:]])

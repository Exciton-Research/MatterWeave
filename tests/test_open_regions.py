"""Open containers: passage, surface derivatives and explicit contact modes."""

from dataclasses import replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (OpenRegion,RegionWall,BlockRegion,CylinderRegion,ConeRegion,PrismRegion,
                        ExpressionWall,State,Cell,evaluate)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


def shapes():
    return (
        (BlockRegion((3.,7.,3.,7.,3.,7.)),(6,),(3.7,3.8,6.7),(3.7,3.8,7.3)),
        (PrismRegion((3.,7.,3.,7.,3.,7.),(.4,.2,-.3)),(6,),(4.,4.,6.7),(4.,4.,7.3)),
        (CylinderRegion(center=(5.,5.,5.),radius=2.,lower=3.,upper=7.),(2,),(6.2,5.2,6.7),(6.2,5.2,7.3)),
        (ConeRegion(center=(5.,5.,5.),radii=(3.,1.5),lower=2.,upper=8.),(2,),(6.,5.1,7.7),(6.,5.1,8.3)))


class OpenRegions(TestCase):
    def test_inside_face_filter_and_outside_nearest_closed_surface(self):
        shape = OpenRegion(BlockRegion((0.,4.,0.,4.,0.,4.)),(6,))
        inside = shape.contacts((.6,.7,3.9))
        self.assertEqual(len(inside),5)
        outside = shape.contacts((.6,.7,4.1))
        self.assertEqual(len(outside),1)
        self.assertAlmostEqual(outside[0][0],(.6*.6+.1*.1)**.5)
        self.assertGreater(outside[0][1][2],0.)
        self.assertEqual(shape.contacts((2.,2.,4.)),((2.,(1.,0.,0.)),))
        self.assertEqual(replace(shape,region=replace(shape.region,side='out')).contacts((.6,.7,3.9)),inside)

    def test_reference_switch_and_conservative_sum_through_an_opening(self):
        s = State((0,),(1.,),((.6,.7,4.),),((0.,0.,0.),))
        p = RegionWall(OpenRegion(BlockRegion((0.,4.,0.,4.,0.,4.)),(6,)),ExpressionWall('.1*(r-rc)^2',cutoff=1.4))
        energies = []
        for z in (4.-1e-8,4.+1e-8):
            energies.append(evaluate(replace(s,positions=((.6,.7,z),)),[p]).energy)
        self.assertAlmostEqual(energies[0]-energies[1],.049,places=13)
        p = replace(p,region=replace(p.region,mode='sum'))
        energies = [evaluate(replace(s,positions=((.6,.7,z),)),[p]).energy for z in (4.-1e-8,4.,4.+1e-8)]
        self.assertAlmostEqual(max(energies)-min(energies),0.,places=14)

    def test_cartesian_and_nine_work_derivatives_in_both_modes(self):
        h = 1e-5
        for (region,faces,inside,outside),mode in product(shapes(),('reference','sum')):
            for point in (inside,outside):
                p = RegionWall(OpenRegion(region,faces,mode),ExpressionWall('.1*(r-rc)^2',cutoff=1.4),virial_mode='position')
                s = State((0,),(1.,),(point,),((0.,0.,0.),))
                result = evaluate(s,[p],virial=True)
                for a in range(3):
                    energies = []
                    for sign in (-1,1):
                        x = list(point)
                        x[a] += sign*h
                        energies.append(evaluate(replace(s,positions=(x,)),[p]).energy)
                    self.assertAlmostEqual(-(energies[1]-energies[0])/(2*h),result.forces[0][a],delta=3e-9)
                for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                    energies = []
                    for sign in (-1,1):
                        x = list(point)
                        x[b] += sign*h*point[a]
                        energies.append(evaluate(replace(s,positions=(x,)),[p]).energy)
                    self.assertAlmostEqual(-(energies[1]-energies[0])/(2*h),(result.virial+result.virial_lower)[k],delta=2e-8)

    def test_all_faces_removed_domains_validation_and_serialization(self):
        for region,faces,inside,outside in shapes():
            count = 6 if type(region) in (BlockRegion,PrismRegion) else 3
            shape = OpenRegion(region,tuple(range(1,count+1)))
            for point in ((0.,0.,0.),inside,outside):
                self.assertEqual(shape.contacts(point),())
            p = RegionWall(OpenRegion(region,faces))
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            for invalid in ((),(0,),(count+1,),(1,1),(True,)):
                with self.assertRaises(ValueError):
                    OpenRegion(region,invalid)
        with self.assertRaisesRegex(ValueError,'positive'):
            evaluate(State((0,),(1.,),((3.,5.,5.),),((0.,0.,0.),)),
                     [RegionWall(OpenRegion(BlockRegion((3.,7.,3.,7.,3.,7.)),(6,)))])
        # Both finite cap slots may be omitted on an infinite cylinder.
        p = OpenRegion(CylinderRegion(radius=2.),(3,))
        self.assertEqual(p.contacts((0.,0.,0.)),())


@skipUnless(np is not None,'requires arrays extra')
class OpenRegionRuns(TestCase):
    def test_passage_with_exact_pressure_restart_and_deleted_protocol(self):
        from matterweave import AxisNPT
        from matterweave.array_md import periodic_md
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        cell = Cell((12.,12.,12.),periodic=(True,True,False))
        for mode in ('reference','sum'):
            p = RegionWall(OpenRegion(BlockRegion((3.,7.,3.,7.,3.,7.)),(6,),mode),ExpressionWall('.1*(r-rc)^2',cutoff=1.4))
            frames = list(periodic_md([(5.,5.,6.99)],[(0.,0.,.2)],cell,potentials=[p],dt=.01,steps=10,
                npt=AxisNPT(.2,.001,.2,1.,axes=('x','y'),couple='xy'),pressure=True))
            self.assertGreater(frames[-1].positions[0,2],7.)
            self.assertTrue(all(f.potential_energy == 0. for f in frames))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[4])
                for a,b in zip(restart(path,steps=6,pressure=True),frames[4:]):
                    for key in ('positions','velocities','forces','npt_rates'):
                        np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                source = Path(tmp)/'run.json'
                source.write_text(json.dumps(dict(version=1,positions=[(5.,5.,6.99)],velocities=[(0.,0.,.2)],
                    box=cell.lengths,periodic=cell.periodic,potentials=[potential_spec(p)],dt=.01,
                    stages=[dict(name='enter',steps=4),dict(name='leave',steps=6)])))
                flow = list(run_protocol(read_run(source)))
                save_checkpoint(path,flow[3])
                source.unlink()
                for a,b in zip(restart(path,steps=None),flow[3:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)

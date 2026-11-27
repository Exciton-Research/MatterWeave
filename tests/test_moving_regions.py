"""Rigid region poses, Cartesian/work derivatives, clocks and restart."""

from dataclasses import replace
from itertools import product
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (MovingRegion,RegionWall,PlaneRegion,BlockRegion,PrismRegion,SphereRegion,
                        ConeRegion,OpenRegion,ExpressionWall,State,Cell,evaluate,velocity_verlet)
from matterweave.native import potential_spec,potential_from_spec

try:
    import numpy as np
except ImportError:
    np = None


def moving(region):
    return MovingRegion(region,displacement=('.02*(s+phase)','sin(.1*(s+phase))*.03',0.),
        origin=(5.,5.,5.),axis=(1.,2.,3.),angle='.01*(s+phase)',parameters=(('phase',.3),),start_step=2)


class MovingRegions(TestCase):
    def test_rigid_pose_plane_and_original_parameters(self):
        shape = MovingRegion(PlaneRegion(normal=(1.,0.,0.)),displacement=(1.,2.,0.),angle=pi/2)
        distance,normal = shape.contacts((1.,3.,0.))[0]
        self.assertAlmostEqual(distance,1.)
        for a,b in zip(normal,(0.,1.,0.)):
            self.assertAlmostEqual(a,b,places=14)
        p = RegionWall(shape)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        self.assertEqual(shape.velocity_per_step((1.,3.,0.),10),(0.,0.,0.))
        shape = MovingRegion(PlaneRegion(),displacement=('v*s',0.,0.),parameters=(('v',.2),),start_step=3)
        self.assertEqual(shape.pose(8)[1],(1.,0.,0.))
        self.assertEqual(shape.pose(2)[1],(-.2,0.,0.))

    def test_cartesian_nine_work_and_explicit_clock_derivatives(self):
        prototypes = ((SphereRegion((5.,5.,5.),3.),(7.2,5.3,5.2)),
            (PrismRegion((3.,7.,3.,7.,3.,7.),(.4,.2,-.3)),(4.,5.,4.)),
            (PlaneRegion((4.,4.,4.),(.2,.4,1.)),(5.,5.,4.5)),
            (OpenRegion(ConeRegion(center=(5.,5.,5.),radii=(3.,1.5),lower=2.,upper=8.),(1,2),'sum'),(6.5,5.2,5.)))
        h = 1e-5
        for base,point in prototypes:
            region = moving(base)
            p = RegionWall(region,ExpressionWall('.1*(r-rc)^2',cutoff=1.4),virial_mode='position')
            s = State((7,),(1.,),(point,),((0.,0.,0.),),step=7)
            result = evaluate(s,[p],virial=True)
            for a in range(3):
                values = []
                for sign in (-1,1):
                    x = list(point)
                    x[a] += sign*h
                    values.append(evaluate(replace(s,positions=(x,)),[p]).energy)
                self.assertAlmostEqual(-(values[1]-values[0])/(2*h),result.forces[0][a],delta=2e-9)
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                values = []
                for sign in (-1,1):
                    x = list(point)
                    x[b] += sign*h*point[a]
                    values.append(evaluate(replace(s,positions=(x,)),[p]).energy)
                self.assertAlmostEqual(-(values[1]-values[0])/(2*h),(result.virial+result.virial_lower)[k],delta=2e-8)
            values = []
            for sign in (-2,-1,1,2):
                shifted = replace(region,parameters=(('phase',.3+sign*h),))
                values.append(evaluate(s,[replace(p,region=shifted)]).energy)
            derivative = (values[0]-8*values[1]+8*values[2]-values[3])/(12*h)
            self.assertAlmostEqual(derivative,p.driving_derivative(s),delta=3e-10)

    def test_domains_and_scalar_step_clock(self):
        for options in (dict(axis=(0.,)*3),dict(start_step=-1),dict(angle='unknown'),dict(displacement=(0.,)),
                        dict(displacement=('sqrt(s)',0.,0.),parameters=(('s',1.),))):
            with self.assertRaises(ValueError):
                MovingRegion(PlaneRegion(),**options)
        with self.assertRaises(ValueError):
            MovingRegion(MovingRegion(PlaneRegion()))
        s = State((0,),(1.,),((2.,3.,1.),),((0.,0.,0.),),step=4)
        p = RegionWall(MovingRegion(PlaneRegion(),displacement=(0.,0.,'.01*s')),ExpressionWall('.1*(r-rc)^2'))
        frames = list(velocity_verlet(s,[p],.001,3))
        self.assertEqual([state.step for state,result in frames],[4,5,6,7])
        self.assertAlmostEqual(frames[0][1].energy,.1*(.96-2.5)**2)
        self.assertEqual(RegionWall(PlaneRegion()).driving_derivative(s),0.)


@skipUnless(np is not None,'requires arrays extra')
class MovingRuns(TestCase):
    def test_points_spheres_ellipsoids_and_triclinic_restart(self):
        from matterweave import NoseHoover,TriclinicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        p = RegionWall(moving(PrismRegion((3.,7.,3.,7.,3.,7.),(.4,.2,-.3))),
                       ExpressionWall('.1*(r-rc)^2',cutoff=1.4),virial_mode='position')
        x,v = [(4.,5.,4.),(5.,4.,5.)],[(.1,.2,.3),(-.2,.1,-.1)]
        for finite,bath in product(({},dict(radii=[.2,.3],angular_velocities=np.ones((2,3))*.1),
                                    dict(semiaxes=[(.2,.3,.4)]*2,angular_momenta=np.ones((2,3))*.01)),
                                   ({},dict(nvt=NoseHoover(.2,.2)),dict(npt=TriclinicNPT(.2,.001,.2,1.)))):
            frames = list(periodic_md(x,v,Cell((12.,)*3),potentials=[p],dt=.0001,steps=6,pressure=True,**bath,**finite))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for key in ('positions','velocities','forces','npt_rates','angular_velocities','angular_momenta'):
                        if getattr(a,key) is not None:
                            np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                    self.assertEqual(a.potential_energy,b.potential_energy)

    def test_variable_timestep_protocol_preserves_step_motion_phase(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        p = RegionWall(MovingRegion(PlaneRegion(),displacement=(0.,0.,'.0001*s')),
                       ExpressionWall('.1*(r-rc)^2'))
        data = dict(version=1,positions=[(2.,3.,1.)],velocities=[(.1,.2,.3)],box=[12.]*3,
            potentials=[potential_spec(p)],dt=.0001,
            stages=[dict(name='first',steps=3),dict(name='second',steps=3,dt=.0002)])
        with TemporaryDirectory() as tmp:
            source,checkpoint = Path(tmp)/'run.json',Path(tmp)/'restart.npz'
            source.write_text(json.dumps(data))
            frames = list(run_protocol(read_run(source)))
            save_checkpoint(checkpoint,frames[2])
            source.unlink()
            for a,b in zip(restart(checkpoint,steps=None),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)

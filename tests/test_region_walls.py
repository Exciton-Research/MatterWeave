"""Curved and multiface walls: closest points, conservative forces and work."""

from dataclasses import replace
from itertools import product
import json
from math import fsum,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (RegionWall,SphereRegion,PlaneRegion,BlockRegion,CylinderRegion,
                        PlanarWall,ExpressionWall,TabulatedWall,State,Cell,evaluate,
                        ConeRegion,PrismRegion,EllipsoidRegion)
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def cases():
    return (
        (SphereRegion((4.,4.,4.),3.),(6.2,4.3,4.2)),
        (SphereRegion((4.,4.,4.),3.,'out'),(7.7,4.3,4.2)),
        (CylinderRegion(center=(4.,4.,4.),radius=2.,lower=2.,upper=6.),(5.3,4.3,2.7)),
        (CylinderRegion(center=(4.,4.,4.),radius=2.,lower=2.,upper=6.,side='out'),(6.4,4.2,6.5)),
        (BlockRegion((3.,6.,3.,6.,3.,6.)),(3.8,5.2,3.7)),
        (BlockRegion((3.,6.,3.,6.,3.,6.),'out'),(6.5,6.4,5.1)),
        (PlaneRegion((3.,3.,3.),(.2,.4,1.)),(4.,4.,3.5)),
        (PlaneRegion((3.,3.,3.),(.2,.4,1.),'out'),(3.,3.,2.)),
        (ConeRegion(center=(4.,4.,4.),radii=(2.,1.),lower=2.,upper=6.),(4.8,4.3,2.7)),
        (ConeRegion(center=(4.,4.,4.),radii=(2.,1.),lower=2.,upper=6.,side='out'),(5.5,4.2,6.3)),
        (PrismRegion((3.,6.,3.,6.,3.,6.),(.5,.3,-.2)),(4.,5.,4.)),
        (PrismRegion((3.,6.,3.,6.,3.,6.),(.5,.3,-.2),'out'),(7.,6.4,5.1)),
        (EllipsoidRegion((4.,4.,4.),(3.,2.5,2.)),(5.8,4.9,4.7)),
        (EllipsoidRegion((4.,4.,4.),(3.,2.5,2.),'out'),(7.,5.2,4.8)))


class RegionWalls(TestCase):
    def test_closest_points_edges_corners_and_cylinder_axes(self):
        self.assertEqual(SphereRegion(radius=3.).contacts((1.,0.,0.)),((2.,(-1.,0.,0.)),))
        self.assertEqual(SphereRegion(radius=3.,side='out').contacts((4.,0.,0.)),((1.,(1.,0.,0.)),))
        d,n = PlaneRegion(normal=(3.,4.,0.)).contacts((.6,.8,0.))[0]
        self.assertAlmostEqual(d,1.)
        self.assertEqual(n,(.6,.8,0.))
        huge = PlaneRegion(normal=(1.7e308,1.7e308,1.7e308))
        self.assertAlmostEqual(huge.contacts((1.,1.,1.))[0][0],sqrt(3.))
        block = BlockRegion((-1.,1.,-1.,1.,-1.,1.),side='out')
        d,n = block.contacts((1.3,1.4,1.))[0]
        self.assertAlmostEqual(d,.5)
        for a,b in zip(n,(.6,.8,0.)):
            self.assertAlmostEqual(a,b)
        self.assertEqual(len(replace(block,side='in').contacts((0.,0.,0.))),6)
        for axis in 'xyz':
            i = 'xyz'.index(axis)
            radial = (i+1)%3
            p = [0.]*3
            p[i],p[radial] = 4.8,2.6
            c = CylinderRegion(axis=axis,radius=2.,lower=-2.,upper=4.,side='out')
            d,n = c.contacts(p)[0]
            self.assertAlmostEqual(d,1.)
            self.assertAlmostEqual(n[i],.8)
            self.assertAlmostEqual(n[radial],.6)
            p[i],p[radial] = 0.,1.
            contacts = replace(c,side='in').contacts(p)
            self.assertEqual([row[0] for row in contacts],[1.,2.,4.])
        self.assertEqual(len(CylinderRegion(radius=2.).contacts((1.,0.,100.))),1)

    def test_all_laws_cartesian_gradients_and_nine_cell_work_derivatives(self):
        walls = [PlanarWall(method=m,epsilon=.1,sigma=.4,alpha=1.3,length=.9,cutoff=1.4)
                 for m in ('lj93','lj126','lj1043','harmonic','morse','colloid')]
        walls += [ExpressionWall('.1*(r-rc)^2',cutoff=1.4),
                  TabulatedWall((.2,.8,1.4),(.144,.036,0.),(.24,.12,0.))]
        h = 1e-5
        for (region,point),wall in product(cases(),walls):
            s = State((7,),(1.,),(point,),((0.,0.,0.),),radii=(.1,))
            p = RegionWall(region,wall,virial_mode='position')
            result = evaluate(s,[p],virial=True)
            for b in range(3):
                energies = []
                for sign in (-2,-1,1,2):
                    x = list(point)
                    x[b] += sign*h
                    energies.append(evaluate(replace(s,positions=(x,)),[p]).energy)
                gradient = (energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
                self.assertAlmostEqual(-gradient,result.forces[0][b],delta=3e-9)
            for k,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2),(1,0),(2,0),(2,1))):
                energies = []
                for sign in (-2,-1,1,2):
                    x = list(point)
                    x[b] += sign*h*point[a]
                    energies.append(evaluate(replace(s,positions=(x,)),[p]).energy)
                gradient = (energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
                self.assertAlmostEqual(-gradient,(result.virial+result.virial_lower)[k],delta=3e-8)

    def test_multiface_traction_selection_and_periodic_images(self):
        s = State((7,19),(1.,1.),((.5,.6,.7),(9.,9.,9.)),((0.,)*3,)*2)
        p = RegionWall(BlockRegion((0.,4.,0.,4.,0.,4.)),PlanarWall(method='harmonic',epsilon=.1,cutoff=1.),particles=(7,))
        r = evaluate(s,[p],virial=True)
        self.assertAlmostEqual(r.energy,.05)
        self.assertEqual(r.forces[1],(0.,)*3)
        for a,b in zip(r.virial,(.05,.048,.042,0.,0.,0.)):
            self.assertAlmostEqual(a,b)
        self.assertEqual(p.reaction_force(s),tuple(-v for v in r.forces[0]))
        self.assertEqual(evaluate(s,[replace(p,virial_mode='none')],virial=True).virial,(0.,)*6)
        cell = Cell((8.,9.,10.),(.2,.1,-.3))
        p = RegionWall(SphereRegion((4.,4.,4.),3.),PlanarWall(method='harmonic',epsilon=.1),particles=(7,),virial_mode='position')
        s = replace(s,cell=cell,positions=((6.,4.,4.),(2.,2.,2.)))
        first = evaluate(s,[p],virial=True)
        delta = cell.cartesian((1.,-1.,2.))
        moved = replace(s,positions=[tuple(a+b for a,b in zip(x,delta)) for x in s.positions])
        second = evaluate(moved,[p],virial=True)
        self.assertAlmostEqual(first.energy,second.energy,places=13)
        for a,b in zip(first.virial,second.virial):
            self.assertAlmostEqual(a,b,places=13)

    def test_domains_medial_axes_and_spec_roundtrip(self):
        for region,point in cases():
            p = RegionWall(region)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for region,point in ((SphereRegion(),(1.,0.,0.)),(SphereRegion(),(2.,0.,0.)),
                             (CylinderRegion(),(2.,0.,0.)),(BlockRegion(),(1.,0.,0.)),
                             (PlaneRegion(),(0.,0.,0.))):
            with self.assertRaisesRegex(ValueError,'allowed region'):
                region.contacts(point)
        for region in (SphereRegion(radius=1.),CylinderRegion(radius=1.)):
            s = State((7,),(1.,),((0.,0.,0.),),((0.,0.,0.),))
            with self.assertRaisesRegex(ValueError,'normal is undefined'):
                evaluate(s,[RegionWall(region,PlanarWall(method='harmonic'))])
            self.assertEqual(evaluate(s,[RegionWall(region,PlanarWall(cutoff=.5))]).energy,0.)
        for spec in (dict(shape='bad'),dict(shape='sphere',radius=0.),dict(shape='cylinder',axis='bad'),
                     dict(shape='plane',normal=(0.,)*3),dict(shape='block',bounds=(1.,0.)*3)):
            with self.assertRaises(ValueError):
                RegionWall(spec)
        with self.assertRaisesRegex(ValueError,'radial parameters only'):
            RegionWall(SphereRegion(),PlanarWall(position=1.))


@skipUnless(np is not None,'requires arrays extra')
class RegionRuns(TestCase):
    def test_points_spheres_ellipsoids_and_triclinic_restart(self):
        from matterweave import NoseHoover,TriclinicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        p = RegionWall(SphereRegion((4.,4.,4.),3.),ExpressionWall('.1*(r-rc)^2'),virial_mode='position')
        x,v = [(6.,4.2,4.1),(4.2,6.,4.1)],[(.1,.2,.3),(-.2,.1,-.1)]
        for finite,bath in product(({},dict(radii=[.2,.3],angular_velocities=np.ones((2,3))*.1),
                                    dict(semiaxes=[(.2,.3,.4)]*2,angular_momenta=np.ones((2,3))*.01)),
                                   ({},dict(nvt=NoseHoover(.2,.2)),dict(npt=TriclinicNPT(.2,.001,.2,1.)))):
            frames = list(periodic_md(x,v,Cell((8.,8.,8.)),potentials=[p],dt=.0001,steps=6,pressure=True,**bath,**finite))
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'restart.npz'
                save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','npt_rates','angular_velocities','angular_momenta'):
                        if getattr(a,name) is not None:
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy)
                    self.assertEqual(a.extended_energy,b.extended_energy)

    def test_nested_table_file_input_and_protocol_continuation(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        data = dict(version=1,positions=[(6.,4.2,4.1),(4.2,6.,4.1)],velocities=[(.1,0.,0.),(0.,.1,0.)],
            box=[8.,8.,8.],dt=.0001,potentials=[dict(style='region_wall',
                region=dict(shape='sphere',center=[4.,4.,4.],radius=3.),
                wall=dict(style='tabulated_wall',file='wall.dat',section='HARMONIC'))],
            stages=[dict(name='heat',steps=3,nvt=dict(temperature=.1,tdamp=.2)),
                    dict(name='pressure',steps=3,npt=dict(temperature=.1,pressure=.001,tdamp=.2,pdamp=1.))])
        with TemporaryDirectory() as tmp:
            source,table,checkpoint = Path(tmp)/'run.json',Path(tmp)/'wall.dat',Path(tmp)/'restart.npz'
            table.write_text('HARMONIC\nN 3\n\n1 .2 .529 .46\n2 1 .225 .3\n3 2.5 0 0\n')
            source.write_text(json.dumps(data))
            run = read_run(source)
            self.assertEqual(run.source_paths,(source.resolve(),table.resolve()))
            frames = list(run_protocol(run,pressure=True))
            save_checkpoint(checkpoint,frames[2])
            source.unlink()
            table.unlink()
            for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

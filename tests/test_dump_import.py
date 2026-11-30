"""Custom dump representations, origins, finite particles and persistence."""

from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,evaluate,iter_lammps_dump,read_lammps_dump
from matterweave.trajectory import write_dump_frame

try:
    import numpy as np
except ImportError:
    np = None


def sample(body='point'):
    extra = {}
    if body == 'sphere':
        extra = dict(radii=(.1,.2),angular_velocities=((.1,.2,.3),(-.1,.3,.2)))
    elif body == 'ellipsoid':
        extra = dict(semiaxes=((.1,.2,.3),(.2,.3,.4)),quaternions=((.9,.1,.2,.3),(.8,-.1,.2,.3)),
                     angular_momenta=((.1,.2,.3),(-.1,.3,.2)))
    return State((1,2),(1.,2.),((8.1,-4.7,.4),(1.1,.8,1.2)),((.01,.02,0.),(-.02,.01,.01)),
        Cell((4.,5.,6.),(.2,.1,.15)),step=17,types=(1,2),charges=(.1,-.1),**extra)


class CustomDump(TestCase):
    def test_native_roundtrip_stream_finite_particles_and_mass_override(self):
        for body in ('point','sphere','ellipsoid'):
            state = sample(body)
            stream = StringIO()
            for step in (17,23):
                s = replace(state,step=step)
                write_dump_frame(stream,s,evaluate(s,()).forces,s.cell.lengths)
            with TemporaryDirectory() as tmp:
                p = Path(tmp)/'dump'
                p.write_text(stream.getvalue())
                frames = list(iter_lammps_dump(p,mass_by_type=((1,1.),(2,2.))))
                self.assertEqual([f.state.step for f in frames],[17,23])
                actual = read_lammps_dump(p,frame=1,mass_by_type={1:1.,2:2.}).state
                self.assertEqual(actual,replace(state,step=23))
                with self.assertRaisesRegex(ValueError,'not present'):
                    read_lammps_dump(p,frame=2,mass_by_type=((1,1.),(2,2.)))
                with self.assertRaisesRegex(ValueError,'mass columns'):
                    read_lammps_dump(p)

    def test_all_coordinate_representations_tilted_bounds_origin_and_sort(self):
        cell,origin = Cell((4.,5.,6.),(-.4,.2,-.3)),(2.,-3.,.5)
        fractions = ((2.2,-1.7,.4),(.7,.6,-2.3))
        images = ((2,-2,0),(0,0,-3))
        for names,scaled,wrapped in ((('x','y','z'),False,True),(('xs','ys','zs'),True,True),
                                     (('xu','yu','zu'),False,False),(('xsu','ysu','zsu'),True,False)):
            xy,xz,yz = cell.tilts
            bounds = [(origin[0]+min(0.,xy,xz,xy+xz),origin[0]+cell.lengths[0]+max(0.,xy,xz,xy+xz),xy),
                      (origin[1]+min(0.,yz),origin[1]+cell.lengths[1]+max(0.,yz),xz),
                      (origin[2],origin[2]+cell.lengths[2],yz)]
            text = ['ITEM: TIMESTEP','31','ITEM: NUMBER OF ATOMS','2','ITEM: BOX BOUNDS xy xz yz pp pp pp']
            text += [' '.join(map(str,row)) for row in bounds]
            text += ['ITEM: ATOMS id type mass '+' '.join(names)+' ix iy iz']
            for i in (1,0):
                f = tuple(a-b for a,b in zip(fractions[i],images[i])) if wrapped else fractions[i]
                v = f if scaled else tuple(a+b for a,b in zip(cell.cartesian(f),origin))
                text += [' '.join(map(str,(i+1,i+1,1.+i,*v,*images[i])))]
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'dump'
                path.write_text('\n'.join(text)+'\n')
                imported = read_lammps_dump(path)
                override = read_lammps_dump(path,mass_by_type=((1,3.),(2,4.)))
            self.assertEqual(imported.origin,origin)
            for a,b in zip(imported.state.cell.lengths,cell.lengths):
                self.assertAlmostEqual(a,b,delta=1e-15)
            for actual,f in zip(imported.state.positions,fractions):
                for a,b in zip(actual,cell.cartesian(f)):
                    self.assertAlmostEqual(a,b,delta=4e-15)
            self.assertEqual(imported.state.ids,(1,2))
            self.assertEqual(imported.state.velocities,((0.,)*3,)*2)
            self.assertEqual(override.state.masses,(3.,4.))

    def test_malformed_columns_images_masses_and_truncation(self):
        text = 'ITEM: TIMESTEP\n0\nITEM: NUMBER OF ATOMS\n1\nITEM: BOX BOUNDS pp pp ff\n0 4\n0 5\n0 6\nITEM: ATOMS id mass x y z\n1 1 .2 .3 .4\n'
        variants = (text[:-7],text.replace('id mass x','id id x'),text.replace('1 1 .2','1 -1 .2'),
            text.replace('id mass x y z','id mass x y z vx').replace('.2 .3 .4','.2 .3 .4 0'),
            text.replace('id mass x y z','id mass x y z ix iy iz').replace('.2 .3 .4','.2 .3 .4 0 0 1'),
            text.replace('pp pp ff','abc origin'),text.replace('1 1 .2','1 1 nan'))
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'bad'
            for content in variants:
                p.write_text(content)
                with self.assertRaises(ValueError):
                    read_lammps_dump(p)
            p.write_text(text)
            for frame in (-1,False,1.2):
                with self.assertRaises(ValueError):
                    read_lammps_dump(p,frame=frame)


@skipUnless(np is not None,'requires arrays extra')
class Persistence(TestCase):
    def test_input_independent_protocol_continuation(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = sample()
        with TemporaryDirectory() as tmp:
            dump,source,path = (Path(tmp)/name for name in ('frame.dump','run.json','saved.npz'))
            with dump.open('w') as out:
                write_dump_frame(out,s,evaluate(s,()).forces,s.cell.lengths)
            source.write_text(json.dumps(dict(version=1,system=dict(format='lammps_dump',file=dump.name,
                mass_by_type=[[1,1.],[2,2.]]),potentials=dict(lennard_jones=dict(cutoff=1.9)),dt=.0001,
                stages=[dict(name='nve',steps=3),dict(name='nvt',steps=4,nvt=dict(temperature=.1,tdamp=.3))])))
            frames = list(run_protocol(read_run(source),pressure=True))
            source.unlink()
            dump.unlink()
            for split in (0,2,5):
                save_checkpoint(path,frames[split])
                actual = list(restart(path,steps=7-frames[split].step,pressure=True))
                self.assertEqual(len(actual),len(frames[split:]))
                for a,b in zip(actual,frames[split:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

"""General triclinic frames, vector rotations and source quaternion conventions."""

from dataclasses import replace
import json
from math import floor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,read_lammps_dump
from matterweave.rotation import matrix,multiply,quaternion,to_space
from tests.test_dump_import import sample

try:
    import numpy as np
except ImportError:
    np = None


def text_dump(state,coordinates='xu',*,basis=(.72,-.21,.43,.13),orientation_frame='restricted'):
    qbasis=quaternion(basis)
    origin=(.3,-.7,1.1)
    vectors=[to_space(qbasis,row) for row in state.cell.vectors]
    lines=['ITEM: TIMESTEP',str(state.step),'ITEM: NUMBER OF ATOMS',str(len(state.ids)),
        'ITEM: BOX BOUNDS abc origin '+' '.join('pp' if p else 'ff' for p in state.cell.periodic)]
    lines += [' '.join(format(v,'.17g') for v in (*row,o)) for row,o in zip(vectors,origin)]
    columns=['id','type','mass']+{'x':['x','y','z'],'xu':['xu','yu','zu'],
        'xs':['xs','ys','zs'],'xsu':['xsu','ysu','zsu']}[coordinates]+['ix','iy','iz','vx','vy','vz','q']
    if state.radii is not None:columns+=['radius','omegax','omegay','omegaz']
    if state.semiaxes is not None:columns+=['shapex','shapey','shapez','quatw','quati','quatj','quatk','angmomx','angmomy','angmomz']
    lines.append('ITEM: ATOMS '+' '.join(columns))
    for i,pid in enumerate(state.ids):
        fractional=state.cell.fractional(state.positions[i])
        images=tuple(floor(v) if periodic else 0 for v,periodic in zip(fractional,state.cell.periodic))
        wrapped=tuple(a-b for a,b in zip(fractional,images))
        if coordinates in ('xs','xsu'):
            position=wrapped if coordinates=='xs' else fractional
        else:
            native=state.cell.cartesian(wrapped) if coordinates=='x' else state.positions[i]
            position=tuple(a+b for a,b in zip(to_space(qbasis,native),origin))
        values=[pid,state.types[i],state.masses[i],*position,*images,*to_space(qbasis,state.velocities[i]),state.charges[i]]
        if state.radii is not None:values += [state.radii[i],*to_space(qbasis,state.angular_velocities[i])]
        if state.semiaxes is not None:
            q=state.quaternions[i]
            if orientation_frame=='general':q=multiply(qbasis,q)
            if not any(state.semiaxes[i]):q=(0.,)*4
            values += [*(2*a for a in state.semiaxes[i]),*q,*to_space(qbasis,state.angular_momenta[i])]
        lines.append(' '.join(format(v,'.17g') if isinstance(v,float) else str(v) for v in values))
    return '\n'.join(lines)+'\n'


class GeneralTriclinicSnapshots(TestCase):
    def assert_vectors_close(self,a,b,tolerance=2e-13):
        for first,second in zip(a,b):
            for x,y in zip(first,second):self.assertAlmostEqual(x,y,delta=tolerance)

    def test_all_positions_vectors_images_and_spin_types(self):
        mixed=sample('ellipsoid')
        mixed=replace(mixed,semiaxes=(mixed.semiaxes[0],(0.,)*3),angular_momenta=(mixed.angular_momenta[0],(0.,)*3))
        for state in (sample(),sample('sphere'),sample('ellipsoid'),mixed):
            for coordinates in ('x','xu','xs','xsu'):
                with TemporaryDirectory() as tmp:
                    path=Path(tmp)/'general.dump';path.write_text(text_dump(state,coordinates))
                    imported=read_lammps_dump(path)
                actual=imported.state
                self.assertEqual(imported.origin,(.3,-.7,1.1))
                self.assert_vectors_close(actual.cell.vectors,state.cell.vectors)
                self.assert_vectors_close(actual.positions,state.positions)
                self.assert_vectors_close(actual.velocities,state.velocities)
                self.assert_vectors_close(imported.source_to_native,tuple(zip(*matrix(quaternion((.72,-.21,.43,.13))))))
                self.assertEqual((actual.ids,actual.types,actual.charges,actual.masses),(state.ids,state.types,state.charges,state.masses))
                self.assertAlmostEqual(actual.kinetic_energy,state.kinetic_energy,delta=3e-12)
                if actual.radii is not None:self.assert_vectors_close(actual.angular_velocities,state.angular_velocities)
                if actual.semiaxes is not None:
                    self.assert_vectors_close(actual.angular_momenta,state.angular_momenta)
                    for q,r,axes in zip(actual.quaternions,state.quaternions,state.semiaxes):
                        if any(axes):self.assert_vectors_close(matrix(q),matrix(r))
                        else:self.assertEqual(q,(1.,0.,0.,0.))

    def test_explicit_general_quaternions_and_half_turn_rotations(self):
        s=sample('ellipsoid')
        for basis in ((1.,0.,0.,0.),(0.,1.,0.,0.),(0.,0.,1.,0.),(0.,0.,0.,1.),(.72,-.21,.43,.13)):
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'orientation.dump'
                path.write_text(text_dump(s,basis=basis,orientation_frame='general'))
                actual=read_lammps_dump(path,orientation_frame='general').state
            self.assert_vectors_close(actual.positions,s.positions)
            for q,r in zip(actual.quaternions,s.quaternions):self.assert_vectors_close(matrix(q),matrix(r))
        partial=replace(s,cell=Cell(s.cell.lengths,s.cell.tilts,(True,False,True)))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'partial.dump';path.write_text(text_dump(partial))
            actual=read_lammps_dump(path).state
        self.assertEqual(actual.cell.periodic,(True,False,True))

    def test_reject_singular_left_handed_and_bad_frame_option(self):
        lines=text_dump(sample()).splitlines()
        for vectors in (((0.,)*3,(1.,0.,0.),(0.,1.,0.)),
            ((1.,0.,0.),(2.,0.,0.),(0.,0.,1.)),((1.,0.,0.),(0.,1.,0.),(0.,0.,-1.)),
            ((1.,0.,0.),(0.,1.,0.),(1.,1.,0.))):
            altered=list(lines)
            altered[5:8]=[' '.join(map(str,(*row,0.))) for row in vectors]
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'bad.dump';path.write_text('\n'.join(altered)+'\n')
                with self.assertRaises(ValueError):read_lammps_dump(path)
        with self.assertRaisesRegex(ValueError,'orientation_frame'):
            read_lammps_dump('unused',orientation_frame='unknown')

    @skipUnless(np is not None,'requires arrays extra')
    def test_runfile_and_protocol_embed_canonical_frames(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s=sample('ellipsoid')
        with TemporaryDirectory() as tmp:
            root=Path(tmp);dump=root/'input.dump';source=root/'run.json'
            dump.write_text(text_dump(s,orientation_frame='general'))
            source.write_text(json.dumps(dict(version=1,system=dict(format='lammps_dump',file='input.dump',
                orientation_frame='general'),potentials=[],dt=.0001,
                stages=[dict(name='first',steps=3),dict(name='thermalize',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
            run=read_run(source)
            self.assert_vectors_close(run.state.positions,s.positions)
            frames=list(run_protocol(run));checkpoint=root/'restart.npz';save_checkpoint(checkpoint,frames[1])
            dump.unlink();source.unlink()
            for a,b in zip(restart(checkpoint,steps=5),frames[1:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.quaternions,b.quaternions)
                np.testing.assert_array_equal(a.angular_momenta,b.angular_momenta)


if __name__ == '__main__':
    import unittest
    unittest.main()

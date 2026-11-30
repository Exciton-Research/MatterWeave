"""Extended XYZ schema, metadata, rotated cells and independent continuation."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,iter_extxyz,read_extxyz,read_xyz

try:
    import numpy as np
except ImportError:
    np = None


SIMPLE = '2\nProperties=species:S:1:pos:R:3:mass:R:1:vel:R:3 Timestep=17 Time=0.017\nC 1 2 3 12 .1 .2 .3\nH 2.1 2 3 1 -.2 .1 0\n'


class ExtendedXYZReader(TestCase):
    def read(self,text,**options):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.xyz';path.write_text(text)
            return read_extxyz(path,**options)

    def test_declared_types_reordered_columns_ids_and_per_atom_masses(self):
        text = ('2\nProperties=id:I:1:tag:S:1:mass:R:1:pos:R:3:species:S:1:free:L:3:type:I:1:charge:R:1 '
                '"a key" = "a value with spaces" Stress=[[1,2,3],[4,5,6],[7,8,9]]\n'
                '9 "second atom" 13 2 3 4 C T false 1 7 -.4\n'
                '4 first 12 1 2 3 C F true 0 8 .4\n')
        data=self.read(text)
        self.assertEqual(data.state.ids,(4,9))
        self.assertEqual(data.state.types,(8,7))
        self.assertEqual(data.state.masses,(12.,13.))
        self.assertEqual(data.state.charges,(.4,-.4))
        self.assertEqual(data.state.positions,((1.,2.,3.),(2.,3.,4.)))
        self.assertEqual(data.properties['tag'],('first','second atom'))
        self.assertEqual(data.properties['free'],((False,True,False),(True,False,True)))
        self.assertIs(type(data.properties['id'][0]),int)
        self.assertIs(type(data.properties['mass'][0]),float)
        self.assertEqual(data.attributes['a key'],'a value with spaces')
        self.assertEqual(data.attributes['Stress'],'[[1,2,3],[4,5,6],[7,8,9]]')
        self.assertEqual(data.rows('Bonds'),())
        with self.assertRaises(TypeError):data.properties['tag']=()
        other=self.read(text,mass_by_element=(('C',14.),),type_by_element=(('C',3),))
        self.assertEqual((other.state.masses,other.state.types),((14.,14.),(3,3)))

    def test_rotated_lattice_momenta_and_file_basis_reference_forces(self):
        text = ('1\nLattice=[[0,4,0],[-5,0.5,0],[-0.3,-0.4,6]] pbc="T F T" '
                'Properties=species:S:1:pos:R:3:momenta:R:3:mass:R:1:forces:R:3\n'
                'H -2 1 3 -4 2 6 2 9 8 7\n')
        data=self.read(text)
        self.assertEqual(data.state.positions,((1.,2.,3.),))
        self.assertEqual(data.state.velocities,((1.,2.,3.),))
        self.assertEqual(data.state.cell,Cell((4.,5.,6.),(.5,-.4,.3),(True,False,True)))
        self.assertEqual(data.properties['forces'],((9.,8.,7.),))
        self.assertEqual(data.source_to_native,((0.,1.,0.),(-1.,0.,0.),(0.,0.,1.)))
        self.assertEqual(self.read(SIMPLE).state.step,17)
        self.assertIsNone(self.read(SIMPLE).state.cell)
        diagonal=SIMPLE.replace('Properties=','Lattice="4 5 6" Properties=')
        self.assertEqual(self.read(diagonal).state.cell,Cell((4.,5.,6.)))
        explicit=Cell((8.,9.,10.),periodic=(False,True,False))
        self.assertEqual(self.read(text,cell=explicit).state.cell,explicit)

    def test_multiple_frames_mapping_defaults_and_plain_xyz_stays_strict(self):
        without_mass='1\nProperties=pos:R:3:species:S:1 pbc="F F F"\n1d0 2E0 3 H\n'
        data=self.read(without_mass,mass_by_element=(('H',2.),))
        self.assertEqual(data.state.positions,((1.,2.,3.),))
        self.assertEqual(data.state.velocities,((0.,0.,0.),))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'frames.xyz';path.write_text(SIMPLE+'\n'+without_mass)
            frames=list(iter_extxyz(path,mass_by_element=(('H',2.),)))
            self.assertEqual(len(frames),2)
            streamed=list(iter_extxyz(path,mass_by_element=iter((('C',12.),('H',2.))),
                type_by_element=iter((('C',4),('H',7)))))
            self.assertEqual(streamed[1].state.masses,(2.,))
            self.assertEqual(streamed[1].state.types,(7,))
            self.assertEqual(read_extxyz(path,frame=1,mass_by_element=(('H',2.),)).state,frames[1].state)
            with self.assertRaisesRegex(ValueError,'selected frame'):
                read_extxyz(path,frame=2,mass_by_element=(('H',2.),))
            with self.assertRaises(ValueError):read_xyz(path,mass_by_element=(('C',12.),('H',1.)))
            path.write_text('1\nProperties=anything\nH 1 2 3\n')
            self.assertEqual(read_xyz(path,mass_by_element=(('H',1.),)).comment,'Properties=anything')

    def test_reject_incomplete_or_conflicting_declared_data(self):
        base='1\n{header}\n{row}\n'
        good='Properties=species:S:1:pos:R:3:mass:R:1'
        cases=[('plain comment','H 0 0 0'),
            (good+' Lattice="1 0 0 0 1 0 0 0 -1"','H 0 0 0 1'),
            (good+' Lattice="1 0 0 2 0 0 0 0 1"','H 0 0 0 1'),
            (good+' pbc="T F F"','H 0 0 0 1'),
            (good+' pbc="T F"','H 0 0 0 1'),
            (good+' foo=[1,2}','H 0 0 0 1'),
            (good+' foo=[1,2','H 0 0 0 1'),
            (good+' foo="unclosed','H 0 0 0 1'),
            (good+' foo=1 foo=2','H 0 0 0 1'),
            (good+' Timestep=-1','H 0 0 0 1'),
            (good,'H 0 0 nan 1'),(good,'H 0 0 1e999 1'),
            (good,'H 0 0 0 -1'),(good,'H 0 0 0 1 extra'),
            ('Properties=species:S:1:pos:R:3','H 0 0 0'),
            ('Properties=species:S:1:pos:R:2:mass:R:1','H 0 0 1'),
            (good+':species:S:1','H 0 0 0 1 H'),
            (good+':free:L:1','H 0 0 0 1 maybe'),
            (good+':id:I:1','H 0 0 0 1 1.0'),
            (good+':id:I:1','H 0 0 0 1 0'),
            (good+':vel:R:3:momenta:R:3','H 0 0 0 1 0 0 0 0 0 0')]
        for header,row in cases:
            with self.subTest(header=header,row=row),self.assertRaises(ValueError):
                self.read(base.format(header=header,row=row))
        for text in ('0\nempty\n','1\n',SIMPLE.replace('2\n','3\n',1),
            '2\n'+good+':id:I:1\nH 0 0 0 1 2\nH 1 0 0 1 2\n'):
            with self.assertRaises(ValueError):self.read(text)
        for frame in (-1,True,1.5):
            with self.assertRaises(ValueError):read_extxyz('unused',frame=frame)

    @skipUnless(np is not None,'requires arrays extra')
    def test_imported_protocol_retains_no_dependency_on_source_file(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            root=Path(tmp);xyz=root/'input.xyz';source=root/'run.json'
            xyz.write_text(SIMPLE)
            source.write_text(json.dumps(dict(version=1,system=dict(file=xyz.name,format='extxyz'),
                box=[8.,9.,10.],dt=.001,potentials=[dict(style='morse',depth=.2,alpha=1.,length=1.,cutoff=2.)],
                stages=[dict(name='free',steps=3),dict(name='thermal',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
            run=read_run(source)
            self.assertEqual(run.state.velocities,((.1,.2,.3),(-.2,.1,0.)))
            frames=list(run_protocol(run,pressure=True))
            checkpoint=root/'restart.npz';save_checkpoint(checkpoint,frames[2])
            xyz.unlink();source.unlink()
            for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                for name in ('positions','velocities','forces'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

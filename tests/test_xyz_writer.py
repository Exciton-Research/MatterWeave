#!/usr/bin/env python3
"""Plain XYZ streaming, source labels, coordinate-only imports and lifecycle."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,XYZWriter,write_xyz,read_xyz,iter_xyz

try:
    import numpy as np
except ImportError:
    np=None


class PlainXYZ(TestCase):
    def test_literal_default_numeric_labels_and_explicit_chemical_import(self):
        state=State((8,3),(12.,1.),((1.,2.,3.),(-.1,.2,.3)),((.1,.2,.3),)*2,step=7,types=(3,8))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'numeric.xyz';write_xyz(path,(state,));self.assertEqual(path.read_text(),'2\n Atoms. Timestep: 7\n3 1 2 3\n8 -0.10000000000000001 0.20000000000000001 0.29999999999999999\n')
            with self.assertRaises(ValueError):read_xyz(path,mass_by_element=(('C',12.),('H',1.)))
            path=Path(tmp)/'chemical.xyz';write_xyz(path,(state,),type_labels={3:'C',8:'H'});data=read_xyz(path,mass_by_element=(('C',12.),('H',1.)),type_by_element=(('C',3),('H',8)));self.assertEqual(data.state.positions,state.positions);self.assertEqual(data.state.types,state.types);self.assertEqual(data.state.ids,(1,2));self.assertEqual(data.state.velocities,((0.,)*3,)*2);self.assertEqual(data.comment,' Atoms. Timestep: 7');self.assertEqual(data.state.step,0)

    def test_variable_counts_explicit_time_and_uninterpreted_comments(self):
        a=State((0,),(1.,),((1.,2.,3.),),((0.,)*3,),step=3);b=State((0,1),(1.,)*2,((2.,3.,4.),(3.,4.,5.)),((0.,)*3,)*2,step=3)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'stream.xyz'
            with XYZWriter(path,type_labels={1:'H'}) as writer:writer.write(a,time=.125);writer.write(b,comment='Properties=not-an-extended-schema')
            rows=list(iter_xyz(path,mass_by_element=iter((('H',2.),)),type_by_element=iter((('H',9),)),cell=Cell((8.,)*3)));self.assertEqual([len(row.state.ids) for row in rows],[1,2]);self.assertEqual(rows[0].comment,' Atoms. Timestep: 3 Time: 0.125');self.assertEqual(rows[1].comment,'Properties=not-an-extended-schema');self.assertEqual(rows[1].state.masses,(2.,2.));self.assertEqual(rows[1].state.types,(9,9));self.assertEqual(rows[1].state.cell,Cell((8.,)*3))

    def test_selected_frame_keeps_legacy_mass_mapping_scope(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'selected.xyz';path.write_text('1\nfirst\nC 1 2 3\n1\nsecond\nH 2 3 4\n');data=read_xyz(path,frame=1,mass_by_element=(('H',2.),));self.assertEqual(data.elements,('H',));self.assertEqual(data.comment,'second')
            with self.assertRaises(ValueError):list(iter_xyz(path,mass_by_element=(('H',2.),)))

    def test_exclusive_open_invalid_first_frame_and_valid_prefix(self):
        state=State((0,),(1.,),((1.,2.,3.),),((0.,)*3,))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'new.xyz';writer=XYZWriter(path)
            with self.assertRaises(ValueError):writer.write(state,comment='bad\nline')
            self.assertFalse(path.exists());writer.write(state);before=path.read_bytes()
            with self.assertRaises(ValueError):writer.write(state,time=float('nan'))
            self.assertEqual(path.read_bytes(),before);writer.close();writer.close()
            with self.assertRaises(ValueError):writer.write(state)
            with self.assertRaises(FileExistsError):write_xyz(path,(state,))
            self.assertEqual(path.read_bytes(),before)
            empty=Path(tmp)/'empty.xyz'
            with self.assertRaises(ValueError):write_xyz(empty,())
            self.assertFalse(empty.exists())

    def test_source_custom_labels_bounds_and_invalid_streams(self):
        state=State((0,),(1.,),((1.,2.,3.),),((0.,)*3,),types=(3,))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'custom.xyz';write_xyz(path,(state,),type_labels={3:'bead_A'});self.assertEqual(path.read_text().splitlines()[-1],'bead_A 1 2 3')
            for params in (dict(type_labels={2:'H'}),dict(max_bytes=1)):
                target=root/'invalid.xyz'
                with self.assertRaises(ValueError):write_xyz(target,(state,),**params)
                self.assertFalse(target.exists())
            for params in (dict(type_labels={1:'bad name'}),dict(type_labels=((1,'A'),(1,'B'))),dict(max_atoms=0)):
                with self.assertRaises(ValueError):XYZWriter(path,**params)
            for text in ('0\nempty\n','1\n','1\ncomment\n','1\ncomment\nH 1 2 nan\n','1\ncomment\nH 1 2 3 extra\n'):
                path.write_text(text)
                with self.assertRaises(ValueError):list(iter_xyz(path,mass_by_element=(('H',1.),)))

    def test_stream_stays_lazy_and_selected_first_frame_ignores_later_error(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'lazy.xyz';path.write_text('1\nvalid\nH 1 2 3\nnot an atom count\n');stream=iter_xyz(path,mass_by_element=(('H',1.),));self.assertEqual(next(stream).state.positions,((1.,2.,3.),))
            with self.assertRaises(ValueError):next(stream)
            self.assertEqual(read_xyz(path,mass_by_element=(('H',1.),)).state.positions,((1.,2.,3.),))

    def test_cli_shared_element_option_and_missing_coverage_preserve_output(self):
        import json,os,subprocess,sys
        import matterweave
        from matterweave import read_extxyz
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'run.json';source.write_text(json.dumps(dict(version=1,positions=[[1.,2.,3.],[2.,2.,3.]],velocities=[[0.,0.,0.]]*2,masses=[12.,1.],types=[1,2],box=[8.,8.,8.],potentials=[],steps=0)));env=dict(os.environ);env['PYTHONPATH']=str(Path(matterweave.__file__).resolve().parent.parent)+os.pathsep+env.get('PYTHONPATH','');path=root/'chemical.xyz';args=[sys.executable,'-m','matterweave','--input',str(source),'--backend','python','--dump',str(path),'--dump-format','extxyz','--dump-elements','C','H'];done=subprocess.run(args,cwd=root,env=env,capture_output=True,text=True,timeout=60);self.assertEqual(done.returncode,0,done.stderr);self.assertEqual(read_extxyz(path).elements,('C','H'))
            for style,names in (('xyz',['C']),('lammps',['C','H']),('extxyz',['bead_A','H'])):
                target=root/(style+'-invalid.xyz');args=[sys.executable,'-m','matterweave','--input',str(source),'--backend','python','--dump',str(target),'--dump-format',style,'--dump-elements',*names];done=subprocess.run(args,cwd=root,env=env,capture_output=True,text=True,timeout=60);self.assertNotEqual(done.returncode,0);self.assertFalse(target.exists())

    def test_imported_elements_are_retained_without_inference(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.xyz';source.write_text('1\noriginal\nHe 1 2 3\n');data=read_xyz(source,mass_by_element=(('He',4.),));target=root/'output.xyz';write_xyz(target,(data,));self.assertEqual(target.read_text().splitlines()[-1],'He 1 2 3')

    def test_cli_numeric_and_explicit_elements_cadence(self):
        import json,os,subprocess,sys
        import matterweave
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'run.json';source.write_text(json.dumps(dict(version=1,positions=[[1.,2.,3.]],velocities=[[.1,.2,.3]],box=[8.,8.,8.],potentials=[],dt=.001,steps=7)));env=dict(os.environ);env['PYTHONPATH']=str(Path(matterweave.__file__).resolve().parent.parent)+os.pathsep+env.get('PYTHONPATH','')
            for names in (False,True):
                path=root/('chemical.xyz' if names else 'numeric.xyz');args=[sys.executable,'-m','matterweave','--input',str(source),'--backend','python','--dump',str(path),'--dump-format','xyz','--dump-every','3']+(['--dump-elements','H'] if names else []);done=subprocess.run(args,cwd=root,env=env,capture_output=True,text=True,timeout=60);self.assertEqual(done.returncode,0,done.stderr);lines=path.read_text().splitlines();self.assertEqual([int(lines[i+1].split()[-1]) for i in range(0,len(lines),3)],[0,3,6,7]);self.assertTrue(lines[2].startswith('H ' if names else '1 '))


@skipUnless(np is not None,'requires arrays extra')
class PlainXYZArrays(TestCase):
    def test_finite_particle_centers_only_and_tilted_coordinates(self):
        from matterweave.array_md import periodic_md
        from tests.test_projected_minimization import system
        for shape in ('point','sphere','body','mixed'):
            reference,state,spring=system(shape);state=replace(state,cell=Cell((8.,)*3,(.3,-.2,.1)));frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,charges=state.charges,radii=state.radii,angular_velocities=state.angular_velocities,semiaxes=state.semiaxes,quaternions=state.quaternions,angular_momenta=state.angular_momenta,potentials=[spring],dt=.0001,steps=2))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'frames.xyz';write_xyz(path,frames,type_labels={1:'C',2:'H'});rows=list(iter_xyz(path,mass_by_element=(('C',12.),('H',1.))))
                for data,frame in zip(rows,frames):np.testing.assert_array_equal(data.state.positions,frame.positions);self.assertIsNone(data.state.semiaxes);self.assertIsNone(data.state.radii)

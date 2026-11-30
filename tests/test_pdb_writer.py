#!/usr/bin/env python3
"""PDB coordinate fields, chemistry, connectivity and ensemble safety."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,PDBWriter,write_pdb,read_pdb

try:
    import numpy as np
except ImportError:
    np=None


def state():return State((8,3),(12.,1.),((1.23456,-.12356,3.),(-2.,4.,5.)),((.1,.2,.3),)*2,types=(1,2),charges=(.125,-.25),step=17)


class PDBCoordinates(TestCase):
    def test_literal_columns_sorted_owners_and_coordinate_only_defaults(self):
        s=state()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'snapshot.pdb';write_pdb(path,[s],type_elements={1:'C',2:'H'});lines=path.read_text().splitlines();self.assertTrue(all(len(line)==80 for line in lines));self.assertEqual(lines[0][:14],'MODEL        1');self.assertIn('STEP 17',lines[1]);self.assertEqual(lines[2][6:11],'    1');self.assertEqual(lines[2][12:16],' H  ');self.assertEqual(lines[2][76:80],' H  ')
            result=read_pdb(path,mass_by_element=(('C',12.),('H',1.)),type_by_element=(('C',1),('H',2))).state
            self.assertEqual(result.positions,((-2.,4.,5.),(1.235,-.124,3.)));self.assertEqual(result.types,(2,1));self.assertEqual(result.velocities,((0.,)*3,)*2);self.assertEqual(result.charges,(0.,0.));self.assertEqual(result.step,0);self.assertIsNone(result.cell)

    def test_models_and_preserved_serials_keep_duplicate_steps(self):
        s=state()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'models.pdb';write_pdb(path,[s,s,replace(s,positions=((2.,3.,4.),(-3.,4.,5.)),step=20)],preserve_ids=True)
            self.assertEqual(read_pdb(path,mass_by_element=(('X',1.),),model=2).state.ids,(3,8));self.assertEqual(read_pdb(path,mass_by_element=(('X',1.),),model=3).state.positions,((-3.,4.,5.),(2.,3.,4.)))
            with self.assertRaises(ValueError):read_pdb(path,mass_by_element=(('X',1.),),model=4)

    def test_residues_formal_charges_and_imported_metadata(self):
        s=replace(state(),charges=(2.,-1.));rows=(('A',-12,'B','LIG','CA'),('',9999,'','ION','CL'))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'metadata.pdb';write_pdb(path,[s],type_elements={1:'C',2:'Cl'},preserve_ids=True,formal_charges=True,residues=rows,bonds=((8,3),(3,8)))
            data=read_pdb(path,mass_by_element=(('C',12.),('Cl',35.)));self.assertEqual(data.state.charges,(-1.,2.));self.assertEqual(data.residues,(('', '9999','','ION','CL'),('A','-12','B','LIG','CA')));self.assertEqual(data.topology['Bonds'],((3,8,1),))
            other=Path(tmp)/'copy.pdb';write_pdb(other,[data],preserve_ids=True,formal_charges=True);copy=read_pdb(other,mass_by_element=(('C',12.),('Cl',35.)));self.assertEqual(copy,data)

    def test_redundant_connectivity_splits_more_than_four_neighbors(self):
        s=State(range(7),(1.,)*7,tuple((float(i),0.,0.) for i in range(7)),((0.,)*3,)*7)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'bonds.pdb';write_pdb(path,[s],bonds=tuple((0,i) for i in range(1,7)));lines=[row for row in path.read_text().splitlines() if row.startswith('CONECT')];self.assertEqual(len(lines),8)
            data=read_pdb(path,mass_by_element=(('X',1.),));self.assertEqual(data.topology['Bonds'],tuple((1,i+1,1) for i in range(1,7)))

    def test_crystal_fields_and_explicit_periodicity(self):
        from matterweave.coordinate_files import _crystal
        cell=Cell((4.,5.,6.),(.6,-.4,.3),(True,False,True));s=replace(state(),cell=cell)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'crystal.pdb';write_pdb(path,[s]);line=path.read_text().splitlines()[0];self.assertEqual(line[:6],'CRYST1');wanted=_crystal(line,cell.periodic);actual=read_pdb(path,mass_by_element=(('X',1.),),periodic=cell.periodic).state.cell;self.assertEqual(actual,wanted);self.assertLess(max(abs(a-b) for x,y in zip(actual.vectors,cell.vectors) for a,b in zip(x,y)),.001)
            self.assertEqual(read_pdb(path,mass_by_element=(('X',1.),)).state.cell.periodic,(False,)*3)

    def test_invalid_later_frame_preserves_complete_prefix_and_close(self):
        s=state()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'prefix.pdb';writer=PDBWriter(path);writer.write(s);prefix=path.read_bytes()
            for bad in (replace(s,types=(2,2)),replace(s,ids=(2,3)),replace(s,cell=Cell((8.,)*3)),replace(s,positions=((1e4,0.,0.),s.positions[1]))):
                with self.assertRaises(ValueError):writer.write(bad)
                self.assertEqual(path.read_bytes(),prefix)
            writer.write(replace(s,positions=((1.,2.,3.),s.positions[1])));writer.close();writer.close();self.assertEqual(read_pdb(path,mass_by_element=(('X',1.),),model=2).state.positions[1],(1.,2.,3.))
            with self.assertRaises(ValueError):writer.write(s)
            with self.assertRaises(FileExistsError):write_pdb(path,[s])

    def test_limits_validation_and_first_invalid_never_opens(self):
        s=state()
        with TemporaryDirectory() as tmp:
            for i,options in enumerate((dict(max_atoms=100000),dict(preserve_ids=1),dict(type_elements=((1,'Carbon'),)),dict(bonds=((0,0),)),dict(residues=((0,)*5,)*2))):
                path=Path(tmp)/('invalid'+str(i)+'.pdb')
                with self.assertRaises(ValueError):write_pdb(path,[s],**options)
                self.assertFalse(path.exists())
            for i,(bad,options) in enumerate(((s,dict(formal_charges=True)),(replace(s,ids=(0,3)),dict(preserve_ids=True)),(s,dict(type_elements={1:'C'})),(replace(s,cell=Cell((1e-5,5.,6.))),{}),(s,dict(bonds=((8,999),))),(s,dict(max_bytes=100)),(replace(s,positions=((-1000.,0.,0.),s.positions[1])),{}))):
                path=Path(tmp)/('bad'+str(i)+'.pdb')
                with self.assertRaises(ValueError):write_pdb(path,[bad],**options)
                self.assertFalse(path.exists())
            path=Path(tmp)/'empty.pdb'
            with self.assertRaises(ValueError):write_pdb(path,[])
            self.assertFalse(path.exists())
            writer=PDBWriter(Path(tmp)/'model-limit.pdb');writer._count=9999
            with self.assertRaises(ValueError):writer.write(s)
            writer.close()

    def test_cli_cadence_elements_and_public_exports(self):
        import contextlib,io,json,sys
        from unittest.mock import patch
        import matterweave
        from matterweave.__main__ import main
        self.assertTrue({'PDBWriter','write_pdb'}.issubset(matterweave.__all__))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'run.json';path=root/'cli.pdb';source.write_text(json.dumps(dict(version=1,positions=[[1.,2.,3.],[2.,3.,4.]],velocities=[[.1,0.,0.],[-.1,0.,0.]],types=[1,2],potentials=[],dt=.01,steps=3)))
            argv=['matterweave','--input',str(source),'--backend','python','--dump',str(path),'--dump-format','pdb','--dump-elements','C','H','--dump-every','2']
            with patch.object(sys,'argv',argv),contextlib.redirect_stdout(io.StringIO()):main()
            steps=[int(line.split()[-1]) for line in path.read_text().splitlines() if line.startswith('REMARK 250')];self.assertEqual(steps,[0,2,3]);data=read_pdb(path,mass_by_element=(('C',12.),('H',1.)),model=3);self.assertEqual(data.state.positions,((1.003,2.,3.),(1.997,3.,4.)))

    def test_cli_invalid_element_does_not_create_output(self):
        import contextlib,io,json,sys
        from unittest.mock import patch
        from matterweave.__main__ import main
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'run.json';path=root/'cli.pdb';source.write_text(json.dumps(dict(version=1,positions=[[1.,2.,3.]],velocities=[[0.,0.,0.]],potentials=[],steps=1)))
            argv=['matterweave','--input',str(source),'--backend','python','--dump',str(path),'--dump-format','pdb','--dump-elements','Carbon']
            with patch.object(sys,'argv',argv),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):main()
            self.assertFalse(path.exists())

    def test_field_boundary_rounding_and_no_geometry_mutation(self):
        s=replace(state(),positions=((-999.9994,9999.9994,0.),state().positions[1]))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'edges.pdb';write_pdb(path,[s]);data=read_pdb(path,mass_by_element=(('X',1.),));self.assertEqual(data.state.positions[1],(-999.999,9999.999,0.));self.assertEqual(s.charges,(.125,-.25))
            for value in (-999.9996,9999.9996):
                with self.assertRaises(ValueError):write_pdb(Path(tmp)/('overflow'+str(value)+'.pdb'),[replace(s,positions=((value,0.,0.),s.positions[1]))])


@skipUnless(np is not None,'requires arrays extra')
class PDBArrayCoordinates(TestCase):
    def test_all_shape_centers_and_static_geometry(self):
        from matterweave.array_md import periodic_md
        from tests.test_projected_minimization import system
        for shape in ('point','sphere','body','mixed'):
            reference,s,spring=system(shape);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,radii=s.radii,angular_velocities=s.angular_velocities,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=[spring],dt=.0001,steps=2))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'centers.pdb';write_pdb(path,frames)
                for index,frame in enumerate(frames,1):
                    data=read_pdb(path,mass_by_element=(('X',1.),),model=index);np.testing.assert_array_equal(data.state.positions,[[float(format(x,'.3f')) for x in row] for row in frame.positions]);self.assertIsNone(data.state.radii);self.assertIsNone(data.state.semiaxes)

    def test_cell_changes_are_rejected_before_append(self):
        from matterweave.array_md import periodic_md
        from matterweave import IsotropicNPT
        s=replace(state(),cell=Cell((8.,)*3));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[],npt=IsotropicNPT(.1,.001,.3,1.),dt=.001,steps=1))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'pressure.pdb'
            with PDBWriter(path) as writer:
                writer.write(frames[0]);before=path.read_bytes()
                with self.assertRaises(ValueError):writer.write(frames[1])
                self.assertEqual(path.read_bytes(),before)

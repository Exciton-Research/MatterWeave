#!/usr/bin/env python3
"""Literal GRO fields, row identity, scales, malformed records and CLI restart."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
import json

from matterweave import State,Cell,GROData,GROWriter,read_gro,iter_gro,write_gro

try:
    import numpy as np
except ImportError:
    np=None


LITERAL='literal t= 1.25\n2\n    7SOL     OW    0   0.125  -0.250   1.500  0.0100 -0.0200  0.0300\n    7SOL    HW1    0   0.225  -0.150   1.600  0.0400  0.0500 -0.0600\n2 3 4 0 0 .2 0 -.3 .4\n'
MASS=(('OW',16.),('HW1',1.))


def system():return State((4,9),(16.,1.),((.125,-.25,1.5),(.225,-.15,1.6)),((.01,-.02,.03),(.04,.05,-.06)),Cell((2.,3.,4.),(.2,-.3,.4)),types=(2,1))


class GROCoordinates(TestCase):
    def test_literal_fixed_fields_wrapped_serials_and_units(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'literal.gro';path.write_text(LITERAL);data=read_gro(path,mass_by_name=MASS,type_by_name=(('OW',2),('HW1',1)),length_scale=10.,velocity_scale=100.,periodic=(True,)*3);self.assertEqual(data.state.ids,(1,2));self.assertEqual(data.serials,(0,0));self.assertEqual(data.names,('OW','HW1'));self.assertEqual(data.residues,((7,'SOL'),)*2);self.assertEqual(data.state.masses,(16.,1.));self.assertEqual(data.state.cell,Cell((20.,30.,40.),(2.,-3.,4.)));self.assertEqual(data.state.positions[0],(1.25,-2.5,15.));self.assertEqual(data.state.velocities[0],(1.,-2.,3.));self.assertEqual(data.time,1.25);self.assertEqual(data.state.step,0)

    def test_imported_metadata_literal_export_and_row_identity(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'literal.gro';path.write_text(LITERAL);data=read_gro(path,mass_by_name=MASS);output=Path(tmp)/'again.gro';write_gro(output,[data]);lines=output.read_text().splitlines();self.assertEqual(lines[:4],LITERAL.splitlines()[:4]);self.assertEqual(read_gro(output,mass_by_name=MASS).state,data.state)
            with self.assertRaises(ValueError):
                with GROWriter(Path(tmp)/'bad-time.gro') as writer:writer.write(data,time=2.)
            writer=GROWriter(Path(tmp)/'reorder.gro');writer.write(system());before=writer.path.read_text()
            with self.assertRaisesRegex(ValueError,'owner order'):writer.write(replace(system(),ids=(9,4)))
            self.assertEqual(writer.path.read_text(),before);writer.close()

    def test_default_writer_fields_and_explicit_preserved_ids(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'default.gro'
            with GROWriter(path,type_names={2:'OW',1:'HW1'},residues=((7,'SOL'),)*2,preserve_ids=True) as writer:writer.write(system(),time=.5)
            lines=path.read_text().splitlines();self.assertEqual(lines[2],LITERAL.splitlines()[2][:15]+'    4'+LITERAL.splitlines()[2][20:]);self.assertEqual(lines[3][15:20],'    9');self.assertEqual(len(lines[2]),68);self.assertEqual(read_gro(path,mass_by_name=MASS).time,.5)

    def test_optional_velocities_zero_box_and_selected_frame_mapping(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'without.gro';write_gro(path,[replace(system(),cell=None)],velocities=False,type_names={1:'H',2:'O'});data=read_gro(path,mass_by_name=(('O',16.),('H',1.)));self.assertIsNone(data.state.cell);self.assertEqual(data.state.velocities,((0.,)*3,)*2)
            with self.assertRaises(ValueError):read_gro(path,mass_by_name=(('O',16.),('H',1.)),periodic=(True,)*3)
            path.write_text(path.read_text()+LITERAL);selected=read_gro(path,mass_by_name=MASS,frame=1);self.assertEqual(selected.names,('OW','HW1'))
            with self.assertRaises(ValueError):list(iter_gro(path,mass_by_name=MASS))
            self.assertEqual(len(list(iter_gro(path,mass_by_name=MASS+(('O',16.),('H',1.))))),2)

    def test_variable_precision_and_scale_round_trip(self):
        with TemporaryDirectory() as tmp:
            for precision in (1,3,6,12):
                path=Path(tmp)/('precision'+str(precision)+'.gro');write_gro(path,[system()],precision=precision,length_scale=10.,velocity_scale=.01,type_names={2:'OW',1:'HW1'});data=read_gro(path,mass_by_name=MASS,length_scale=10.,velocity_scale=.01,periodic=(True,)*3);self.assertEqual(data.state.cell,system().cell)
                for actual,wanted in zip(data.state.positions,system().positions):
                    for a,b in zip(actual,wanted):self.assertLessEqual(abs(a-b),.5*10**(-precision)*10+2e-15)
                for actual,wanted in zip(data.state.velocities,system().velocities):
                    for a,b in zip(actual,wanted):self.assertLessEqual(abs(a-b),.5*10**(-precision-1)*.01+2e-15)

    def test_writer_exclusive_prefix_safe_lifecycle_and_limits(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'trajectory.gro';writer=GROWriter(path);writer.write(system());prefix=path.read_text()
            for bad in (replace(system(),positions=((1e100,0.,0.),system().positions[1])),replace(system(),velocities=((1e100,0.,0.),system().velocities[1]))):
                with self.assertRaises(ValueError):writer.write(bad)
                self.assertEqual(path.read_text(),prefix)
            writer.close();writer.close()
            with self.assertRaises(ValueError):writer.write(system())
            with self.assertRaises(FileExistsError):write_gro(path,[system()])
            for options in (dict(max_atoms=1),dict(max_bytes=10),dict(length_scale=1e308)):
                output=Path(tmp)/('limit'+str(len(options))+str(options.get('max_bytes',''))+'.gro')
                with self.assertRaises(ValueError):write_gro(output,[replace(system(),cell=Cell((1e-300,)*3))],**options)
                self.assertFalse(output.exists())
            with self.assertRaises(ValueError):write_gro(Path(tmp)/'empty.gro',[])

    def test_reader_rejects_bad_columns_mixed_velocities_and_box(self):
        lines=LITERAL.splitlines();bad=[LITERAL.replace('2\n','bad\n',1),LITERAL.replace('0.125','nan  ',1),LITERAL.replace('  0.0100 -0.0200  0.0300','  0.0100',1),LITERAL.replace('    7SOL','abcdeSOL',1),'\n'.join(lines[:-1])+'\n',LITERAL.replace('2 3 4 0 0 .2 0 -.3 .4','2 3 4 1 0 .2 0 -.3 .4'),LITERAL.replace('2 3 4 0 0 .2 0 -.3 .4','2 nan 4'),LITERAL.replace('2 3 4 0 0 .2 0 -.3 .4','2 3 4 0'),LITERAL.replace('t= 1.25','t= nan'),LITERAL.replace('t= 1.25','t= 1.25 t= 2'),LITERAL.replace('  0.0100 -0.0200  0.0300','',1),LITERAL.replace('0.125','0.1250',1)]
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'bad.gro'
            for text in bad:
                path.write_text(text)
                with self.assertRaises(ValueError,msg=text):read_gro(path,mass_by_name=MASS)
            path.write_text(LITERAL)
            for options in (dict(max_atoms=1),dict(max_bytes=20),dict(frame=-1),dict(frame=2),dict(length_scale=0.),dict(velocity_scale=float('inf'))):
                with self.assertRaises(ValueError):read_gro(path,mass_by_name=MASS,**options)

    def test_crlf_maximum_title_and_per_frame_byte_bound(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'windows.gro';payload=('X'*1024+'\n'+LITERAL.split('\n',1)[1]).replace('\n','\r\n').encode('ascii');path.write_bytes(payload);self.assertEqual(len(read_gro(path,mass_by_name=MASS,max_bytes=len(payload)).comment),1024)
            with self.assertRaises(ValueError):read_gro(path,mass_by_name=MASS,max_bytes=len(payload)-1)

    def test_mapping_and_writer_parameter_validation(self):
        for options in (dict(precision=0),dict(precision=13),dict(precision=True),dict(type_names=((1,'TOOLONG'),)),dict(type_names=((1,'O'),(1,'H'))),dict(velocities=1),dict(preserve_ids=1),dict(length_scale=0.)):
            with self.assertRaises(ValueError):GROWriter('/tmp/unused-gro-validation',**options)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'literal.gro';path.write_text(LITERAL)
            for mapping in ((),(('OW',0.),('HW1',1.)),(('OW',16.),('OW',16.),('HW1',1.))):
                with self.assertRaises(ValueError):read_gro(path,mass_by_name=mapping)
            with self.assertRaises(ValueError):read_gro(path,mass_by_name=MASS,type_by_name=(('OW',2),))


@skipUnless(np is not None,'requires arrays extra')
class GROTrajectories(TestCase):
    def test_changing_cell_and_body_motion_export_only_centers(self):
        from matterweave import IsotropicNPT,ParticleSprings
        from matterweave.array_md import periodic_md
        state=replace(system(),ids=(0,1),positions=((.5,.5,.5),(1.5,1.5,1.5)),cell=Cell((4.,)*3));frames=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2,potentials=[ParticleSprings.from_state(state,stiffness=.1)],npt=IsotropicNPT(.1,.001,.3,1.),dt=.001,steps=4,pressure=True))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'npt.gro';write_gro(path,frames,precision=12,type_names={2:'OW',1:'HW1'});loaded=list(iter_gro(path,mass_by_name=MASS,periodic=(True,)*3));self.assertEqual(len(loaded),5)
            for data,frame in zip(loaded,frames):np.testing.assert_allclose(data.state.positions,frame.positions,rtol=0,atol=6e-13);np.testing.assert_allclose(data.state.velocities,frame.velocities,rtol=0,atol=6e-14);np.testing.assert_array_equal(data.state.cell.lengths,frame.settings.cell.lengths);self.assertIsNone(data.state.semiaxes)

    def test_runfile_deleted_source_and_cli_export_checkpoint(self):
        import contextlib,io,sys
        from unittest.mock import patch
        from matterweave.__main__ import main
        from matterweave.runfile import read_run
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave.array_md import periodic_md
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'initial.gro';source.write_text(LITERAL);path=root/'input.json';path.write_text(json.dumps(dict(version=1,system=dict(file=source.name,format='gro',mass_by_name=MASS,periodic=[True]*3),potentials=[],dt=.001,steps=4)));run=read_run(path);output=root/'output.gro';saved=root/'state.npz'
            with patch.object(sys,'argv',['matterweave','--input',str(path),'--backend','numpy','--dump',str(output),'--dump-format','gro','--dump-every','3','--checkpoint',str(saved)]),contextlib.redirect_stdout(io.StringIO()):main()
            loaded=list(iter_gro(output,mass_by_name=(('1',1.),('2',16.))));self.assertEqual(len(loaded),3);source.unlink();path.unlink();tail=list(restart(saved,steps=2));state=run.state;fresh=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,types=state.types,dt=run.dt,steps=6));np.testing.assert_array_equal(tail[-1].positions,fresh[-1].positions);np.testing.assert_array_equal(tail[-1].velocities,fresh[-1].velocities)

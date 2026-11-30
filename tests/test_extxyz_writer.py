#!/usr/bin/env python3
"""Extended XYZ export, native physical fields and exclusive streaming."""

from dataclasses import replace
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,ExtendedXYZWriter,write_extxyz,read_extxyz,iter_extxyz
from tests.test_projected_minimization import system

try:
    import numpy as np
except ImportError:
    np=None


class ExtendedExport(TestCase):
    def test_literal_declared_snapshot_and_optional_metadata(self):
        s=State((0,),(2.,),((1.,2.,3.),),((.1,.2,.3),),Cell((4.,5.,6.)),step=7,types=(3,),charges=(-.5,))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'atoms.xyz'
            with ExtendedXYZWriter(path,type_elements=((3,'Ar'),)) as writer:writer.write(s,forces=((1.,2.,3.),),time=.125,potential_energy=-2.,pressure=(1.,2.,3.,.1,.2,.3))
            lines=path.read_text().splitlines();self.assertEqual(lines[0],'1');self.assertIn('Lattice="4 0 0 0 5 0 0 0 6"',lines[1]);self.assertIn('Properties=species:S:1:id:I:1:type:I:1:mass:R:1:pos:R:3:vel:R:3:charge:R:1:forces:R:3',lines[1]);self.assertEqual(lines[2],'Ar 1 3 2 1 2 3 0.10000000000000001 0.20000000000000001 0.29999999999999999 -0.5 1 2 3');data=read_extxyz(path);self.assertEqual(data.state,replace(s,ids=(1,)));self.assertEqual(data.properties['forces'],((1.,2.,3.),));self.assertEqual(data.attributes['Time'],'0.125');self.assertEqual(data.attributes['Potential_energy'],'-2');self.assertEqual(tuple(map(float,data.attributes['Stress'].split())),(1.,.1,.2,.1,2.,.3,.2,.3,3.))

    def test_exact_native_geometry_every_shape_and_tilt_sign(self):
        with TemporaryDirectory() as tmp:
            for shape in ('point','sphere','body','mixed'):
                reference,s,_=system(shape);s=replace(s,cell=Cell((4.,5.,6.),(-.2,.1,-.15),(True,False,True)),step=13,charges=(.1,-.2,.3,-.4),charge_velocities=(.01,-.02,.03,-.04));path=Path(tmp)/(shape+'.xyz');write_extxyz(path,(s,));data=read_extxyz(path);self.assertEqual(data.state,replace(s,ids=(1,2,3,4)));self.assertEqual(data.elements,('X',)*4);self.assertEqual(data.run_fields()['charge_velocities'],list(s.charge_velocities))

    def test_variable_counts_cells_steps_and_preserved_sorted_ids(self):
        s=State((8,3),(1.,2.),((1.,2.,3.),(3.,2.,1.)),((.1,.2,.3),)*2,Cell((4.,5.,6.)),step=2)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'mixed.xyz'
            with ExtendedXYZWriter(path,preserve_ids=True) as writer:
                writer.write(s);writer.write(replace(s,cell=Cell((5.,6.,7.),(.3,.2,.1)),step=2));writer.write(State((10,),(3.,),((.1,.2,.3),),((0.,)*3,),step=19))
            rows=list(iter_extxyz(path));self.assertEqual([len(row.state.ids) for row in rows],[2,2,1]);self.assertEqual(rows[0].state.ids,(3,8));self.assertEqual(rows[0].state.positions,(s.positions[1],s.positions[0]));self.assertIsNone(rows[-1].state.cell);self.assertEqual(rows[-1].state.step,19)

    def test_optional_source_fields_require_explicit_missing_mass_mapping(self):
        s=State((0,1,2),(12.,1.,12.),((1.,2.,3.),(2.,2.,3.),(3.,2.,3.)),((.1,.2,.3),)*3,types=(1,2,1))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'lean.xyz'
            with ExtendedXYZWriter(path,type_elements={1:'C',2:'H'},velocities=False,forces=False,masses=False) as writer:writer.write(s,forces=((9.,9.,9.),)*3)
            with self.assertRaises(ValueError):read_extxyz(path)
            data=read_extxyz(path,mass_by_element=(('C',12.),('H',1.)));self.assertEqual(data.state.velocities,((0.,)*3,)*3);self.assertEqual(data.state.masses,s.masses);self.assertNotIn('forces',data.properties)

    def test_exclusive_open_validation_and_valid_prefix(self):
        s=State((0,),(1.,),((1.,2.,3.),),((.1,.2,.3),))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'new.xyz';writer=ExtendedXYZWriter(path)
            with self.assertRaises(ValueError):writer.write(s,forces=((float('nan'),0.,0.),))
            self.assertFalse(path.exists());writer.write(s);before=path.read_bytes()
            with self.assertRaises(ValueError):writer.write(s,pressure=(1.,2.))
            self.assertEqual(path.read_bytes(),before);writer.close();writer.close()
            with self.assertRaises(ValueError):writer.write(s)
            with self.assertRaises(FileExistsError):write_extxyz(path,(s,))
            self.assertEqual(path.read_bytes(),before)
            empty=Path(tmp)/'empty.xyz'
            with self.assertRaises(ValueError):write_extxyz(empty,())
            self.assertFalse(empty.exists())

    def test_limits_mappings_and_invalid_native_columns(self):
        s=State((0,),(1.,),((1.,2.,3.),),((0.,)*3,))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'limits.xyz'
            for params in (dict(preserve_ids=True),dict(type_elements={2:'Ar'}),dict(max_values=1),dict(max_bytes=1)):
                with self.assertRaises(ValueError):write_extxyz(path,(s,),**params)
                self.assertFalse(path.exists())
            for params in (dict(type_elements=((1,'bad'),)),dict(velocities=1),dict(forces=None),dict(max_atoms=0)):
                with self.assertRaises(ValueError):ExtendedXYZWriter(path,**params)
            for header in ('Matterweave_state=2 Properties=species:S:1:pos:R:3:mass:R:1','Matterweave_state=1 Properties=species:S:1:pos:R:3:mass:R:1:radius:R:1'):
                path.write_text('1\n'+header+'\nX 1 2 3 1'+(' .2' if 'radius' in header else '')+'\n')
                with self.assertRaises(ValueError):read_extxyz(path)

    def test_command_line_cadence_scalar_and_arrays(self):
        import json,os,subprocess,sys
        import matterweave
        with TemporaryDirectory() as tmp:
            root=Path(tmp);input_path=root/'run.json';input_path.write_text(json.dumps(dict(version=1,positions=[[1.,2.,3.]],velocities=[[.1,.2,.3]],masses=[2.],box=[4.,5.,6.],potentials=[],dt=.001,steps=13)));env=dict(os.environ);env['PYTHONPATH']=str(Path(matterweave.__file__).resolve().parent.parent)+os.pathsep+env.get('PYTHONPATH','')
            for backend in (('python','numpy') if np is not None else ('python',)):
                path=root/(backend+'.xyz');run=subprocess.run([sys.executable,'-m','matterweave','--input',str(input_path),'--backend',backend,'--dump',str(path),'--dump-format','extxyz','--dump-every','3'],cwd=root,env=env,capture_output=True,text=True,timeout=60);self.assertEqual(run.returncode,0,run.stderr);rows=list(iter_extxyz(path));self.assertEqual([row.state.step for row in rows],[0,3,6,9,12,13]);self.assertEqual(rows[-1].state.masses,(2.,));self.assertEqual(rows[-1].state.velocities,((.1,.2,.3),));self.assertEqual(float(rows[-1].attributes['Potential_energy']),0.)

    def test_literal_general_basis_rotates_native_body_and_spin(self):
        q=sqrt(.5)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'general.xyz';path.write_text('1\nMatterweave_state=1 Lattice="0 4 0 -5 .2 0 -.3 -.4 6" pbc="T F T" Properties=species:S:1:pos:R:3:mass:R:1:semiaxes:R:3:quat:R:4:angmom:R:3\nX -2 1 3 2 .2 .3 .4 '+format(q,'.17g')+' 0 0 '+format(q,'.17g')+' -.5 .4 .6\n');state=read_extxyz(path).state;self.assertEqual(state.positions,((1.,2.,3.),));self.assertEqual(state.cell,Cell((4.,5.,6.),(.2,-.4,.3),(True,False,True)));self.assertEqual(state.angular_momenta,((.4,.5,.6),));self.assertAlmostEqual(abs(state.quaternions[0][0]),1.,places=14)
            path.write_text('1\nProperties=species:S:1:pos:R:3:mass:R:1:radius:R:1\nX 1 2 3 2 .2\n');data=read_extxyz(path);self.assertIsNone(data.state.radii);self.assertEqual(data.properties['radius'],(.2,))


@skipUnless(np is not None,'requires arrays extra')
class ExtendedArrayExport(TestCase):
    def test_array_frame_fields_match_scalar_snapshot(self):
        from matterweave.array_md import periodic_md
        reference,s,spring=system('body');frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,potentials=[spring],dt=.0001,steps=2,pressure=True))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'frames.xyz';write_extxyz(path,frames);rows=list(iter_extxyz(path));self.assertEqual(len(rows),3)
            for data,frame in zip(rows,frames):
                np.testing.assert_array_equal(data.state.positions,frame.positions);np.testing.assert_array_equal(data.state.quaternions,frame.quaternions);np.testing.assert_array_equal(data.state.angular_momenta,frame.angular_momenta);np.testing.assert_array_equal(data.properties['forces'],frame.forces);self.assertEqual(float(data.attributes['Potential_energy']),frame.potential_energy)


    def test_deleted_body_input_protocol_preserves_duplicate_boundary_and_restart(self):
        import json,os,subprocess,sys
        import matterweave
        from matterweave import GroupTorqueDrive
        from matterweave.native import potential_spec
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        reference,state,spring=system('body')
        with TemporaryDirectory() as tmp:
            root=Path(tmp);xyz=root/'input.xyz';source=root/'run.json';write_extxyz(xyz,(state,));source.write_text(json.dumps(dict(version=1,system=dict(file=xyz.name,format='extxyz'),dt=.0001,potentials=[potential_spec(spring),potential_spec(GroupTorqueDrive((.001,-.002,.003)))],stages=[dict(name='free',steps=3),dict(name='thermal',steps=4,nvt=dict(temperature=.1,tdamp=.3))])));run=read_run(source);self.assertEqual(run.state.quaternions,state.quaternions);self.assertEqual(run.state.angular_momenta,state.angular_momenta)
            env=dict(os.environ);env['PYTHONPATH']=str(Path(matterweave.__file__).resolve().parent.parent)+os.pathsep+env.get('PYTHONPATH','');path=root/'protocol.xyz';completed=subprocess.run([sys.executable,'-m','matterweave','--input',str(source),'--backend','numpy','--dump',str(path),'--dump-format','extxyz','--dump-every','3'],cwd=root,env=env,capture_output=True,text=True,timeout=60);self.assertEqual(completed.returncode,0,completed.stderr);self.assertEqual([row.state.step for row in iter_extxyz(path)],[0,3,3,6,7]);xyz.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));saved=root/'phase.npz';save_checkpoint(saved,frames[2]);after=list(restart(saved,steps=None,pressure=True));self.assertEqual(len(after),len(frames[2:]))
            for a,b in zip(after,frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.quaternions,b.quaternions);self.assertEqual(a.pressure_tensor,b.pressure_tensor)

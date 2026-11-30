"""Source/native YAML schema, bounded parsing, physical columns and restart."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,YAMLWriter,write_yaml,read_yaml,iter_yaml
from tests.test_cfg_writer import state

try:
    import numpy as np
except ImportError:
    np=None


SOURCE='''---
creator: LAMMPS
timestep: 5
natoms: 2
units: lj
time: 0.5
boundary: [ p, p, p, p, p, p, ]
thermo:
  - keywords: [ Step, 'custom: energy', ]
  - data: [ 5, -0.25, ]
box:
  - [ 0, 2 ]
  - [ 0, 3 ]
  - [ 0, 4 ]
keywords: [ id, type, xs, ys, zs, ix, iy, iz, vx, vy, vz, q, fx, element, ]
data:
  - [ 2, 2, .25, .5, .75, -1, 0, 1, .1, .2, .3, -.2, .7, Si, ]
  - [ 1, 1, .5, .5, .5, 0, 0, 0, -.1, -.2, -.3, .2, -.7, H, ]
...
'''


class YAMLImport(TestCase):
    def test_actual_source_block_flow_schema_scaled_images_and_explicit_masses(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'source.yaml';path.write_text(SOURCE);data=read_yaml(path,mass_by_type={1:1.,2:28.});self.assertEqual(data.state.ids,(1,2));self.assertEqual(data.state.positions,((1.,1.5,2.),(-1.5,1.5,7.)));self.assertEqual(data.state.masses,(1.,28.));self.assertEqual(data.state.velocities,((-.1,-.2,-.3),(.1,.2,.3)));self.assertEqual(data.state.step,5);self.assertEqual(data.attributes,dict(creator='LAMMPS',units='lj',time=.5));self.assertEqual(data.properties['element'],('H','Si'));self.assertEqual(data.properties['fx'],(-.7,.7));self.assertEqual(data.thermo,{'Step':5,'custom: energy':-.25})
            with self.assertRaises(TypeError):data.properties['new']=()
            with self.assertRaises(ValueError):read_yaml(path)

    def test_json_flow_stream_frame_selection_large_exact_ids_and_reference_data(self):
        s=replace(state(),ids=(9007199254740993,9007199254740995))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'native.yaml'
            with YAMLWriter(path,preserve_ids=True) as writer:
                writer.write(s,forces=((1.,2.,3.),(-1.,-2.,-3.)));writer.write(replace(s,step=18))
            frames=list(iter_yaml(path));self.assertEqual(len(frames),2);self.assertEqual(frames[0].state.ids,s.ids);self.assertEqual(frames[0].properties['fx'],(1.,-1.));self.assertEqual(read_yaml(path,frame=1).state.step,18)
            for row,expected in zip(frames[0].state.positions,s.positions):
                for a,b in zip(row,expected):self.assertAlmostEqual(a,b,delta=2e-15)
            with self.assertRaises(ValueError):read_yaml(path,frame=2)
            for frame in (-1,True,1.):
                with self.assertRaises(ValueError):read_yaml(path,frame=frame)

    def test_body_sphere_charge_velocity_fields_and_run_file(self):
        from matterweave import ChargeDynamics,ChargeEquilibration
        from matterweave.native import potential_spec
        from matterweave.runfile import read_run
        s=replace(state(),semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2,charge_velocities=(.02,-.02))
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'body.yaml';write_yaml(path,[s]);data=read_yaml(path);self.assertEqual(data.state.semiaxes,s.semiaxes);self.assertEqual(data.state.quaternions,s.quaternions);self.assertEqual(data.state.angular_momenta,s.angular_momenta);self.assertEqual(data.state.charge_velocities,s.charge_velocities);self.assertEqual(data.run_fields()['charge_velocities'],[.02,-.02]);payload=dict(version=1,system=dict(file='body.yaml',format='yaml'),potentials=[potential_spec(ChargeDynamics(ChargeEquilibration(((1,-.4,3.),(2,.2,4.)),cutoff=1.)))],dt=.001,steps=1);source=root/'run.json';source.write_text(json.dumps(payload));run=read_run(source);self.assertEqual(run.state.semiaxes,s.semiaxes);self.assertEqual(run.state.charge_velocities,s.charge_velocities)
            sphere=replace(state(),radii=(.1,.2),angular_velocities=((.01,.02,.03),)*2);write_yaml(root/'sphere.yaml',[sphere]);data=read_yaml(root/'sphere.yaml');self.assertEqual(data.state.radii,sphere.radii);self.assertEqual(data.state.angular_velocities,sphere.angular_velocities)

    def test_bounded_schema_rejects_unsafe_unsupported_and_incomplete_documents(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'source.yaml';path.write_text(SOURCE)
            for kwargs in ({'max_atoms':1},{'max_values':2},{'max_columns':2},{'max_bytes':10},{'max_atoms':True}):
                with self.assertRaises(ValueError):read_yaml(path,mass_by_type={1:1.,2:28.},**kwargs)
            changes=[SOURCE.replace('natoms: 2','natoms: 3'),SOURCE.replace('natoms: 2','natoms: 2\nnatoms: 2'),SOURCE.replace('timestep: 5','timestep: -1'),SOURCE.replace('keywords: [ id, type, xs','keywords: [ id, id, xs'),SOURCE.replace('boundary: [ p, p','boundary: [ p, f'),SOURCE.replace('  - [ 0, 2 ]','  - [ 0 ]'),SOURCE.replace('...', ''),SOURCE.replace('creator: LAMMPS','creator: &anchor LAMMPS'),SOURCE.replace('Si,','*alias,'),SOURCE.replace('-.7, H','-.7, {mapping: H}'),SOURCE.replace('.25, .5, .75','nan, .5, .75')]
            for text in changes:
                invalid=Path(tmp)/'invalid.yaml';invalid.write_text(text)
                with self.assertRaises(ValueError):read_yaml(invalid,mass_by_type={1:1.,2:28.})
            s=state();native=Path(tmp)/'native.yaml';write_yaml(native,[s]);text=native.read_text()
            for invalid_text in (text.replace('"natoms":2','"natoms":true'),text.replace('"creator":"MatterWeave"','"creator":"A","creator":"B"'),text.replace('"natoms":2','"natoms":2,"unknown":1')):
                invalid=Path(tmp)/'invalid.yaml';invalid.write_text(invalid_text)
                with self.assertRaises(ValueError):read_yaml(invalid)


@skipUnless(np is not None,'NumPy is optional')
class YAMLImportedDynamics(TestCase):
    def test_deleted_yaml_and_run_file_preserve_complete_body_phase(self):
        from matterweave.runfile import read_run
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(state(),semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2)
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'body.yaml';write_yaml(path,[s]);payload=dict(version=1,system=dict(file='body.yaml',format='yaml'),potentials=[dict(style='zero_pair',cutoff=1.)],dt=.001,steps=5);source=root/'run.json';source.write_text(json.dumps(payload));run=read_run(source);path.unlink();source.unlink();s=run.state;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=run.potentials,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,dt=run.dt,steps=run.steps,pressure=True));checkpoint=root/'phase.npz';save_checkpoint(checkpoint,frames[2]);tail=list(restart(checkpoint,steps=3,pressure=True))
            for a,b in zip(tail,frames[2:]):
                for name in ('positions','velocities','forces','charges','quaternions','angular_momenta','torques'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

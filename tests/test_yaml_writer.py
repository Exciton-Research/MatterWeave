"""Source-schema YAML snapshots, precision, geometry and validated exclusive output."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,YAMLWriter,write_yaml
from tests.test_cfg_writer import state,frame_cell

try:
    import numpy as np
except ImportError:
    np=None


def documents(path):
    text=Path(path).read_text();result=[]
    for part in text.split('---\n')[1:]:
        assert part.endswith('...\n');result.append(json.loads(part[:-4]))
    return result


class YAMLFormat(TestCase):
    def test_source_schema_geometry_typed_identity_and_duplicate_steps(self):
        s=state(partial=True)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'out.yaml'
            with YAMLWriter(path,units='lj',preserve_ids=True) as writer:
                for _ in range(2):writer.write(s,forces=((1.,2.,3.),(-1.,-2.,-3.)),time=.25,potential_energy=-.5,pressure=(1.,2.,3.,4.,5.,6.))
            frames=documents(path);self.assertEqual(len(frames),2);self.assertEqual(frames[0],frames[1]);f=frames[0];self.assertEqual(f['creator'],'MatterWeave');self.assertEqual(f['boundary'],['p','p','f','f','p','p']);self.assertEqual(f['timestep'],17);self.assertEqual(f['time'],.25);self.assertEqual(f['units'],'lj');self.assertEqual(f['natoms'],2);self.assertEqual(f['box'],[[-.2,3.3],[0.,4.1],[0.,5.],[.3,-.2,.1]])
            columns=f['keywords'];self.assertEqual([row[0] for row in f['data']],[7,3]);self.assertTrue(all(isinstance(row[0],int) for row in f['data']));self.assertEqual(tuple(f['data'][0][3:6]),s.positions[0]);self.assertEqual(f['data'][0][columns.index('fy')],2.);thermo=dict(zip(f['thermo'][0]['keywords'],f['thermo'][1]['data']));self.assertEqual(thermo['PotEng'],-.5);self.assertEqual(thermo['Pyz'],6.)

    def test_body_sphere_charge_velocity_and_explicit_thermo_quoting(self):
        s=replace(state(),semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2,charge_velocities=(1e-200,-1e-200))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'body.yaml'
            with YAMLWriter(path) as writer:writer.write(s,thermo={'label: with [punctuation]':1e-200})
            f=documents(path)[0];columns=f['keywords'];self.assertIn('1.0e-200',path.read_text());self.assertEqual(f['data'][0][columns.index('qvelocity')],1e-200);self.assertEqual(f['data'][0][columns.index('shapex')],.2);self.assertEqual(f['thermo'][0]['keywords'],['label: with [punctuation]'])
            sphere=replace(state(),radii=(.1,.2),angular_velocities=((.01,.02,.03),)*2);path=Path(tmp)/'sphere.yaml';write_yaml(path,[sphere]);f=documents(path)[0];self.assertEqual(f['data'][1][f['keywords'].index('radius')],.2);self.assertEqual(f['data'][0][f['keywords'].index('omegaz')],.03)

    def test_validation_before_create_preserves_existing_and_completed_documents(self):
        s=state()
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'out.yaml';write_yaml(path,[s]);before=path.read_bytes()
            with self.assertRaises(FileExistsError):write_yaml(path,[s])
            self.assertEqual(before,path.read_bytes())
            with self.assertRaises(ValueError):write_yaml(root/'empty.yaml',[])
            for kwargs,frame in [({'max_atoms':1},s),({'max_values':1},s),({'max_bytes':10},s),({'preserve_ids':True},replace(s,ids=(0,1))),({},replace(s,cell=None))]:
                invalid=root/'invalid.yaml'
                with self.assertRaises(ValueError):write_yaml(invalid,[frame],**kwargs)
                self.assertFalse(invalid.exists())
            for options in ({'forces':((float('nan'),0.,0.),)*2},{'forces':((1.,),)*2},{'pressure':(1.,)},{'time':float('inf')},{'thermo':{'x':float('nan')}},{'thermo':{'x':1.},'potential_energy':1.}):
                invalid=root/'invalid.yaml'
                with self.assertRaises(ValueError):
                    with YAMLWriter(invalid) as writer:writer.write(s,**options)
                self.assertFalse(invalid.exists())
            with YAMLWriter(root/'partial.yaml') as writer:
                writer.write(s)
                with self.assertRaises(ValueError):writer.write(s,thermo={'bad\nname':1.})
            self.assertEqual(len(documents(root/'partial.yaml')),1)
            with self.assertRaises(ValueError):writer.write(s)
            for options in ({'units':'has spaces'},{'units':'\xff'},{'preserve_ids':1},{'max_atoms':0}):
                with self.assertRaises(ValueError):YAMLWriter(root/'invalid.yaml',**options)


@skipUnless(np is not None,'NumPy is optional')
class YAMLArrayFrames(TestCase):
    def test_dynamic_cells_body_torques_and_full_precision_rows(self):
        from matterweave import IsotropicNPT,ZeroPair
        from matterweave.array_md import periodic_md
        s=state(False);frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=[ZeroPair(1.)],semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2,npt=IsotropicNPT(.02,.001,.3,1.),dt=.001,steps=2,pressure=True))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'frames.yaml';write_yaml(path,frames);out=documents(path);self.assertEqual(len(out),3)
            for actual,expected in zip(out,frames):
                self.assertEqual([row[1] for row in actual['box']],list(frame_cell(expected).lengths));columns=actual['keywords'];np.testing.assert_array_equal([row[3:6] for row in actual['data']],expected.positions);np.testing.assert_array_equal([row[columns.index('tqx'):columns.index('tqx')+3] for row in actual['data']],expected.torques)

"""CFG identity, geometry, physical auxiliaries, bounded parsing and persisted runs."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,CFGWriter,write_cfg,read_cfg
from tests.test_cfg_writer import state

try:
    import numpy as np
except ImportError:
    np=None


class CFGImport(TestCase):
    def test_complete_source_display_roundtrip_and_sorted_identity(self):
        s=state();columns=('id','type','vx','vy','vz','q','fx','fy','fz')
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'out.cfg'
            with CFGWriter(path,type_elements={1:'H',2:'C'},preserve_ids=True,auxiliary=columns,unwrap=True) as writer:writer.write(s,forces=((1.,2.,3.),(-1.,-2.,-3.)))
            data=read_cfg(path,periodic=s.cell.periodic,unwrap=True);self.assertEqual(data.state.ids,(3,7));self.assertEqual(data.state.types,(1,2));self.assertEqual(data.state.masses,(1.008,12.011));self.assertEqual(data.elements,('H','C'));self.assertEqual(data.state.velocities,(s.velocities[1],s.velocities[0]));self.assertEqual(data.state.charges,(-.2,.2));self.assertEqual(data.properties['fx'],(-1.,1.));self.assertEqual(data.basic_length,10.);self.assertTrue(data.source_unwrapped)
            for actual,expected in zip(data.state.positions,reversed(s.positions)):
                for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,delta=4e-14)
            with self.assertRaises(TypeError):data.properties['new']=()
            self.assertEqual(data.rows('Bonds'),());self.assertEqual(data.run_fields()['types'],[1,2])
            display=read_cfg(path);self.assertEqual(display.state.cell.lengths,(30.,40.,50.));self.assertEqual(display.state.cell.periodic,(False,)*3)

    def test_grouped_species_blocks_explicit_types_basic_length_and_no_velocity_inference(self):
        s=replace(state(False),positions=((.3,.4,.5),(.6,.8,1.)))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'group.cfg';write_cfg(path,[replace(s,masses=(1.,1.),types=(1,1))],type_elements={1:'H'},auxiliary=());lines=path.read_text().splitlines();del lines[-3:-1];lines[1]='A = 2 Angstrom (basic length-scale)';path.write_text('\n'.join(lines)+'\n');data=read_cfg(path,type_by_element={'H':4},length_scale=.5,periodic=(True,False,True));self.assertEqual(data.state.types,(4,4));self.assertEqual(data.state.velocities,((0.,)*3,)*2);self.assertEqual(data.state.cell,s.cell.__class__(s.cell.lengths,periodic=(True,False,True)))
            for actual,expected in zip(data.state.positions,s.positions):
                for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,delta=3e-16)
            with self.assertRaises(ValueError):read_cfg(path,unwrap=True)
            with self.assertRaises(ValueError):read_cfg(path,type_by_element={'C':1})

    def test_finite_body_sphere_and_charge_velocity_fields_and_run_import(self):
        import json
        from matterweave.runfile import read_run
        from matterweave import ChargeDynamics,ChargeEquilibration
        from matterweave.native import potential_spec
        s=replace(state(),semiaxes=((.1,.2,.3),(.2,.3,.4)),quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2,charge_velocities=(.02,-.02));columns=('id','type','vx','vy','vz','q','shapex','shapey','shapez','quatw','quati','quatj','quatk','angmomx','angmomy','angmomz','qvelocity')
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'body.cfg';write_cfg(path,[s],auxiliary=columns);data=read_cfg(path,periodic=(True,)*3);self.assertEqual(data.state.semiaxes,s.semiaxes);self.assertEqual(data.state.quaternions,s.quaternions);self.assertEqual(data.state.angular_momenta,s.angular_momenta);self.assertEqual(data.state.charge_velocities,s.charge_velocities);self.assertEqual(data.run_fields()['charge_velocities'],[.02,-.02]);payload=dict(version=1,system=dict(file='body.cfg',format='cfg',periodic=[True]*3),potentials=[potential_spec(ChargeDynamics(ChargeEquilibration(((1,-.4,3.),(2,.2,4.)),cutoff=1.)))],dt=.001,steps=1);(root/'input.json').write_text(json.dumps(payload));run=read_run(root/'input.json');self.assertEqual(run.state.semiaxes,s.semiaxes);self.assertEqual(run.state.charge_velocities,s.charge_velocities)
            sphere=replace(state(),radii=(.1,.2),angular_velocities=((.01,.02,.03),)*2);write_cfg(root/'sphere.cfg',[sphere],auxiliary=('radius','omegax','omegay','omegaz'));restored=read_cfg(root/'sphere.cfg');self.assertEqual(restored.state.radii,sphere.radii);self.assertEqual(restored.state.angular_velocities,sphere.angular_velocities)

    def test_malformed_headers_counts_physical_vectors_and_bounds(self):
        s=state()
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'valid.cfg';write_cfg(path,[s]);original=path.read_text()
            changes=[original.replace('Number of particles = 2','Number of particles = 3'),original+'1 2 3\n',original.replace('H0(1,2) = 0','H0(1,2) = 1'),original.replace('H0(1,2)','H0(1,1)'),original.replace('.NO_VELOCITY.','Transform(1,1) = 1'),original.replace('auxiliary[0]','auxiliary[7]'),original.replace('auxiliary[1] = type','auxiliary[1] = id'),original.replace('auxiliary[2] = vx','auxiliary[2] = unknown'),original.replace('12.010999999999999','nan'),original.replace('A = 1','A = -1'),original.replace('entry_count = 9','entry_count = 99999999')]
            for text in changes:
                invalid=Path(tmp)/'invalid.cfg';invalid.write_text(text)
                with self.assertRaises(ValueError):read_cfg(invalid)
            for kwargs in ({'max_atoms':1},{'max_values':2},{'max_columns':2},{'max_bytes':10},{'periodic':[1,1,1]},{'unwrap':1},{'length_scale':0},{'type_by_element':{'C':1}}):
                with self.assertRaises(ValueError):read_cfg(path,**kwargs)
            invalid=Path(tmp)/'invalid.cfg';invalid.write_bytes(original.encode()+b'\xff')
            with self.assertRaises(ValueError):read_cfg(invalid)


@skipUnless(np is not None,'NumPy is optional')
class CFGImportedDynamics(TestCase):
    def test_deleted_cfg_and_run_inputs_preserve_body_checkpoint(self):
        import json
        from matterweave.array_md import periodic_md
        from matterweave.runfile import read_run
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(state(),positions=((.3,.4,.5),(.6,.8,1.)),semiaxes=((.1,.2,.3),)*2,quaternions=((1.,0.,0.,0.),)*2,angular_momenta=((.001,.002,.003),)*2)
        with TemporaryDirectory() as tmp:
            root=Path(tmp);cfg=root/'body.cfg';columns=('id','type','vx','vy','vz','q','shapex','shapey','shapez','quatw','quati','quatj','quatk','angmomx','angmomy','angmomz');write_cfg(cfg,[s],auxiliary=columns);payload=dict(version=1,system=dict(file='body.cfg',format='cfg',periodic=[True]*3),potentials=[dict(style='zero_pair',cutoff=1.)],dt=.001,steps=5);path=root/'run.json';path.write_text(json.dumps(payload));run=read_run(path);cfg.unlink();path.unlink();s=run.state;frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=run.potentials,dt=run.dt,steps=run.steps,semiaxes=s.semiaxes,quaternions=s.quaternions,angular_momenta=s.angular_momenta,pressure=True));checkpoint=root/'phase.npz';save_checkpoint(checkpoint,frames[2]);tail=list(restart(checkpoint,steps=3,pressure=True))
            for a,b in zip(tail,frames[2:]):
                for name in ('positions','velocities','forces','quaternions','angular_momenta','torques','charges'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

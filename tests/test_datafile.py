"""Existing LAMMPS systems imported into independent native simulations."""

from dataclasses import replace
import json
from math import pi
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Coulomb,TypedAngles,TypedBonds,TypedDihedrals,evaluate,read_lammps_data)
from matterweave.runfile import read_run

try:
    import numpy as np
except ImportError:
    np = None


FULL = '''Point-particle import test

4 atoms
3 bonds
2 angles
1 dihedrals
1 impropers
2 atom types
2 bond types
1 angle types
1 dihedral types
1 improper types
-2 6 xlo xhi
1 9 ylo yhi
-1 7 zlo zhi
1 -.5 .6 xy xz yz

Masses

1 1
2 2

Atoms # full

17 9 1 1 -1 2.8 .1 0 0 0
4 9 2 -1 -.9 2 0 0 0 0
61 9 1 .5 .2 2.1 0 0 0 0
3 9 2 -.5 .4 2.9 .7 1 -1 0

Velocities

61 0 0 .1
17 .1 0 0
3 -.1 0 0
4 0 .1 0

Bonds

1 1 17 4
2 2 4 61
3 1 61 3

Angles

1 1 17 4 61
2 1 4 61 3

Dihedrals

1 1 17 4 61 3

Impropers

1 1 17 4 61 3

Bond Coeffs # harmonic

1 15 .9
2 30 1.1

Angle Coeffs # harmonic

1 4 110

Dihedral Coeffs # opls

1 .1 .2 .3 .4
'''


def configuration():
    return dict(version=1,system=dict(file='molecule.data'),
        potentials=[dict(style='typed_bonds',topology='system',lammps_coefficients='harmonic'),
                    dict(style='typed_angles',topology='system',lammps_coefficients='harmonic'),
                    dict(style='typed_dihedrals',topology='system',lammps_coefficients='opls'),
                    dict(style='coulomb',cutoff=3)],
        special_bonds=dict(coul=[0,0,.5],bonds='system'),dt=.001,steps=8)


class Reader(TestCase):
    def read(self,text,**kwargs):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'system.data'
            path.write_text(text)
            return read_lammps_data(path,**kwargs)

    def test_full_identity_images_and_coefficient_conventions(self):
        imported = self.read(FULL)
        state = imported.state
        self.assertEqual(state.ids,(3,4,17,61))
        self.assertEqual(state.charges,(-.5,-1.,1.,.5))
        self.assertEqual(state.masses,(2.,2.,1.,1.))
        self.assertEqual(imported.molecule_ids,(9,9,9,9))
        self.assertEqual(imported.origin,(-2,1,-1))
        for actual,expected in zip(state.positions[0],(9.4,-6.1,1.7)):
            self.assertAlmostEqual(actual,expected,places=14)
        self.assertEqual(state.velocities[0],(-.1,0,0))
        self.assertEqual(imported.rows('Bonds'),((2,1,1),(1,3,2),(3,0,1)))
        self.assertEqual(imported.rows('Bonds',[2]),((1,3,2),))
        self.assertEqual(imported.typed_coefficients('Bonds','harmonic'),((1,30.,.9),(2,60.,1.1)))
        self.assertAlmostEqual(imported.typed_coefficients('Angles','harmonic')[0][2],110*pi/180)

    def test_atomic_charge_molecular_and_missing_velocities(self):
        header = 'system\n2 atoms\n2 atom types\n0 8 xlo xhi\n0 8 ylo yhi\n0 8 zlo zhi\n'
        for style,rows,charges,molecules in (
            ('atomic','5 1 1 2 3\n9 2 2 3 4',(0.,0.),(0,0)),
            ('charge','5 1 .5 1 2 3\n9 2 -.5 2 3 4',(.5,-.5),(0,0)),
            ('molecular','5 3 1 1 2 3\n9 7 2 2 3 4',(0.,0.),(3,7))):
            data = header+f'\nAtoms # {style}\n\n{rows}\n'
            imported = self.read(data,mass_by_type=[(1,1),(2,2)])
            self.assertEqual(imported.state.charges,charges)
            self.assertEqual(imported.molecule_ids,molecules)
            self.assertEqual(imported.state.velocities,((0,0,0),(0,0,0)))
        with self.assertRaisesRegex(ValueError,'atom_style'):
            self.read(header+'Atoms\n5 1 1 2 3\n9 2 2 3 4',mass_by_type=[(1,1),(2,2)])

    def test_reject_incomplete_or_inconsistent_systems(self):
        bad = [FULL.replace('4 atoms','5 atoms'),FULL.replace('3 bonds','4 bonds'),
               FULL.replace('4 9 2 -1','17 9 2 -1'),FULL.replace('3 1 61 3','3 1 61 999'),
               FULL.replace('1 1\n2 2','1 -1\n2 2'),FULL.replace('61 0 0 .1\n',''),
               FULL.replace('3 bonds','3 bonds\nBodies'),FULL+'\nEllipsoids\n',
               FULL.replace('1 -.5 .6 xy xz yz','1 0 0 avec'),
               FULL.replace('4 0 .1 0','4 0 nan 0')]
        for index,text in enumerate(bad):
            with self.subTest(case=index), self.assertRaises(ValueError):
                self.read(text)
        with self.assertRaisesRegex(ValueError,'image flags'):
            self.read(FULL,periodic=[True,False,True])
        with self.assertRaisesRegex(ValueError,'conflicts'):
            self.read(FULL,atom_style='charge')

    def test_runfile_expands_topology_and_compares_native_energy(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/'molecule.data').write_text(FULL)
            path = directory/'run.json'
            path.write_text(json.dumps(configuration()))
            run = read_run(path)
            imported = read_lammps_data(directory/'molecule.data')
            # Independent serial topology uses the original atom IDs, while
            # run-file topology uses dense particle rows.
            terms = [TypedBonds(imported.topology['Bonds'],imported.typed_coefficients('Bonds','harmonic')),
                     TypedAngles(imported.topology['Angles'],imported.typed_coefficients('Angles','harmonic')),
                     TypedDihedrals(imported.topology['Dihedrals'],imported.typed_coefficients('Dihedrals','opls'))]
            actual = evaluate(run.state,run.potentials[:3],virial=True)
            expected = evaluate(imported.state,terms,virial=True)
            self.assertEqual(actual,expected)
            self.assertEqual(run.potentials[-1].special_bonds.bonds,((0,3),(1,2),(1,3)))

    def test_select_topology_types_and_require_explicit_coefficient_style(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/'molecule.data').write_text(FULL)
            path = directory/'run.json'
            data = configuration()
            data.pop('special_bonds')
            data['potentials'] = [dict(style='bonds',topology=dict(types=[2]),stiffness=3,length=1)]
            path.write_text(json.dumps(data))
            self.assertEqual(read_run(path).potentials[0].bonds,((1,3),))
            data['potentials'][0]['lammps_coefficients'] = 'harmonic'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'typed potential'):
                read_run(path)

    def test_lj_coefficient_import_and_type_mixing(self):
        from matterweave import LennardJonesMixture
        for section,rows,expected in (
            ('Pair Coeffs','1 .5 1\n2 .2 1.2',[(1,1,.5,1.,2.5),(2,2,.2,1.2,2.5)]),
            ('PairIJ Coeffs','1 1 .5 1 2.4\n1 2 .3 1.1 2.3\n2 2 .2 1.2 2.2',
             [(1,1,.5,1.,2.4),(1,2,.3,1.1,2.3),(2,2,.2,1.2,2.2)])):
            with TemporaryDirectory() as tmp:
                directory = Path(tmp)
                source = directory/'molecule.data'
                source.write_text(FULL+f'\n{section}\n\n{rows}\n')
                config = dict(version=1,system=dict(file='molecule.data'),potentials=[
                    dict(style='lennard_jones_mixture',lammps_coefficients='lj/cut',cutoff=2.5,mix='arithmetic')])
                path = directory/'run.json'
                path.write_text(json.dumps(config))
                actual = read_run(path)
                expected = evaluate(actual.state,[LennardJonesMixture(expected,mix='arithmetic')])
                self.assertEqual(evaluate(actual.state,actual.potentials),expected)

    def test_charmm_coefficients_and_weighted_topology_import(self):
        from matterweave import CharmmDihedrals,CharmmLennardJones,TypedImpropers,UreyBradleyAngles
        data = FULL.replace('1 4 110','1 4 110 .7 1.6').replace('1 .1 .2 .3 .4','1 .8 2 180 .5')
        data += '\nPair Coeffs\n\n1 .5 1 .2 .9\n2 .3 1.1 .1 .95\n\nImproper Coeffs\n\n1 5 0\n'
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/'molecule.data').write_text(data)
            spec = dict(version=1,system=dict(file='molecule.data'),
                potentials=[dict(style='charmm_lj',lammps_coefficients='lj/charmm',inner=1.,cutoff=3.),
                    dict(style='urey_bradley_angles',topology='system',lammps_coefficients='charmm'),
                    dict(style='charmm_dihedrals',topology='system',lammps_coefficients='charmm'),
                    dict(style='typed_impropers',topology='system',lammps_coefficients='harmonic')],
                special_bonds=dict(lj=[0,0,0],coul=[0,0,0],bonds='system'))
            path = directory/'run.json'
            path.write_text(json.dumps(spec))
            run = read_run(path)
            pair,angle,torsion,improper = run.potentials
            self.assertIsInstance(pair,CharmmLennardJones)
            self.assertIsInstance(angle,UreyBradleyAngles)
            self.assertIsInstance(torsion,CharmmDihedrals)
            self.assertIsInstance(improper,TypedImpropers)
            self.assertEqual(angle.coefficients,((1,8.,110*pi/180,1.4,1.6),))
            self.assertEqual(torsion.coefficients,((1,.8,2,pi,.5),))
            self.assertEqual(torsion.pair_coefficients,pair.coefficients)
            self.assertEqual(improper.coefficients,((1,10.,0.),))
            self.assertTrue(isinstance(evaluate(run.state,run.potentials).energy,float))


@skipUnless(np is not None,'requires arrays extra')
class Execution(TestCase):
    def test_checkpoint_cannot_replace_imported_source_or_alias(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory/'molecule.data'
            source.write_text(FULL)
            path = directory/'run.json'
            path.write_text(json.dumps(configuration()))
            alias = directory/'alias.data'
            alias.hardlink_to(source)
            for destination in (source,alias):
                result = subprocess.run([sys.executable,'-m','matterweave','--input',str(path),
                    '--backend','numpy','--checkpoint',str(destination)],capture_output=True,text=True,timeout=20)
                self.assertNotEqual(result.returncode,0)
                self.assertIn('imported system and potential files',result.stderr)
                self.assertEqual(source.read_text(),FULL)
                self.assertEqual(result.stdout,'')

    def test_imported_protocol_survives_source_file_removal(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            source = directory/'molecule.data'
            source.write_text(FULL)
            config = configuration()
            config.pop('steps')
            config['stages'] = [dict(name='first',steps=4),dict(name='second',steps=4)]
            path = directory/'run.json'
            path.write_text(json.dumps(config))
            run = read_run(path)
            self.assertNotIn('system',run.protocol)
            full = list(run_protocol(run,pressure=True))
            checkpoint = directory/'run.npz'
            save_checkpoint(checkpoint,full[2])
            source.unlink()
            actual = list(restart(checkpoint,steps=6,pressure=True))
            self.assertEqual(len(actual),len(full[2:]))
            for first,second in zip(actual,full[2:]):
                np.testing.assert_array_equal(first.positions,second.positions)
                np.testing.assert_array_equal(first.forces,second.forces)

    def test_imported_cli_mesh_run_and_restart(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory/'molecule.data').write_text(FULL)
            config = configuration()
            config['potentials'][-1] = dict(style='pppm',mesh=[24]*3,order=6)
            path = directory/'run.json'
            path.write_text(json.dumps(config))
            checkpoint = directory/'run.npz'
            command = [sys.executable,'-m','matterweave','--input',str(path),'--backend','numpy',
                       '--checkpoint',str(checkpoint),'--pressure']
            result = subprocess.run(command,capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertEqual(len(result.stdout.splitlines()),10)
            (directory/'molecule.data').unlink()
            result = subprocess.run([sys.executable,'-m','matterweave','--resume',str(checkpoint),'--steps','2'],
                                    capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr)

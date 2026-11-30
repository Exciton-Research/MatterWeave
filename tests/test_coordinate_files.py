"""PDB/XYZ parsing, explicit metadata, source topology and embedded input."""

import json
from math import cos,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,read_pdb,read_xyz

try:
    import numpy as np
except ImportError:
    np = None


def atom(serial,element,position,*,alt='',charge='',name='CA'):
    row = [' ']*80
    def put(first,last,value):
        row[first:last] = value.ljust(last-first)[:last-first]
    put(0,6,'HETATM')
    put(6,11,f'{serial:5d}')
    put(12,16,name)
    put(16,17,alt)
    put(17,20,'MOL')
    put(21,22,'A')
    put(22,26,'   1')
    for first,value in zip((30,38,46),position):
        put(first,first+8,f'{value:8.3f}')
    put(54,60,'  1.00')
    put(60,66,'  0.00')
    put(76,78,element.rjust(2))
    put(78,80,charge)
    return ''.join(row)+'\n'


def crystal(a=8.,b=9.,c=10.,alpha=90.,beta=90.,gamma=90.):
    return f'CRYST1{a:9.3f}{b:9.3f}{c:9.3f}{alpha:7.2f}{beta:7.2f}{gamma:7.2f} P 1           1\n'


class CoordinateReaders(TestCase):
    def test_xyz_frames_explicit_mass_types_and_open_cell(self):
        text = '2\nfirst\nC 1 2 3\nH 2 2 3\n\n2\nsecond\nC 1.1 2 3\nH 2.2 2 3\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'molecule.xyz'
            path.write_text(text)
            a = read_xyz(path,mass_by_element=(('C',12.),('H',1.)))
            b = read_xyz(path,mass_by_element=(('C',12.),('H',1.)),frame=1,
                         type_by_element=(('C',4),('H',7)),cell=Cell((8.,)*3))
        self.assertIsNone(a.state.cell)
        self.assertNotIn('box',a.run_fields())
        self.assertEqual(a.elements,('C','H'))
        self.assertEqual(a.state.masses,(12.,1.))
        self.assertEqual(a.state.types,(1,2))
        self.assertEqual(b.state.types,(4,7))
        self.assertEqual(b.state.positions,((1.1,2.,3.),(2.2,2.,3.)))
        self.assertEqual(b.comment,'second')
        self.assertEqual(b.rows('Bonds'),())

    def test_pdb_serials_formal_charges_altloc_topology_and_metadata(self):
        text = crystal()+atom(9,'Cl',(3.,2.,1.),charge='1-')+atom(4,'C',(1.,2.,1.))+\
            atom(7,'H',(2.,2.,1.),alt='A')+atom(8,'H',(2.,2.1,1.),alt='B')+\
            'CONECT    4    7    8\nCONECT    7    4\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'molecule.pdb'
            path.write_text(text)
            data = read_pdb(path,mass_by_element=(('C',12.),('H',1.),('Cl',35.45)))
            other = read_pdb(path,mass_by_element=(('C',12.),('H',1.),('Cl',35.45)),altloc='B',periodic=(True,True,False))
        self.assertEqual(data.state.ids,(4,7,9))
        self.assertEqual(data.state.charges,(0.,0.,-1.))
        self.assertEqual(data.state.cell.periodic,(False,False,False))
        self.assertEqual(data.state.cell.tilts,(0.,0.,0.))
        self.assertEqual(data.rows('Bonds'),((0,1,1),))
        self.assertEqual(data.residues[0],('A','1','','MOL','CA'))
        self.assertEqual(other.state.ids,(4,8,9))
        self.assertEqual(other.rows('Bonds'),((0,1,1),))
        self.assertEqual(other.state.cell.periodic,(True,True,False))

    def test_pdb_models_and_triclinic_crystal_geometry(self):
        text = crystal(beta=100.,gamma=80.)+'MODEL       10\n'+atom(1,'C',(1.,2.,3.))+\
            'ENDMDL\nMODEL       20\n'+atom(1,'C',(2.,2.,3.))+'ENDMDL\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'models.pdb'
            path.write_text(text)
            a = read_pdb(path,mass_by_element=(('C',12.),),model=2)
            with self.assertRaisesRegex(ValueError,'selected model'):
                read_pdb(path,mass_by_element=(('C',12.),),model=3)
        self.assertEqual(a.state.positions,((2.,2.,3.),))
        vectors = a.state.cell.vectors
        norms = [sqrt(sum(x*x for x in v)) for v in vectors]
        for actual,expected in zip(norms,(8.,9.,10.)):
            self.assertAlmostEqual(actual,expected,delta=1e-13)
        for i,j,angle in ((1,2,90.),(0,2,100.),(0,1,80.)):
            value = sum(x*y for x,y in zip(vectors[i],vectors[j]))/(norms[i]*norms[j])
            self.assertAlmostEqual(value,cos(angle*pi/180),delta=2e-16)

    def test_canonical_scale_validation(self):
        rows = ''.join(f'SCALE{i+1}    '+''.join(f'{(1/(8.+i) if i == j else 0.):10.6f}' for j in range(3))+
                       '     '+f'{0.:10.5f}'+'\n' for i in range(3))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'scaled.pdb'
            path.write_text(crystal()+rows+atom(1,'C',(1.,2.,3.)))
            self.assertEqual(read_pdb(path,mass_by_element=(('C',12.),)).state.positions,((1.,2.,3.),))
            path.write_text(crystal()+rows.replace('0.125000','0.225000')+atom(1,'C',(1.,2.,3.)))
            with self.assertRaisesRegex(ValueError,'SCALE'):
                read_pdb(path,mass_by_element=(('C',12.),))

    def test_invalid_counts_columns_missing_mapping_and_connectivity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'bad.xyz'
            for text in ('0\nempty\n','2\nshort\nC 0 0 0\n','1\ncomment\nC 0 0 nan\n',
                         '1\ncomment\nC 0 0 0 extra\n','1\ncomment\n6 0 0 0\n'):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_xyz(path,mass_by_element=(('C',12.),))
            path.write_text('1\ncomment\nC 0 0 0\n')
            for options in (dict(mass_by_element=()),dict(mass_by_element=(('C',True),)),
                            dict(mass_by_element=(('C',12.),('C',13.))),
                            dict(mass_by_element=(('C',12.),),type_by_element=(('C',True),))):
                with self.assertRaises(ValueError):
                    read_xyz(path,**options)
            path = Path(tmp)/'bad.pdb'
            for text in (atom(1,'C',(0.,0.,0.))*2,
                         atom(1,'C',(0.,0.,0.))+'CONECT    1   99\n',
                         atom(1,'C',(0.,0.,0.),charge='++'),
                         atom(1,'',(0.,0.,0.)),
                         crystal(gamma=180.)+atom(1,'C',(0.,0.,0.)),
                         'MODEL        1\n'+atom(1,'C',(0.,0.,0.))):
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_pdb(path,mass_by_element=(('C',12.),))


@skipUnless(np is not None,'requires arrays extra')
class ImportedProtocol(TestCase):
    def test_pdb_topology_xyz_expansion_and_restart_without_files(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import restart,save_checkpoint
        for kind in ('pdb','xyz'):
            with TemporaryDirectory() as tmp:
                directory = Path(tmp)
                coordinates = directory/('atoms.'+kind)
                if kind == 'pdb':
                    coordinates.write_text(crystal()+atom(7,'C',(1.,2.,3.))+atom(9,'H',(2.1,2.,3.))+\
                                           'CONECT    7    9\n')
                    potentials = [dict(style='typed_bonds',topology='system',coefficients=[[1,2.,1.]])]
                else:
                    coordinates.write_text('2\ninput\nC 1 2 3\nH 2.1 2 3\n')
                    potentials = [dict(style='typed_bonds',bonds=[[0,1,1]],coefficients=[[1,2.,1.]])]
                data = dict(version=1,system=dict(file=coordinates.name,format=kind,mass_by_element=[['C',12.],['H',1.]]),
                    box=[8.,9.,10.],periodic=[True,True,True],dt=.001,potentials=potentials,
                    stages=[dict(name='first',steps=3),dict(name='thermal',steps=3,nvt=dict(temperature=.02,tdamp=.2))])
                source = directory/'run.json'
                source.write_text(json.dumps(data))
                run = read_run(source)
                self.assertEqual(run.state.types,(1,2))
                self.assertEqual(run.state.cell.periodic,(True,True,True))
                frames = list(run_protocol(run,pressure=True))
                checkpoint = directory/'restart.npz'
                save_checkpoint(checkpoint,frames[2])
                source.unlink()
                coordinates.unlink()
                actual = list(restart(checkpoint,steps=None,pressure=True))
            self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                for name in ('positions','velocities','forces'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

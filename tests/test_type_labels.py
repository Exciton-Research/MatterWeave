"""Named data-file types, complete maps and embedded numeric simulations."""

from dataclasses import replace
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import read_lammps_data,evaluate
from matterweave.runfile import read_run
from tests.test_datafile import FULL,configuration
from tests.test_general_data import data_text,state_for

try:
    import numpy as np
except ImportError:
    np=None


def labeled_text(text,*,coefficient_labels=True,names=None):
    """Independent fixture conversion; keep numeric atom/interaction IDs."""
    kinds=('atom','bond','angle','dihedral','improper')
    counts={kind:int(match.group(1)) if (match:=re.search(r'^([0-9]+) '+kind+r' types\s*$',text,re.M)) else 0 for kind in kinds}
    tables={kind:{i:(names or {}).get((kind,i),kind+'_'+str(i)) for i in range(1,count+1)} for kind,count in counts.items() if count}
    headers={'Atoms','Masses','Velocities','Ellipsoids','Bonds','Angles','Dihedrals','Impropers',
        'Pair Coeffs','PairIJ Coeffs','Bond Coeffs','Angle Coeffs','Dihedral Coeffs','Improper Coeffs',
        'BondBond Coeffs','BondAngle Coeffs','MiddleBondTorsion Coeffs','EndBondTorsion Coeffs',
        'AngleTorsion Coeffs','AngleAngleTorsion Coeffs','BondBond13 Coeffs','AngleAngle Coeffs'}
    coeff_kind=dict.fromkeys(('Pair Coeffs','PairIJ Coeffs'),'atom')
    coeff_kind.update(dict.fromkeys(('Bond Coeffs',),'bond'))
    coeff_kind.update(dict.fromkeys(('Angle Coeffs','BondBond Coeffs','BondAngle Coeffs'),'angle'))
    coeff_kind.update(dict.fromkeys(('Dihedral Coeffs','MiddleBondTorsion Coeffs','EndBondTorsion Coeffs',
        'AngleTorsion Coeffs','AngleAngleTorsion Coeffs','BondBond13 Coeffs'),'dihedral'))
    coeff_kind.update(dict.fromkeys(('Improper Coeffs','AngleAngle Coeffs'),'improper'))
    style=re.search(r'Atoms # (\w+)',text).group(1)
    section=None;out=[]
    for line in text.splitlines():
        body=line.partition('#')[0].strip()
        if body in headers:
            if section is None:
                for kind,table in tables.items():
                    out+=['',kind.title()+' Type Labels','']+[str(n)+' '+label for n,label in table.items()]
                out.append('')
            section=body;out.append(line);continue
        if not body or section is None:out.append(line);continue
        row=body.split();kind=None;columns=()
        if section=='Atoms':kind='atom';columns=(2 if style in ('full','molecular','bond','angle') else 1,)
        elif section=='Masses':kind='atom';columns=(0,)
        elif section in ('Bonds','Angles','Dihedrals','Impropers'):kind=section[:-1].lower();columns=(1,)
        elif coefficient_labels and section in coeff_kind:
            kind=coeff_kind[section];columns=(0,1) if section=='PairIJ Coeffs' else (0,)
        for col in columns:row[col]=tables[kind][int(row[col])]
        out.append(' '.join(row))
    return '\n'.join(out)+'\n'


class NamedDataTypes(TestCase):
    def read(self,text,**options):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'labeled.data';path.write_text(text)
            return read_lammps_data(path,**options)

    def test_all_five_namespaces_coefficients_and_immutable_maps(self):
        original=self.read(FULL);named=self.read(labeled_text(FULL))
        self.assertEqual(named.state,original.state)
        self.assertEqual(named.topology,original.topology)
        self.assertEqual(named.coefficients,original.coefficients)
        self.assertEqual(named.molecule_ids,original.molecule_ids)
        for kind in ('atom','bond','angle','dihedral','improper'):
            self.assertEqual(named.type_labels[kind][1],kind+'_1')
            self.assertEqual(named.type_number(kind,kind+'_1'),1)
            with self.assertRaises(TypeError):named.type_labels[kind][1]='changed'
        with self.assertRaises(TypeError):named.type_labels['new']={}
        self.assertEqual(named.rows('Bonds',['bond_2']),original.rows('Bonds',[2]))
        self.assertEqual(named.rows('Bonds',[1,'bond_2']),original.rows('Bonds'))
        self.assertEqual(named.typed_coefficients('Dihedrals','opls'),original.typed_coefficients('Dihedrals','opls'))
        for value in (True,0,-1,1.2,'Bond_1','unknown'):
            with self.assertRaises(ValueError):named.type_number('bond',value)

    def test_all_atom_styles_general_cells_and_literal_label_characters(self):
        names={('atom',1):'C1\'"#',('atom',2):'[H+]'}
        for kind in ('atomic','charge','molecular','full','bond','angle','sphere','ellipsoid','mixed'):
            style='ellipsoid' if kind=='mixed' else kind
            text=data_text(state_for(kind),style)
            numeric=self.read(text);named=self.read(labeled_text(text,names=names))
            self.assertEqual(named.state,numeric.state)
            self.assertEqual(named.source_to_native,numeric.source_to_native)
            self.assertEqual(named.type_labels['atom'][1],names['atom',1])
            self.assertEqual(named.topology,numeric.topology)
            self.assertEqual(named.coefficients,numeric.coefficients)

    def test_mass_overrides_mixed_numbers_and_kind_local_names(self):
        named=labeled_text(FULL,names={('atom',1):'same',('bond',1):'same'})
        imported=self.read(named,mass_by_type=(('same',3.),('atom_2',4.)))
        self.assertEqual(imported.state.masses,(4.,4.,3.,3.))
        # Numeric and named references can be mixed within the same rows.
        mixed=named.replace('17 9 same','17 9 1').replace('same 1\natom_2 2','1 1\natom_2 2')
        self.assertEqual(self.read(mixed).state,self.read(named).state)
        with self.assertRaises(ValueError):self.read(named,mass_by_type=(('same',3.),(1,4.)))
        with self.assertRaises(ValueError):self.read(named,mass_by_type=(('absent',3.),))

    def test_class2_cross_and_pair_coefficient_label_fields(self):
        text=FULL+'\nPairIJ Coeffs\n\n1 1 .2 .9 2.5\n1 2 .3 1.0 2.5\n2 2 .4 1.1 2.5\n'
        extra={'BondBond':'1 2 3','BondAngle':'1 2 3 4','MiddleBondTorsion':'1 2 3 4',
            'EndBondTorsion':'1 2 3 4 5 6 7 8','AngleTorsion':'1 2 3 4 5 6 90 100',
            'AngleAngleTorsion':'1 90 100','BondBond13':'1 2 3','AngleAngle':'1 2 3 90 100 110'}
        for name,values in extra.items():text+='\n'+name+' Coeffs\n\n1 '+values+'\n'
        original=self.read(text);named=self.read(labeled_text(text))
        self.assertEqual(original.coefficients,named.coefficients)
        self.assertEqual(named.pair_coefficients('lj/cut'),original.pair_coefficients('lj/cut'))

    def test_invalid_incomplete_ambiguous_unknown_and_late_maps(self):
        text=labeled_text(FULL)
        invalid=(text.replace('2 atom_2\n',''),text.replace('2 atom_2','1 atom_2'),
            text.replace('2 atom_2','2 atom_1'),text.replace('1 atom_1','3 atom_1'),
            text.replace('1 atom_1','1 2bad'),text.replace('1 atom_1','1 *bad'),
            text.replace('1 atom_1','1 #bad'),text.replace('1 atom_1','1 two words'),
            text.replace('17 9 atom_1','17 9 unknown'),text.replace('1 bond_1 17 4','1 atom_1 17 4'),
            text.replace('bond_1 15 .9','unknown 15 .9'),text+'\nAtom Type Labels\n\n1 a\n2 b\n',
            FULL+'\nAtom Type Labels\n\n1 a\n2 b\n')
        for index,source in enumerate(invalid):
            with self.subTest(case=index),self.assertRaises(ValueError):self.read(source)
        # Internal quote characters are literal data-file characters;
        # quoting a value does not invoke the LAMMPS script tokenizer.
        quoted=labeled_text(FULL,names={('atom',1):'"C"'})
        self.assertEqual(self.read(quoted).type_labels['atom'][1],'"C"')

    @skipUnless(np is not None,'requires arrays extra')
    def test_label_selected_protocol_survives_deleted_data(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'named.data';source=root/'run.json'
            data.write_text(labeled_text(FULL));spec=configuration();spec['system']['file']=data.name
            spec['potentials'][0]['topology']=dict(types=['bond_1','bond_2'])
            spec.pop('steps');spec['stages']=[dict(name='free',steps=4),
                dict(name='warm',steps=4,nvt=dict(temperature=.1,tdamp=.3))]
            source.write_text(json.dumps(spec));run=read_run(source)
            frames=list(run_protocol(run,pressure=True));path=root/'state.npz';save_checkpoint(path,frames[2])
            data.unlink();source.unlink();actual=list(restart(path,steps=None,pressure=True))
            self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                for name in ('positions','velocities','forces','charges'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.potential_energy,b.potential_energy)
                self.assertEqual(a.extended_energy,b.extended_energy)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__=='__main__':
    import unittest
    unittest.main()

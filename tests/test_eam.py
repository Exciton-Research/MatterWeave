"""Embedded-atom analytic forces and portable table specifications."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import ADP,Cell,EAM,State,evaluate
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def model():
    radial = [i*.1 for i in range(31)]
    return EAM(('X',),([(.1*i)**2 for i in range(101)],),
               ([(3-r)**2 for r in radial],),([0.]*31,),.1,.1,3.)


class Embedding(TestCase):
    def test_optional_lattice_metadata_does_not_consume_table_values(self):
        embedding = ([0.,1.,4.,9.,16.],[0.,2.,8.,18.,32.])
        density = ([4.,3.,2.,1.,0.],[8.,6.,4.,2.,0.])
        pair = ([0.]*5,)*3
        fs_density = (density[0],density[1],tuple(3*x for x in density[0]),tuple(4*x for x in density[0]))
        expected = EAM(('X','Y'),embedding,density,pair,1.,.5,2.,masses=(1.,2.))
        expected_fs = replace(expected,density=fs_density)
        expected_adp = ADP(('X','Y'),embedding,density,pair,pair,pair,1.,.5,2.,masses=(1.,2.))
        state = State([1,2],[1.,2.],[(0.,0.,0.),(1.3,0.,0.)],[(0.,0.,0.)]*2,types=[1,2])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'tables'
            for suffix in ('',' 1.0',' 1.0 FCC',' ignored lattice fields # comment'):
                for reader,target in ((EAM.from_setfl,expected),(EAM.from_fs,expected_fs),(ADP.from_file,expected_adp)):
                    lines = ['first','second','third','2 X Y','5 1. 5 .5 2.']
                    for i in range(2):
                        lines += [f'{i+1} {i+1}D0'+suffix,' '.join(map(str,embedding[i]))]
                        values = fs_density[2*i:2*i+2] if reader == EAM.from_fs else (density[i],)
                        lines += [' '.join(map(str,row)) for row in values]
                    values = pair*3 if reader == ADP.from_file else pair
                    lines += [' '.join(map(str,row)) for row in values]
                    path.write_text('\n'.join(lines)+'\n')
                    actual = reader(path)
                    self.assertEqual(actual,target)
                    self.assertEqual(evaluate(state,[actual],virial=True),evaluate(state,[target],virial=True))
            for suffix in ('',' 1.0',' 1.0 FCC',' ignored lattice fields # comment'):
                path.write_text('funcfl\n1 1D0'+suffix+'\n5 1. 5 .5 2.\n'+' '.join(map(str,embedding[0]+[0.]*5+density[0]))+'\n')
                actual = EAM.from_funcfl(path,element='X')
                self.assertEqual(actual,EAM(('X',),(embedding[0],),(density[0],),([0.]*5,),1.,.5,2.))

    def test_truncated_tables_are_input_errors_in_every_format(self):
        values = '0 1 2 3 4 0 0 0 0 0 4 3 2 1 0'.split()
        funcfl = 'synthetic\n1 1. 1. FCC\n5 1. 5 .5 2.\n'
        setfl = 'synthetic\nsecond comment\nthird comment\n1 X\n5 1. 5 .5 2.\n1 1. 1. FCC\n'
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'truncated.eam'
            for reader,header in ((EAM.from_funcfl,funcfl),(EAM.from_setfl,setfl),(EAM.from_fs,setfl)):
                for count in (4,9,14):
                    path.write_text(header+' '.join(values[:count])+'\n')
                    with self.assertRaisesRegex(ValueError,'incomplete or invalid numeric table'):
                        reader(path)

    def test_analytic_pair_embedding(self):
        state = State([0,1],[1.,1.],[[0.,0.,0.],[1.3,0.,0.]],[[0.,0.,0.]]*2,Cell([8.]*3))
        actual = evaluate(state,[model()],virial=True)
        self.assertAlmostEqual(actual.energy,2*1.7**4,places=11)
        self.assertAlmostEqual(actual.forces[1][0],8*1.7**3,places=10)
        self.assertAlmostEqual(actual.virial[0],1.3*actual.forces[1][0],places=10)
        h = 1e-6
        minus = evaluate(replace(state,positions=[[0.,0.,0.],[1.3-h,0.,0.]]),[model()]).energy
        plus = evaluate(replace(state,positions=[[0.,0.,0.],[1.3+h,0.,0.]]),[model()]).energy
        self.assertAlmostEqual(actual.forces[1][0],-(plus-minus)/(2*h),delta=1e-7)

    def test_self_contained_spec(self):
        original = model()
        restored = potential_from_spec(json.loads(json.dumps(potential_spec(original))))
        self.assertEqual(restored,original)


@skipUnless(np is not None,'requires arrays extra')
class Dynamics(TestCase):
    def test_embedding_checkpoint(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        frames = list(periodic_md([[0.,0.,0.],[1.3,0.,0.]],[[0.,0.,0.]]*2,(8.,)*3,
                      potentials=[model()],steps=8,dt=.0002,pressure=True))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'metal.npz'
            save_checkpoint(path,frames[3])
            for actual,expected in zip(restart(path,steps=5,pressure=True),frames[3:]):
                np.testing.assert_array_equal(actual.positions,expected.positions)
                np.testing.assert_array_equal(actual.forces,expected.forces)
                self.assertEqual(actual.pressure_tensor,expected.pressure_tensor)

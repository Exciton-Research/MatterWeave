"""Shifted radial functions retain actual angles and conservative work."""

from dataclasses import fields,replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,ShiftedTersoff,State,StillingerWeber,Tersoff,TersoffZBL,evaluate
from tests.test_covalent_null import models as mixtures
from tests.test_tersoff_modified import model as modified,system

try:
    import numpy as np
except ImportError:
    np = None


def models():
    return (Tersoff(A=20.,B=8.,c=2.,d=1.,beta=.1,n=1.),
        TersoffZBL(A=20.,B=8.,c=2.,d=1.,beta=.1,n=1.),modified(),*tuple(mixtures())[1:])


class ShiftedBondOrder(TestCase):
    def test_zero_shift_is_exact_and_dimer_has_shifted_support(self):
        s = system()
        for p in models():
            self.assertEqual(evaluate(s,[ShiftedTersoff(p,0.)],virial=True),evaluate(s,[p],virial=True))
        for p in models()[:3]:
            dimer = State((0,1),(1.,1.),((0.,0.,0.),(p.cutoff+.05,0.,0.)),((0.,)*3,)*2)
            self.assertEqual(evaluate(dimer,[p]).energy,0.)
            for shift in (-.1,.1):
                r = p.cutoff+.05
                shifted = evaluate(dimer,[ShiftedTersoff(p,shift)],virial=True)
                moved = evaluate(replace(dimer,positions=((0.,0.,0.),(r+shift,0.,0.))),[p],virial=True)
                self.assertEqual(shifted.energy,moved.energy)
                for actual,expected in zip(shifted.forces,moved.forces):
                    for a,b in zip(actual,expected):
                        self.assertAlmostEqual(a,b,delta=2e-15)
                self.assertAlmostEqual(shifted.virial[0],moved.virial[0]*r/(r+shift),delta=2e-15)
        with self.assertRaises(ValueError):
            ShiftedTersoff(StillingerWeber(),-.1)
        with self.assertRaises(ValueError):
            ShiftedTersoff(Tersoff(),4.)
        with self.assertRaisesRegex(ValueError,'positive'):
            evaluate(State((0,1),(1.,1.),((0.,0.,0.),(.1,0.,0.)),((0.,)*3,)*2),[ShiftedTersoff(Tersoff(),-.2)])

    def test_all_cartesian_and_cell_derivatives_with_both_shift_signs(self):
        s = system()
        for p in models():
            for shift in (-.1,.1):
                q = ShiftedTersoff(p,shift)
                result = evaluate(s,[q],virial=True)
                for i,a in product(range(4),range(3)):
                    energies = []
                    for sign in (-1,1):
                        positions = [list(x) for x in s.positions]
                        positions[i][a] += sign*1e-6
                        energies.append(evaluate(replace(s,positions=positions),[q]).energy)
                    self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=5e-7)
                for col,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                    energies = []
                    for sign in (-1,1):
                        positions = [tuple(x[c]+sign*1e-6*x[b] if c == a else x[c] for c in range(3)) for x in s.positions]
                        energies.append(evaluate(replace(s,positions=positions),[q]).energy)
                    self.assertAlmostEqual(result.virial[col],-(energies[1]-energies[0])/2e-6,delta=5e-7)

    @skipUnless(np is not None,'requires arrays extra')
    def test_nested_model_file_deleted_before_exact_protocol_continuation(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s,p = system(),modified()
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            model,source,saved = directory/'model.modc',directory/'run.json',directory/'saved.npz'
            values = tuple(getattr(p,f.name) for f in fields(p))
            model.write_text('A A A '+' '.join(map(str,values))+'\n')
            wrapped = dict(style='shifted_tersoff',shift=-.1,pair=dict(style='tersoff_modified',
                file=model.name,element='A',constant_term=True))
            data = dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,box=s.cell.lengths,potentials=[wrapped],dt=.0001,stages=[dict(name='nve',steps=3),
                dict(name='npt',steps=4,npt=dict(mode='axes',axes=['x','y'],temperature=.1,pressure=.001,tdamp=.3,pdamp=1.,mtk=False))])
            source.write_text(json.dumps(data))
            run = read_run(source)
            self.assertEqual(run.potentials[0],ShiftedTersoff(p,-.1))
            frames = list(run_protocol(run,pressure=True))
            # Also exercise dictionary-style potential resolution.
            data['potentials'] = dict(shifted_tersoff={k:v for k,v in wrapped.items() if k != 'style'})
            source.write_text(json.dumps(data))
            self.assertEqual(read_run(source).potentials[0],ShiftedTersoff(p,-.1))
            model.unlink()
            source.unlink()
            for split in (0,2,5):
                save_checkpoint(saved,frames[split])
                actual = list(restart(saved,steps=None,pressure=True))
                self.assertEqual(len(actual),len(frames[split:]))
                for a,b in zip(actual,frames[split:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

"""NULL-mapped particles are absent from every covalent environment."""

from dataclasses import fields,replace
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (Cell,State,StillingerWeber,StillingerWeberMixture,Tersoff,TersoffMixture,
    TersoffZBL,TersoffZBLMixture,TersoffModified,TersoffModifiedMixture,evaluate)
from matterweave.native import potential_from_spec,potential_spec
from tests.test_tersoff_modified import model as modified

try:
    import numpy as np
except ImportError:
    np = None


def models():
    mapping = ((1,'A'),(2,'B'),(3,'A'),(4,None))
    for single,mixture in ((StillingerWeber(epsilon=1.,sigma=1.,a=2.),StillingerWeberMixture),
            (Tersoff(A=20.,B=8.,c=2.,d=1.,beta=.1,n=1.),TersoffMixture),
            (TersoffZBL(A=20.,B=8.,c=2.,d=1.,beta=.1,n=1.),TersoffZBLMixture),
            (modified(),TersoffModifiedMixture)):
        values = tuple(getattr(single,f.name) for f in fields(single) if f.name not in ('bohr_radius','coulomb_constant'))
        if isinstance(single,StillingerWeber):
            values += (0.,)
        yield mixture(tuple((*key,*values) for key in product(('A','B'),repeat=3)),mapping)


def system():
    return State(range(4),(1.,2.,1.,3.),((2.,2.,2.),(3.1,2.2,2.1),(2.4,3.1,2.3),(3.1,2.2,2.1)),
        ((.01,.02,.03),(-.02,.01,.01),(.02,-.01,0.),(.001,.003,-.002)),Cell((10.,)*3),types=(1,2,3,4))


class CovalentIgnoredTypes(TestCase):
    def test_null_overlap_does_not_change_energy_force_or_work(self):
        s = system()
        stripped = State(s.ids[:3],s.masses[:3],s.positions[:3],s.velocities[:3],s.cell,types=s.types[:3])
        for p in models():
            result = evaluate(s,[p],virial=True)
            reference = evaluate(stripped,[p],virial=True)
            self.assertEqual(result.energy,reference.energy)
            self.assertEqual(result.forces[:3],reference.forces)
            self.assertEqual(result.forces[3],(0.,)*3)
            self.assertEqual(result.virial,reference.virial)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            only_null = State((0,),(1.,),((0.,)*3,),((0.,)*3,),s.cell,types=(4,))
            self.assertEqual(evaluate(only_null,[p],virial=True).energy,0.)
            with self.assertRaisesRegex(ValueError,'active element'):
                replace(p,type_elements=((4,None),))
            with self.assertRaisesRegex(ValueError,'mapping'):
                replace(p,type_elements=((1,'unknown'),(4,None)))

    @skipUnless(np is not None,'requires arrays extra')
    def test_null_particle_drift_and_exact_pressure_checkpoint(self):
        from matterweave import AxisNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s = system()
        for p in models():
            nve = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[p],dt=.00001,steps=4,pressure=True))
            np.testing.assert_allclose(nve[-1].positions[-1],np.asarray(s.positions[-1])+.00004*np.asarray(s.velocities[-1]),atol=2e-15,rtol=0.)
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[p],dt=.00001,steps=4,pressure=True,npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),mtk=False)))
            with TemporaryDirectory() as tmp:
                saved = Path(tmp)/'ignored.npz'
                save_checkpoint(saved,frames[2])
                actual = list(restart(saved,steps=2,pressure=True))
                for a,b in zip(actual,frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions)
                    np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

"""Screened nuclear blending, many-body derivatives and persistence."""

from dataclasses import fields,replace
from itertools import product
import json
from math import cos,exp,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,State,TersoffZBL,TersoffZBLMixture,evaluate
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def coefficients(p):
    return tuple(getattr(p,f.name) for f in fields(p) if f.name not in ('bohr_radius','coulomb_constant'))


def mixture():
    rows = []
    for a,b,c in product(('Si','C'),repeat=3):
        p = TersoffZBL(z1=14. if a == 'Si' else 6.,z2=14. if b == 'Si' else 6.,
            gamma=1.+.1*(a == c),lambda3=.2,c=2.,d=1.,beta=.1,n=1.,A=20.,B=8.)
        rows.append((a,b,c,*coefficients(p)))
    return TersoffZBLMixture(rows,((1,'Si'),(2,'C'),(3,'Si')))


def system():
    return State(range(4),(1.,2.,1.,2.),((1.,1.,1.),(1.9,1.2,1.1),(1.4,2.1,1.3),(2.2,2.2,1.7)),
        ((.01,.02,.03),(-.02,.01,.01),(.02,-.01,0.),(-.01,.03,.01)),Cell((8.,)*3,(.3,-.2,.1)),types=(1,2,3,2))


class ScreenedBondOrder(TestCase):
    def test_dimer_energy_force_and_work_against_closed_form(self):
        p = TersoffZBL()
        for r in (.3,.7,.95,1.5,2.8,2.95):
            s = State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2)
            a = .8854*.529/(2*14**.23)
            screening = sum(c*exp(-b*r/a) for c,b in ((.1818,3.2),(.5099,.9423),(.2802,.4029),(.02817,.2016)))
            ds = sum(-c*b/a*exp(-b*r/a) for c,b in ((.1818,3.2),(.5099,.9423),(.2802,.4029),(.02817,.2016)))
            prefactor = 14**2/(4*pi*.00552635)
            zbl,dzbl = prefactor*screening/r,prefactor*(ds/r-screening/r**2)
            cutoff = 1. if r < p.R-p.D else .5*(1-sin(pi*(r-p.R)/(2*p.D)))
            dc = 0. if r < p.R-p.D else -pi/(4*p.D)*cos(pi*(r-p.R)/(2*p.D))
            base = p.A*exp(-p.lambda1*r)-p.B*exp(-p.lambda2*r)
            db = -p.lambda1*p.A*exp(-p.lambda1*r)+p.lambda2*p.B*exp(-p.lambda2*r)
            f = 1/(1+exp(-14*(r-.95)))
            df = 14*f*(1-f)
            energy = (1-f)*zbl+f*cutoff*base
            derivative = (1-f)*dzbl-df*zbl+df*cutoff*base+f*(dc*base+cutoff*db)
            result = evaluate(s,[p],virial=True)
            self.assertAlmostEqual(result.energy,energy,delta=2e-12)
            self.assertAlmostEqual(result.forces[0][0],derivative,delta=8e-12)
            self.assertAlmostEqual(result.virial[0],-r*derivative,delta=8e-12)

    def test_mixture_manybody_cartesian_cell_gradients_and_aliases(self):
        s,p = system(),mixture()
        result = evaluate(s,[p],virial=True)
        for i,a in product(range(4),range(3)):
            energies = []
            for sign in (-1,1):
                positions = [list(x) for x in s.positions]
                positions[i][a] += sign*1e-6
                energies.append(evaluate(replace(s,positions=positions),[p]).energy)
            self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=3e-7)
        for col,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
            energies = []
            for sign in (-1,1):
                positions = [tuple(x[c]+sign*1e-6*x[b] if c == a else x[c] for c in range(3)) for x in s.positions]
                energies.append(evaluate(replace(s,positions=positions),[p]).energy)
            self.assertAlmostEqual(result.virial[col],-(energies[1]-energies[0])/2e-6,delta=3e-7)
        self.assertEqual(result,evaluate(replace(s,types=(1,2,1,2)),[p],virial=True))
        # Extreme switch arguments remain finite without overflowing exp.
        evaluate(s,[replace(p,records=tuple((*r[:-1],10000.) for r in p.records))])

    def test_file_records_registry_and_validation(self):
        p = mixture()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.zbl'
            path.write_text('# explicit synthetic model\n'+'\n'.join(' '.join(map(str,r)) for r in p.records)+'\n')
            actual = potential_from_spec(dict(style='tersoff_zbl_mixture',file=path.name,type_elements=p.type_elements),base_directory=tmp)
            self.assertEqual(actual,p)
            single = TersoffZBL.from_file(path,element='C')
            self.assertEqual(single.z1,6.)
            self.assertEqual(single.z2,6.)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        for change in (dict(z1=.5),dict(switch_rate=-1.),dict(bohr_radius=0.),dict(coulomb_constant=0.)):
            with self.assertRaises(ValueError):
                TersoffZBL(**change)
        with self.assertRaisesRegex(ValueError,'every active element triplet'):
            replace(p,records=p.records[:-1])

    @skipUnless(np is not None,'requires arrays extra')
    def test_exact_selected_pressure_restart_and_deleted_runfile(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s,p = replace(system(),cell=Cell((8.,)*3)),mixture()
        with TemporaryDirectory() as tmp:
            path,saved = Path(tmp)/'run.json',Path(tmp)/'saved.npz'
            path.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,
                potentials=[potential_spec(p)],dt=.00001,stages=[dict(name='nve',steps=3),
                dict(name='npt',steps=4,npt=dict(mode='axes',axes=['x','y'],temperature=.1,pressure=.001,tdamp=.3,pdamp=1.,mtk=False))])))
            frames = list(run_protocol(read_run(path),pressure=True))
            path.unlink()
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

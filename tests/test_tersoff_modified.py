"""Modified cutoff, angular function, independent exponents and c0 work."""

from dataclasses import fields,replace
from itertools import product
import json
from math import dist,exp,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import TersoffModified,TersoffModifiedMixture,evaluate
from matterweave.native import potential_from_spec,potential_spec
from tests.test_tersoff_zbl import system

try:
    import numpy as np
except ImportError:
    np = None


def model():
    return TersoffModified(eta=1.3,n=.8,lambda3=.2,c1=.3,c2=.7,c3=.6,c4=.5,c5=1.2,c0=.4,A=20.,B=8.)


def mixture():
    values = tuple(getattr(model(),f.name) for f in fields(model()))
    rows = []
    for a,b,c in product(('A','B'),repeat=3):
        row = list(values)
        row[12] *= 1+.1*(a == c)
        rows.append((a,b,c,*row))
    return TersoffModifiedMixture(rows,((1,'A'),(2,'B'),(3,'A')))


def independent_energy(s,p):
    cutoff = lambda r:1. if r < p.R-p.D else 0. if r >= p.R+p.D else \
        .5-9/16*sin(pi*(r-p.R)/(2*p.D))-1/16*sin(3*pi*(r-p.R)/(2*p.D))
    result = 0.
    for i in range(len(s.ids)):
        for j in range(len(s.ids)):
            if i == j:
                continue
            r = dist(s.positions[i],s.positions[j])
            zeta = 0.
            for k in range(len(s.ids)):
                if k in (i,j):
                    continue
                v,side = dist(s.positions[i],s.positions[k]),dist(s.positions[j],s.positions[k])
                cosine = (r*r+v*v-side*side)/(2*r*v)
                q = (p.h-cosine)**2
                angular = p.c1+p.c2*q/(p.c3+q)*(1+p.c4*exp(-p.c5*q))
                zeta += cutoff(v)*angular*exp((p.lambda3*(r-v))**p.m)
            bond = (1+(p.beta*zeta)**p.eta)**(-1/(2*p.n))
            result += .5*cutoff(r)*(p.A*exp(-p.lambda1*r)-bond*p.B*exp(-p.lambda2*r)+p.c0)
    return result


class ModifiedBondOrder(TestCase):
    def test_independent_triangle_energy_and_c0_changes_observables(self):
        s,p = system(),model()
        expected = independent_energy(s,p)
        actual = evaluate(s,[p],virial=True)
        self.assertAlmostEqual(actual.energy,expected,delta=2e-15)
        # Isolate a dimer inside the modified taper, where c0 changes force.
        from matterweave import State
        dimer = State((0,1),(1.,1.),((0.,0.,0.),(3.1,0.,0.)),((0.,)*3,)*2)
        original = evaluate(dimer,[replace(p,c0=0.)],virial=True)
        changed = evaluate(dimer,[p],virial=True)
        fc,dfc = p._cut(3.1)
        self.assertAlmostEqual(changed.energy-original.energy,p.c0*fc,delta=2e-16)
        self.assertAlmostEqual(changed.forces[0][0]-original.forces[0][0],p.c0*dfc,delta=8e-16)
        self.assertNotEqual(changed.virial,original.virial)

    def test_all_manybody_cartesian_cell_gradients_and_m1_m3(self):
        s = system()
        for m in (1,3):
            p = replace(mixture(),records=tuple((*r[:3],m,*r[4:]) for r in mixture().records))
            result = evaluate(s,[p],virial=True)
            for i,a in product(range(4),range(3)):
                energies = []
                for sign in (-1,1):
                    positions = [list(x) for x in s.positions]
                    positions[i][a] += sign*1e-6
                    energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=3e-9)
            for col,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    positions = [tuple(x[c]+sign*1e-6*x[b] if c == a else x[c] for c in range(3)) for x in s.positions]
                    energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                self.assertAlmostEqual(result.virial[col],-(energies[1]-energies[0])/2e-6,delta=3e-9)

    def test_mod_modc_files_embedding_unused_angular_fields_and_validation(self):
        p = mixture()
        for constant in (False,True):
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'model.mod'
                rows = p.records if constant else tuple(r[:-1] for r in p.records)
                path.write_text('# synthetic ordered triplets\n'+'\n'.join(' '.join(map(str,r)) for r in rows)+'\n')
                actual = potential_from_spec(dict(style='tersoff_modified_mixture',file=path.name,
                    type_elements=p.type_elements,constant_term=constant),base_directory=tmp)
                self.assertEqual(actual,p if constant else replace(p,records=tuple((*r[:-1],0.) for r in p.records)))
                single = TersoffModified.from_file(path,element='A',constant_term=constant)
                self.assertEqual(single.c0,.4 if constant else 0.)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(actual)))),actual)
        # Pure angular triplets may omit both unused bond exponents.
        rows = []
        for r in p.records:
            row = list(r)
            if r[1] != r[2]:
                row[6],row[14] = 0.,0.
            rows.append(row)
        self.assertEqual(evaluate(system(),[TersoffModifiedMixture(rows,p.type_elements)]),evaluate(system(),[p]))
        for changes in (dict(eta=0.),dict(n=0.),dict(c3=0.),dict(c4=-1.),dict(m=2)):
            with self.assertRaises(ValueError):
                replace(model(),**changes)

    @skipUnless(np is not None,'requires arrays extra')
    def test_nonzero_c0_exact_nvt_restart_without_model_file(self):
        from matterweave import NoseHoover
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        s,p = system(),mixture()
        frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
            potentials=[p],dt=.001,steps=4,nvt=NoseHoover(.1,.3),pressure=True))
        with TemporaryDirectory() as tmp:
            saved = Path(tmp)/'modified.npz'
            save_checkpoint(saved,frames[2])
            actual = list(restart(saved,steps=2,pressure=True))
            for a,b in zip(actual,frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

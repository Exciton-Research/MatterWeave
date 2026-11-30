"""Compact descriptors: independent values, derivatives and file conventions."""

from dataclasses import replace
from itertools import combinations
from math import acos,dist,exp,pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import NeuralNetworkPotential,State,evaluate
from tests.test_n2p2 import fixture,state,MAPPING

try:
    import numpy as np
except ImportError:
    np = None


FUNCTIONS = {
    'H':((20,'H',-.4,3.,'p2'),(21,'H','O',-.2,3.,0.,180.,'p2'),
         (22,'H','O',-.3,3.,-90.,90.,'p2')),
    'O':((20,'H',-.4,3.,'p2'),(22,'H','H',.1,3.,10.,170.,'p2'))}


def compact_fixture(directory,subtype='p2'):
    fixture(directory)
    path = Path(directory)/'input.nn'
    lines = [line for line in path.read_text().splitlines() if not line.startswith('symfunction_short')]
    for element in ('O','H'):
        for row in reversed(FUNCTIONS[element]):
            lines.append('symfunction_short '+element+' '+' '.join(map(str,(*row[:-1],subtype))))
    path.write_text('\n'.join(lines)+'\n')


def independent_bump(r,left,right,subtype):
    if not left < r < right:
        return 0.
    x = abs((r-(left+right)/2)/((right-left)/2))
    if subtype.endswith('a'):
        x = 2*x-x*x
    if subtype.startswith('p1'):
        return 1-3*x*x+2*x**3
    if subtype.startswith('p2'):
        return 1-10*x**3+15*x**4-6*x**5
    if subtype.startswith('p3'):
        return 1-35*x**4+84*x**5-70*x**6+20*x**7
    if subtype.startswith('p4'):
        return 1-126*x**5+420*x**6-540*x**7+315*x**8-70*x**9
    return exp(1-1/(1-x*x))


class CompactFunctions(TestCase):
    def test_raw_descriptors_against_independent_geometry_and_polynomials(self):
        s = state()
        for subtype in ('p1','p2','p3','p4','p1a','p2a','p3a','p4a','e'):
            with TemporaryDirectory() as tmp:
                compact_fixture(tmp,subtype)
                p = NeuralNetworkPotential.from_n2p2(tmp,type_elements=MAPPING,cflength=.8,cfenergy=1.6)
            values = p.symmetry_values(s)
            for i in range(3):
                for col,row in enumerate(p.symmetry_functions):
                    if row[0] == 20:
                        _,label,left,right,shape = row
                        expected = sum(independent_bump(dist(s.positions[i],s.positions[j]),left,right,shape)
                            for j in range(3) if j != i and s.types[j] == label)
                    else:
                        kind,a,b,left,right,al,ar,shape = row
                        expected = 0.
                        for j,k in combinations([j for j in range(3) if j != i],2):
                            if sorted((s.types[j],s.types[k])) != [a,b]:
                                continue
                            r,v,t = (dist(s.positions[u],s.positions[w]) for u,w in ((i,j),(i,k),(j,k)))
                            angle = acos((r*r+v*v-t*t)/(2*r*v))*180/pi
                            expected += (independent_bump(r,left,right,shape)*independent_bump(v,left,right,shape)
                                *independent_bump(angle,al,ar,shape.rstrip('a'))
                                *(independent_bump(t,left,right,shape) if kind == 21 else 1.))
                    self.assertAlmostEqual(values[i][col],expected,delta=5e-14)
            self.assertEqual(values[-1],(0.,)*len(p.symmetry_functions))
            actual = evaluate(s,[p],virial=True)
            for i in range(3):
                for a in range(3):
                    energies = []
                    for sign in (-1,1):
                        positions = [list(x) for x in s.positions]
                        positions[i][a] += sign*1e-6
                        energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                    self.assertAlmostEqual(actual.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=8e-10)
            for col,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    positions = [tuple(x[c]+sign*1e-6*x[b] if c == a else x[c] for c in range(3))
                                 for x in s.positions]
                    energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                self.assertAlmostEqual(actual.virial[col],-(energies[1]-energies[0])/2e-6,delta=8e-10)

    def test_support_boundaries_and_invalid_parameters(self):
        layers = ((1,((((1.,),),(0.,)),)),)
        s = State((0,1),(1.,1.),((0.,0.,0.),(1.,0.,0.)),((0.,)*3,)*2,types=(1,1))
        for subtype in ('p1','p2','p3','p4','p1a','p2a','p3a','p4a','e'):
            p = NeuralNetworkPotential(((20,1,1.,3.,subtype),),layers)
            for r,energy in ((.5,0.),(1.,0.),(2.,2.),(3.,0.),(3.1,0.)):
                result = evaluate(replace(s,positions=((0.,0.,0.),(r,0.,0.))),[p])
                self.assertEqual(result.energy,energy)
                self.assertEqual(result.forces,((0.,)*3,)*2)
        for row in ((20,1,2.,1.,'p2'),(20,1,0.,2.,'bad'),(21,1,1,0.,2.,-5.,90.,'p2'),
                    (22,1,1,0.,2.,0.,181.,'p2'),(22,1,1,0.,2.,0.,0.,'p2')):
            with self.assertRaises(ValueError):
                NeuralNetworkPotential((row,),layers)

    @skipUnless(np is not None,'requires arrays extra')
    def test_compact_file_and_embedded_runfile_checkpoint_continuation(self):
        from matterweave import AxisNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.native import potential_spec
        from matterweave.runfile import read_run
        import json
        s = state()
        with TemporaryDirectory() as tmp:
            compact_fixture(tmp,'p2a')
            p = NeuralNetworkPotential.from_n2p2(tmp,type_elements=MAPPING)
            run = Path(tmp)/'run.json'
            run.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                box=s.cell.lengths,types=s.types,potentials=[potential_spec(p)],dt=.001,steps=4)))
            self.assertEqual(read_run(run).potentials[0],p)
            bath = AxisNPT(.1,.001,.3,1.,axes=('x','y'),mtk=False)
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[p],dt=.001,steps=4,npt=bath,pressure=True))
            saved = Path(tmp)/'compact.npz'
            save_checkpoint(saved,frames[2])
            actual = list(restart(saved,steps=2,pressure=True))
            for a,b in zip(actual,frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

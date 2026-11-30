"""Atomic-number-weighted descriptors retain species sums and scaling."""

from dataclasses import replace
from itertools import combinations
from math import acos,cos,dist,exp,pi,tanh
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import NeuralNetworkPotential,evaluate
from tests.test_compact_neural_network import independent_bump
from tests.test_n2p2 import fixture,state,MAPPING,LAYERS

try:
    import numpy as np
except ImportError:
    np = None


FUNCTIONS = {
    'H':((12,.2,.1,3.),(13,.15,.2,-1.,2.,3.),(23,-.4,3.,'p2a')),
    'O':((24,-.4,3.,0.,180.,'p2a'),(25,-.2,3.,0.,180.,'p2a'))}


def weighted_fixture(directory,*,cutoff=1,subtype='p2a',scaling='range_center',normalize_nodes=False):
    fixture(directory,cutoff=cutoff,alpha=0.,scaling=scaling,normalize_nodes=normalize_nodes)
    path = Path(directory)/'input.nn'
    lines = [line for line in path.read_text().splitlines() if not line.startswith('symfunction_short')]
    for element in ('O','H'):
        for row in reversed(FUNCTIONS[element]):
            if row[0] >= 23:
                row = (*row[:-1],subtype)
            lines.append('symfunction_short '+element+' '+' '.join(map(str,row)))
    path.write_text('\n'.join(lines)+'\n')


def independent_energies(s,scaling,normalize_nodes):
    z = {1:1,2:8,3:1}
    fc = lambda r:(1+cos(pi*r/3))/2 if r < 3 else 0.
    result = []
    for i,t in enumerate(s.types):
        if t == 4:
            result.append(0.)
            continue
        element = 'O' if t == 2 else 'H'
        neighbors = [j for j in range(len(s.ids)) if j != i and s.types[j] != 4]
        values = []
        for row in FUNCTIONS[element]:
            g = 0.
            if row[0] in (12,23):
                for j in neighbors:
                    r = .8*dist(s.positions[i],s.positions[j])
                    term = (exp(-row[1]*(r-row[2])**2)*fc(r) if row[0] == 12
                            else independent_bump(r,*row[1:]))
                    g += z[s.types[j]]*term
            else:
                for j,k in combinations(neighbors,2):
                    r,v,side = (.8*dist(s.positions[a],s.positions[b]) for a,b in ((i,j),(i,k),(j,k)))
                    c = (r*r+v*v-side*side)/(2*r*v)
                    weight = z[s.types[j]]*z[s.types[k]]
                    if row[0] == 13:
                        _,eta,shift,lam,zeta,rc = row
                        if max(r,v,side) < rc:
                            g += weight*2**(1-zeta)*(1+lam*c)**zeta*exp(-eta*((r-shift)**2+(v-shift)**2
                                +(side-shift)**2))*fc(r)*fc(v)*fc(side)
                    else:
                        kind,left,right,al,ar,shape = row
                        g += weight*independent_bump(r,left,right,shape)*independent_bump(v,left,right,shape) \
                            *independent_bump(acos(c)*180/pi,al,ar,shape.rstrip('a')) \
                            *(independent_bump(side,left,right,shape) if kind == 24 else 1.)
            j = len(values)
            mean,maximum,sigma = .2+.1*j,2.+.1*j,.4+.05*j
            values.append(g if scaling == 'none' else g-mean if scaling == 'center' else
                -.5+2*g/maximum if scaling == 'range' else -.5+2*(g-mean)/maximum if scaling == 'range_center'
                else -.5+2*(g-mean)/sigma)
        for level,(weights,biases) in enumerate(LAYERS[element]):
            count = len(values) if normalize_nodes else 1
            values = [(sum(w*x for w,x in zip(row,values))+bias)/count for row,bias in zip(weights,biases)]
            if level == 0:
                values = list(map(tanh,values))
        result.append((values[0]/2-.2+(-.3 if element == 'O' else -.1))/1.6)
    return result


class WeightedDescriptors(TestCase):
    def test_independent_weighted_geometry_scaled_networks_aliases_and_units(self):
        s = state()
        for scaling in ('none','center','range','range_center','sigma'):
            for normalize_nodes in (False,True):
                with TemporaryDirectory() as tmp:
                    weighted_fixture(tmp,scaling=scaling,normalize_nodes=normalize_nodes)
                    p = NeuralNetworkPotential.from_n2p2(tmp,type_elements=MAPPING,cflength=.8,cfenergy=1.6)
                for actual,expected in zip(p.atomic_energies(s),independent_energies(s,scaling,normalize_nodes)):
                    self.assertAlmostEqual(actual,expected,delta=6e-16)
                self.assertEqual(evaluate(s,[p]).forces[-1],(0.,)*3)

    def test_weighted_cartesian_and_cell_derivatives(self):
        s = state()
        for subtype in ('p1','p2','p3','p4','p1a','p2a','p3a','p4a','e'):
            with TemporaryDirectory() as tmp:
                weighted_fixture(tmp,subtype=subtype)
                p = NeuralNetworkPotential.from_n2p2(tmp,type_elements=MAPPING,cflength=.8,cfenergy=1.6)
            result = evaluate(s,[p],virial=True)
            for i in range(3):
                for a in range(3):
                    energies = []
                    for sign in (-1,1):
                        positions = [list(x) for x in s.positions]
                        positions[i][a] += sign*1e-6
                        energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                    self.assertAlmostEqual(result.forces[i][a],-(energies[1]-energies[0])/2e-6,delta=8e-10)
            for col,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                energies = []
                for sign in (-1,1):
                    positions = [tuple(x[c]+sign*1e-6*x[b] if c == a else x[c] for c in range(3)) for x in s.positions]
                    energies.append(evaluate(replace(s,positions=positions),[p]).energy)
                self.assertAlmostEqual(result.virial[col],-(energies[1]-energies[0])/2e-6,delta=8e-10)

    @skipUnless(np is not None,'requires arrays extra')
    def test_original_weighted_directory_deleted_before_nvt_restart(self):
        from matterweave import NoseHoover
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import restart,save_checkpoint
        import shutil
        s = state()
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)/'model'
            weighted_fixture(directory)
            p = NeuralNetworkPotential.from_n2p2(directory,type_elements=MAPPING)
            frames = list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                potentials=[p],dt=.001,steps=4,nvt=NoseHoover(.1,.3),pressure=True))
            saved = Path(tmp)/'weighted.npz'
            save_checkpoint(saved,frames[2])
            shutil.rmtree(directory)
            for a,b in zip(restart(saved,steps=2,pressure=True),frames[2:]):
                np.testing.assert_array_equal(a.positions,b.positions)
                np.testing.assert_array_equal(a.forces,b.forces)
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__ == '__main__':
    import unittest
    unittest.main()

"""n2p2 input ordering, scaling, units, aliases and native continuation."""

from dataclasses import replace
import json
from math import cos,dist,exp,fsum,pi,sqrt,tanh
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,NeuralNetworkPotential,State,evaluate

try:
    import numpy as np
except ImportError:
    np = None


FUNCTIONS = {
    'H':((2,'H',.1,0.,3.),(2,'O',.4,.2,3.),(9,'H','O',.2,-1.,2.,3.,.1)),
    'O':((2,'H',.3,.1,3.),(3,'H','H',.2,1.,2.,3.,0.))}
LAYERS = {
    'H':((((.2,-.1,.3),(-.15,.25,.1)),(.05,-.03)),(((.4,-.3),),(.02,))),
    'O':((((.1,.2),(-.2,.15),(.25,-.1)),(-.01,.04,.03)),(((.3,.2,-.15),),(-.01,)))}


def fixture(directory,*,scaling='range_center',normalize_nodes=False,cutoff=1,activation='t',alpha=.2):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    settings = ['number_of_elements 2','elements O H',f'cutoff_type {cutoff} {alpha}',
        'global_hidden_layers_short 1','global_nodes_short 2',f'global_activation_short {activation} l',
        'element_nodes_short O 1 3','mean_energy -.2','conv_energy 2','conv_length 1.7',
        'atom_energy H -.1','atom_energy O -.3','scale_min_short -.5','scale_max_short 1.5']
    flags = dict(none=(),center=('center_symmetry_functions',),range=('scale_symmetry_functions',),
        range_center=('scale_symmetry_functions','center_symmetry_functions'),sigma=('scale_symmetry_functions_sigma',))
    settings.extend(flags[scaling])
    if normalize_nodes:
        settings.append('normalize_nodes')
    # Deliberately reverse both elements and the descriptor input order.
    for central in ('O','H'):
        for row in reversed(FUNCTIONS[central]):
            settings.append('symfunction_short '+central+' '+' '.join(map(str,row)))
    (directory/'input.nn').write_text('\n'.join(settings)+'\n')
    statistics = []
    for ei,element in enumerate(('H','O'),1):
        for i in range(len(FUNCTIONS[element])):
            statistics.append(f'{ei} {i+1} 0 {2.+.1*i} {.2+.1*i} {.4+.05*i}')
        connections,index = [],0
        for level,(weights,biases) in enumerate(LAYERS[element],1):
            for i in range(len(weights[0])):
                for j in range(len(weights)):
                    index += 1
                    connections.append(f'{weights[j][i]:.17g} a {index} {level-1} {i+1} {level} {j+1}')
            for j,bias in enumerate(biases):
                index += 1
                connections.append(f'{bias:.17g} b {index} {level} {j+1}')
        atomic_number = 1 if element == 'H' else 8
        (directory/f'weights.{atomic_number:03d}.data').write_text('\n'.join(connections)+'\n')
    (directory/'scaling.data').write_text('\n'.join(statistics)+'\n')


def state():
    return State(range(4),(1.,16.,1.,40.),((2.,2.,2.),(3.1,2.2,2.1),(2.4,3.1,2.3),(3.1,2.2,2.1)),
        ((.01,.02,.03),(-.02,.01,.01),(.02,-.01,0.),(0.,)*3),Cell((10.,)*3),types=(1,2,3,4))


MAPPING = ((1,'H'),(2,'O'),(3,'H'),(4,None))


def expected_energies(s,scaling,normalize_nodes,length=.8,energy=1.6):
    species = {1:'H',2:'O',3:'H',4:None}
    fc = lambda r:1. if r <= .6 else .5*(1+cos(pi*(r-.6)/2.4)) if r < 3. else 0.
    result = []
    for i,t in enumerate(s.types):
        element = species[t]
        if element is None:
            result.append(0.)
            continue
        raw = []
        neighbors = [(j,species[label],dist(s.positions[i],s.positions[j])*length)
                     for j,label in enumerate(s.types) if j != i and species[label] is not None]
        for row in FUNCTIONS[element]:
            if row[0] == 2:
                _,neighbor,eta,shift,cutoff = row
                g = sum(exp(-eta*(r-shift)**2)*fc(r) for _,label,r in neighbors if label == neighbor and r < cutoff)
            else:
                kind,a,b,eta,lam,zeta,cutoff,shift = row
                g = 0.
                for left in range(len(neighbors)):
                    j,ej,r = neighbors[left]
                    for k,ek,v in neighbors[left+1:]:
                        if sorted((ej,ek)) != sorted((a,b)) or max(r,v) >= cutoff:
                            continue
                        side = dist(s.positions[j],s.positions[k])*length
                        if kind == 3 and side >= cutoff:
                            continue
                        cosine = (r*r+v*v-side*side)/(2*r*v)
                        radial = (r-shift)**2+(v-shift)**2+((side-shift)**2 if kind == 3 else 0.)
                        g += 2**(1-zeta)*(1+lam*cosine)**zeta*exp(-eta*radial)*fc(r)*fc(v)*(fc(side) if kind == 3 else 1.)
            raw.append(g)
        values = []
        for j,g in enumerate(raw):
            mean,maximum,sigma = .2+.1*j,2.+.1*j,.4+.05*j
            if scaling == 'none':
                value = g
            elif scaling == 'center':
                value = g-mean
            elif scaling == 'range':
                value = -.5+2*g/maximum
            elif scaling == 'range_center':
                value = -.5+2*(g-mean)/maximum
            else:
                value = -.5+2*(g-mean)/sigma
            values.append(value)
        for level,(weights,biases) in enumerate(LAYERS[element]):
            denominator = len(values) if normalize_nodes else 1
            values = [(sum(w*x for w,x in zip(row,values))+bias)/denominator for row,bias in zip(weights,biases)]
            if level == 0:
                values = list(map(tanh,values))
        offset = -.1 if element == 'H' else -.3
        result.append((values[0]/2-.2+offset)/energy)
    return result


class TrainedFiles(TestCase):
    def test_runfile_tracks_model_files_instead_of_the_directory(self):
        from matterweave.runfile import read_run
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root/'model'
            fixture(directory)
            source = root/'run.json'
            for filename in ('model', 'model/input.nn'):
                source.write_text(json.dumps(dict(version=1, positions=[[0,0,0]],
                    masses=[1], types=[1], potentials=dict(neural_network=dict(
                        file=filename, format='n2p2', type_elements=MAPPING)), steps=0)))
                with self.subTest(filename=filename):
                    run = read_run(source)
                    expected = {source, *(directory/name for name in
                        ('input.nn','scaling.data','weights.001.data','weights.008.data'))}
                    self.assertEqual(set(run.source_paths), expected)
                    self.assertTrue(all(path.is_file() for path in run.source_paths))

    def test_aliases_sorted_functions_scaling_normalization_and_units(self):
        s = state()
        for scaling in ('none','center','range','range_center','sigma'):
            for normalize_nodes in (False,True):
                with TemporaryDirectory() as tmp:
                    fixture(tmp,scaling=scaling,normalize_nodes=normalize_nodes)
                    p = NeuralNetworkPotential.from_n2p2(tmp,type_elements=MAPPING,cflength=.8,cfenergy=1.6)
                expected = expected_energies(s,scaling,normalize_nodes)
                actual = p.atomic_energies(s)
                for a,b in zip(actual,expected):
                    self.assertAlmostEqual(a,b,delta=3e-16)
                result = evaluate(s,[p],virial=True)
                self.assertAlmostEqual(result.energy,fsum(expected),delta=5e-16)
                self.assertEqual(result.forces[-1],(0.,)*3)
                self.assertEqual(p.excluded_types,(4,))
                self.assertEqual(p.cutoff,3.75)

    def test_activation_and_cutoff_energy_derivatives(self):
        from tests.test_neural_network import radial
        s = State((0,1),(1.,1.),((0.,0.,0.),(1.2,.1,.2)),((0.,)*3,)*2)
        for activation in ('linear','tanh','sigmoid','softplus','relu','gaussian','cosine',
                           'reverse_sigmoid','negative_exp','square'):
            p = replace(radial(True),activations=((1,(activation,'linear')),))
            result = evaluate(s,[p])
            energies = [evaluate(replace(s,positions=((0.,0.,0.),(1.2+sign*1e-6,.1,.2))),[p]).energy for sign in (-1,1)]
            self.assertAlmostEqual(result.forces[1][0],-(energies[1]-energies[0])/2e-6,delta=3e-10)
        for cutoff in ('hard','cosine','tanh','tanh_normalized','exponential','poly1','poly2','poly3','poly4'):
            p = replace(radial(True),cutoff_function=cutoff,cutoff_alpha=.2)
            result = evaluate(s,[p])
            energies = [evaluate(replace(s,positions=((0.,0.,0.),(1.2+sign*1e-6,.1,.2))),[p]).energy for sign in (-1,1)]
            self.assertAlmostEqual(result.forces[1][0],-(energies[1]-energies[0])/2e-6,delta=3e-10)

    def test_bad_counts_indices_models_and_partial_normalization(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            for kind in ('weights','metadata','scaling','function','activation','charge','normalization'):
                fixture(path)
                source = path/'input.nn'
                if kind == 'weights':
                    f = path/'weights.001.data'
                    f.write_text('\n'.join(f.read_text().splitlines()[:-1])+'\n')
                elif kind == 'metadata':
                    f = path/'weights.001.data'
                    f.write_text(f.read_text().replace(' a 1 0 1 1 1',' a 2 0 1 1 1'))
                elif kind == 'scaling':
                    f = path/'scaling.data'
                    f.write_text(f.read_text().replace('1 1 0','1 2 0'))
                else:
                    content = source.read_text()
                    content = (content.replace('H 2 H','H 12 H') if kind == 'function' else
                               content.replace('t l','unknown l') if kind == 'activation' else
                               content+'nnp_type 1\n' if kind == 'charge' else
                               content.replace('conv_length 1.7\n',''))
                    source.write_text(content)
                with self.assertRaises(ValueError):
                    NeuralNetworkPotential.from_n2p2(path,type_elements=MAPPING)


@skipUnless(np is not None,'requires arrays extra')
class Persistence(TestCase):
    def test_n2p2_runfile_embeds_all_files_and_exact_protocol_state(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        s = state()
        with TemporaryDirectory() as tmp:
            directory,source,saved = Path(tmp)/'model',Path(tmp)/'run.json',Path(tmp)/'saved.npz'
            fixture(directory,cutoff=6,activation='p')
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,box=s.cell.lengths,potentials=dict(neural_network=dict(file=directory.name,format='n2p2',
                    type_elements=MAPPING,cflength=.8,cfenergy=1.6)),dt=.0005,stages=[
                    dict(name='nve',steps=3),dict(name='nvt',steps=4,nvt=dict(temperature=.1,tdamp=.3))])))
            frames = list(run_protocol(read_run(source),pressure=True))
            shutil.rmtree(directory)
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

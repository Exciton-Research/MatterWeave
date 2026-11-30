"""Typed radial kernels, source tables, conservative work and nested persistence."""

from dataclasses import replace
from itertools import product
import json
from math import exp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (BornMayerHuggins,Buckingham,Cell,Morse,PeriodicImages,RadialMixture,
                        SoftPair,SpecialBonds,State,Yukawa,evaluate,read_lammps_data)
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def model(mode='none'):
    return RadialMixture(((1,1,Morse(depth=.4,alpha=1.2,length=1.1,cutoff=2.7,cutoff_mode=mode)),
        (1,2,BornMayerHuggins(amplitude=2.,rho=.4,sigma=.8,dispersion=.3,repulsion=.1,cutoff=3.2,cutoff_mode=mode)),
        (2,2,Yukawa(amplitude=-.3,kappa=.8,cutoff=3.,cutoff_mode=mode))))


def system():
    return State(range(3),(1.,2.,1.),((1.,2.,3.),(2.2,2.2,3.1),(3.5,2.5,3.2)),
        ((.1,-.05,.02),(-.1,.03,.04),(.02,.01,-.05)),Cell((10.,11.,12.),(.4,-.3,.2)),types=(1,2,2))


class RadialPairTables(TestCase):
    def test_born_analytic_energy_force_and_signed_coefficients(self):
        s=State((0,1),(1.,2.),((1.2,0.,0.),(0.,)*3),((0.,)*3,)*2)
        for C,D in ((.3,.1),(-.3,-.1),(0.,0.)):
            p=BornMayerHuggins(amplitude=2.,rho=.4,sigma=.8,dispersion=C,repulsion=D)
            result=evaluate(s,[p],virial=True)
            energy=2*exp(-1)-C/1.2**6+D/1.2**8
            force=5*exp(-1)-6*C/1.2**7+8*D/1.2**9
            self.assertAlmostEqual(result.energy,energy,delta=4e-16)
            self.assertAlmostEqual(result.forces[0][0],force,delta=2e-15)
            self.assertAlmostEqual(result.virial[0],1.2*force,delta=3e-15)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with self.assertRaises(ValueError):BornMayerHuggins(rho=0.)

    def test_mixed_pair_sum_and_cartesian_affine_gradients(self):
        s=system();h=1e-6
        for mode in ('none','energy_shift','force_shift'):
            p=model(mode);actual=evaluate(s,[p],virial=True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            independent=0.
            for i in range(3):
                for j in range(i):
                    child=p._parameters[s.types[i],s.types[j]]
                    pair=State((0,1),(1.,1.),(s.positions[i],s.positions[j]),((0.,)*3,)*2,s.cell)
                    independent+=evaluate(pair,[child]).energy
            self.assertAlmostEqual(actual.energy,independent,delta=2e-16)
            for i,axis in product(range(3),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(values[1]-values[0])/(2*h),delta=4e-10)
            for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-1,1):
                    x=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in s.positions]
                    values.append(evaluate(replace(s,positions=x,cell=None),[p]).energy)
                self.assertAlmostEqual(actual.virial[index],-(values[1]-values[0])/(2*h),delta=4e-10)

    def test_cutoffs_are_per_child_and_molecular_images_are_explicit(self):
        s=system();p=model()
        weights=SpecialBonds(((0,1),(1,2)),(.5,.3,1.))
        self.assertNotEqual(evaluate(s,[p]).energy,evaluate(s,[replace(p,special_bonds=weights)]).energy)
        short=replace(p,pairs=tuple((a,b,replace(child,cutoff=1.)) for a,b,child in p.pairs))
        self.assertEqual(evaluate(s,[short]).energy,0.)
        child=BornMayerHuggins(amplitude=2.,rho=.4,sigma=.8,dispersion=.3,repulsion=.1,cutoff=2.8)
        image=PeriodicImages(RadialMixture(((1,1,child),)))
        one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((2.,)*3))
        actual=evaluate(one,[image],virial=True)
        pair=State((0,1),(1.,1.),((0.,)*3,(2.,0.,0.)),((0.,)*3,)*2)
        self.assertAlmostEqual(actual.energy,3*evaluate(pair,[child]).energy,delta=1e-16)
        self.assertEqual(actual.forces,((0.,)*3,))
        self.assertNotEqual(actual.virial,(0.,)*6)

    def test_invalid_child_models_and_singular_geometry(self):
        for pairs in ((),((1,1,{}),),((1,1,object()),),((1,1,Morse(search='all')),),
            ((1,1,Morse(special_bonds=SpecialBonds(((0,1),),(0.,1.,1.)))),),
            ((1,1,Morse()),(1,1,Yukawa())),((True,1,Morse()),)):
            with self.assertRaises(ValueError):RadialMixture(pairs)
        with self.assertRaisesRegex(ValueError,'explicit model'):
            evaluate(system(),[RadialMixture(((1,1,Morse()),))])
        s=State((0,1),(1.,1.),((0.,)*3,)*2,((0.,)*3,)*2)
        with self.assertRaises(ValueError):evaluate(s,[RadialMixture(((1,1,BornMayerHuggins()),))])
        soft=RadialMixture(((1,1,SoftPair(amplitude=.3)),))
        self.assertEqual(evaluate(s,[soft]).forces,((0.,)*3,)*2)
        self.assertEqual(evaluate(s,[soft]).energy,.6)
        smooth=SoftPair(amplitude=.3,cutoff_mode='force_shift')
        self.assertEqual(evaluate(s,[smooth]).forces,((0.,)*3,)*2)
        self.assertEqual(evaluate(s,[RadialMixture(((1,1,smooth),))]).forces,((0.,)*3,)*2)

    @skipUnless(np is not None,'requires arrays extra')
    def test_source_radial_table_import_and_deleted_protocol_restart(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        for style,values in (('morse',' .4 1.2 1.1'),('buck',' 2 .4 .2'),('born',' 2 .4 .8 .3 .1'),
            ('yukawa',' .3'),('soft',' .3')):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';source=root/'run.json'
                rows='\n'.join(str(a)+' '+str(b)+values+' 3' for a,b in ((1,1),(1,2),(2,2)))
                data.write_text('Radial pair table\n\n3 atoms\n2 atom types\n'
                    '0 10 xlo xhi\n0 11 ylo yhi\n0 12 zlo zhi\n\nMasses\n\n1 1\n2 2\n'
                    '\nPairIJ Coeffs # '+style+'\n\n'+rows+'\n\nAtoms # atomic\n\n'
                    '1 1 1 2 3\n2 2 2.2 2.2 3.1\n3 2 3.5 2.5 3.2\n')
                kwargs=dict(kappa=.8) if style=='yukawa' else {}
                parsed=read_lammps_data(data).radial_pairs(style,cutoff_mode='energy_shift',**kwargs)
                p=RadialMixture(parsed)
                entry=dict(style='radial_mixture',lammps_coefficients=style,cutoff_mode='energy_shift',**kwargs)
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),dt=.0001,
                    potentials=[entry],stages=[dict(name='free',steps=3),dict(name='thermal',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source)
                self.assertEqual(run.potentials[0],p)
                frames=list(run_protocol(run,pressure=True))
                checkpoint=root/'restart.npz';save_checkpoint(checkpoint,frames[2]);data.unlink();source.unlink()
                for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces'):
                        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__=='__main__':
    import unittest
    unittest.main()

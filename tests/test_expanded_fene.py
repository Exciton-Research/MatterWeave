"""Shifted nonlinear springs, conservative branches, exclusions and persistence."""

from dataclasses import replace
from itertools import product
import json
from math import log1p,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import Cell,ExpandedFENEBonds,FENEBonds,State,evaluate,read_lammps_data
from matterweave.native import potential_from_spec,potential_spec

try:
    import numpy as np
except ImportError:
    np = None


def model(shift=.25,epsilon=.2):
    return ExpandedFENEBonds(((0,1,1),(1,2,2)),((1,3.,1.8,epsilon,.7,shift),(2,2.,1.6,.1,.6,-.15)))


def system():
    return State(range(3),(1.,2.,1.),((1.,2.,3.),(2.,2.2,3.1),(2.8,2.5,3.2)),
        ((.1,-.05,.02),(-.1,.03,.04),(.02,.01,-.05)),Cell((8.,9.,10.),(.4,-.3,.2)),types=(1,2,1))


class ExpandedPolymerBonds(TestCase):
    def test_analytic_positive_negative_and_unshifted_branches(self):
        for shift,r in ((.2,.9),(-.2,.6),(0.,.7),(1.2,.65),(1.2,.3)):
            s=State((0,1),(1.,2.),((r,0.,0.),(0.,)*3),((0.,)*3,)*2)
            p=ExpandedFENEBonds(((0,1,1),),((1,3.,1.8,.2,.7,shift),))
            q=r-shift;ratio=q*q/1.8**2
            energy=-.5*3.*1.8**2*log1p(-ratio)
            force=-3.*q/(1-ratio)
            if abs(q)<2**(1/6)*.7:
                t=(.7/q)**6;energy+=.8*t*(t-1)+.2;force+=4.8*t*(2*t-1)/q
            actual=evaluate(s,[p],virial=True)
            self.assertAlmostEqual(actual.energy,energy,delta=2e-13)
            self.assertAlmostEqual(actual.forces[0][0],force,delta=3e-12)
            self.assertAlmostEqual(actual.virial[0],r*force,delta=3e-12)
            self.assertEqual(actual.forces[0],tuple(-x for x in actual.forces[1]))
            if shift==0.:
                old=evaluate(s,[FENEBonds(((0,1),),3.,1.8,.2,.7)],virial=True)
                self.assertAlmostEqual(old.energy,actual.energy,delta=2e-14)
                self.assertAlmostEqual(old.forces[0][0],actual.forces[0][0],delta=3e-13)

    def test_cartesian_affine_derivatives_images_and_serialization(self):
        s=system();h=1e-6
        for p in (model(),model(-.2),model(.25,0.)):
            actual=evaluate(s,[p],virial=True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            for i,axis in product(range(3),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                    values.append(evaluate(replace(s,positions=x),[p]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(values[1]-values[0])/(2*h),delta=2e-8)
            for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):
                values=[]
                for sign in (-1,1):
                    x=[tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row)) for row in s.positions]
                    values.append(evaluate(replace(s,positions=x,cell=None),[p]).energy)
                self.assertAlmostEqual(actual.virial[index],-(values[1]-values[0])/(2*h),delta=3e-8)
            x=[tuple(a+b for a,b in zip(row,s.cell.cartesian((i-1,2-i,i%2)))) for i,row in enumerate(s.positions)]
            other=evaluate(replace(s,positions=x),[p],virial=True)
            self.assertAlmostEqual(other.energy,actual.energy,delta=2e-13)
            ids=(100,-4,18)
            mapped=replace(p,bonds=[(ids[i],ids[j],t) for i,j,t in p.bonds])
            self.assertEqual(evaluate(replace(s,ids=ids),[mapped]),evaluate(s,[p]))

    def test_domain_zero_repulsion_and_invalid_input(self):
        p=ExpandedFENEBonds(((0,1,1),),((1,3.,1.5,.2,.7,2.),))
        for r in (.5,3.5,4.,2.,0.):
            s=State((0,1),(1.,1.),((r,0.,0.),(0.,)*3),((0.,)*3,)*2)
            with self.assertRaises(ValueError):evaluate(s,[p])
        s=State((0,1),(1.,1.),((2.,0.,0.),(0.,)*3),((0.,)*3,)*2)
        zero=replace(p,coefficients=((1,3.,1.5,0.,.7,2.),))
        self.assertEqual(evaluate(s,[zero]).energy,0.)
        self.assertEqual(evaluate(s,[zero]).forces,((0.,)*3,)*2)
        origin=replace(zero,coefficients=((1,3.,1.5,0.,.7,0.),))
        self.assertEqual(evaluate(replace(s,positions=((0.,)*3,)*2),[origin]).forces,((0.,)*3,)*2)
        for coeff in ((1,-1.,1.5,.2,.7,.2),(1,3.,0.,.2,.7,.2),(1,3.,1.5,-.2,.7,.2),
            (1,3.,1.5,.2,0.,.2),(1,3.,1.5,.2,.7,float('nan')),(1,3.,1.5,.2,.7,True),(1,3.)):
            with self.assertRaises(ValueError):replace(p,coefficients=(coeff,))
        for rows in (((0,0,1),),((0,1,2),),((0,1,1),(1,0,1))):
            with self.assertRaises(ValueError):replace(p,bonds=rows)

    @skipUnless(np is not None,'requires arrays extra')
    def test_import_nonbonded_exclusions_and_deleted_protocol_restart(self):
        from matterweave.checkpoint import restart,save_checkpoint
        from matterweave.protocol import run_protocol
        from matterweave.runfile import read_run
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'system.data';source=root/'run.json'
            data.write_text('Expanded bonds\n\n3 atoms\n2 bonds\n1 atom types\n1 bond types\n'
                '0 8 xlo xhi\n0 9 ylo yhi\n0 10 zlo zhi\n\nMasses\n\n1 1\n'
                '\nBond Coeffs # fene/expand\n\n1 3 1.8 .2 .7 .25\n\nAtoms # full\n\n'
                '1 1 1 0 1 2 3\n2 1 1 0 2 2.2 3.1\n3 1 1 0 2.8 2.5 3.2\n\nBonds\n\n1 1 1 2\n2 1 2 3\n')
            spec=dict(version=1,system=dict(file=data.name),dt=.0001,
                potentials=[dict(style='expanded_fene_bonds',topology='system',lammps_coefficients='fene/expand'),
                    dict(style='lennard_jones',epsilon=.1,sigma=.3,cutoff=2.5)],
                special_bonds=dict(lj=[0,1,1],coul=[0,1,1]),
                stages=[dict(name='free',steps=3),dict(name='thermal',steps=3,nvt=dict(temperature=.1,tdamp=.3))])
            source.write_text(json.dumps(spec))
            self.assertEqual(read_lammps_data(data).typed_coefficients('Bonds','fene/expand'),((1,3.,1.8,.2,.7,.25),))
            run=read_run(source)
            pair=next(p for p in run.potentials if hasattr(p,'special_bonds'))
            dimer=State((0,2),(1.,1.),(run.state.positions[0],run.state.positions[2]),((0.,)*3,)*2)
            self.assertEqual(evaluate(run.state,[pair]).energy,
                evaluate(dimer,[replace(pair,special_bonds=None)]).energy)
            frames=list(run_protocol(run,pressure=True))
            checkpoint=root/'restart.npz';save_checkpoint(checkpoint,frames[2])
            data.unlink();source.unlink()
            for a,b in zip(restart(checkpoint,steps=None,pressure=True),frames[2:]):
                for name in ('positions','velocities','forces'):
                    np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)


if __name__=='__main__':
    import unittest
    unittest.main()

"""Sphere contact geometry, iterative coordination removal and image multiplicities."""

from dataclasses import replace
from itertools import combinations,product
from math import hypot,sqrt
from random import Random
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,contact_numbers,rattler_analysis,RattlerAnalysis,
    SpecialBonds,ImageSpecialBonds)

try:
    import numpy as np
except ImportError:
    np=None


def chain(n=9,spacing=.9):
    return State(tuple(17+6*i for i in range(n)),(1.,)*n,tuple((spacing*i,0.,0.) for i in range(n)),((0.,)*3,)*n,radii=(.5,)*n)


def core_branch():
    positions=((0.,0.,0.),(.8,0.,0.),(.4,sqrt(3)*.4,0.),(1.6,0.,0.),(2.4,0.,0.))
    return State(range(5),(1.,)*5,positions,((0.,)*3,)*5,radii=(.5,)*5)


def oracle(s,minimum,cutoff,ids=None,max_iterations=None):
    """Independent repeated graph reconstruction with simultaneous removals."""
    selected=set(s.ids if ids is None else ids);alive=set(selected);flags=[0]*len(s.ids);rounds=[None]*len(s.ids);iteration=0
    def degrees():
        return tuple(sum(other in alive and other!=pid and hypot(*s.displacement(i,j))<(cutoff(i,j) if callable(cutoff) else cutoff) for j,other in enumerate(s.ids)) if pid in alive else 0 for i,pid in enumerate(s.ids))
    initial=degrees()
    while True:
        counts=degrees();removed={pid for pid,count in zip(s.ids,counts) if pid in alive and count<minimum}
        if not removed or max_iterations is not None and iteration>=max_iterations:return tuple(flags),initial,counts,tuple(rounds),iteration,not removed
        iteration+=1;alive-=removed
        for i,pid in enumerate(s.ids):
            if pid in removed:flags[i]=1;rounds[i]=iteration


class ContactAnalysisPhysics(TestCase):
    def test_closed_touching_and_overlapping_sphere_counts_with_two_groups(self):
        touching=chain(3,1.);self.assertEqual(contact_numbers(touching),(1,2,1));self.assertEqual(rattler_analysis(touching,1).initial_counts,(0,0,0));self.assertEqual(rattler_analysis(touching,1).flags,(1,1,1))
        s=chain(3);self.assertEqual(contact_numbers(s),(1,2,1));self.assertEqual(contact_numbers(s,ids=(s.ids[0],s.ids[2]),neighbor_ids=(s.ids[1],)),(1,0,1));self.assertEqual(contact_numbers(s,ids=(s.ids[1],),neighbor_ids=(s.ids[0],)),(0,1,0));self.assertEqual(contact_numbers(s,neighbor_ids=()),(0,0,0))
        self.assertEqual(contact_numbers(replace(s,radii=(1.3,)*3)),(2,2,2));overlap=replace(s,positions=((0.,)*3,)*3);self.assertEqual(contact_numbers(overlap),(2,2,2))

    def test_synchronous_chain_removal_limits_and_stable_core(self):
        s=chain();r=rattler_analysis(s,2);self.assertIsInstance(r,RattlerAnalysis);self.assertEqual(r.flags,(1,)*9);self.assertEqual(r.removal_rounds,(1,2,3,4,5,4,3,2,1));self.assertEqual(r.rounds,5);self.assertTrue(r.converged)
        partial=rattler_analysis(s,2,max_iterations=2);self.assertEqual(partial.flags,(1,1,0,0,0,0,0,1,1));self.assertFalse(partial.converged);self.assertEqual(partial.remaining_counts,(0,0,1,2,2,2,1,0,0))
        s=core_branch();r=rattler_analysis(s,2);self.assertEqual(r.flags,(0,0,0,1,1));self.assertEqual(r.removal_rounds,(None,None,None,2,1));self.assertEqual(r.survivors,(0,1,2));self.assertEqual(r.count,2);self.assertTrue(r.converged)
        selected=rattler_analysis(s,2,ids=(0,1,2));self.assertEqual(selected.flags,(0,)*5);self.assertEqual(selected.survivors,(0,1,2));self.assertEqual(selected.initial_counts,(2,2,2,0,0));self.assertEqual(selected.rounds,0)

    def test_independent_rebuilt_graphs_for_random_groups_and_partial_iterations(self):
        rng=Random(61)
        for case in range(12):
            positions=tuple(tuple(rng.uniform(-1,1) for k in range(3)) for i in range(10));s=State(range(10),(1.,)*10,positions,((0.,)*3,)*10)
            for group,limit,minimum in product((None,s.ids[::2]),(None,1,2),(1,2,3)):
                expected=oracle(s,minimum,1.1,group,limit);r=rattler_analysis(s,minimum,cutoff=1.1,ids=group,max_iterations=limit);self.assertEqual((r.flags,r.initial_counts,r.remaining_counts,r.removal_rounds,r.rounds,r.converged),expected)

    def test_typed_cutoffs_exclusions_zero_cutoff_and_live_radii(self):
        s=replace(chain(3),types=(1,2,3));table=((1,1,0.),(1,2,1.1),(1,3,0.),(2,2,0.),(2,3,1.1),(3,3,0.));r=rattler_analysis(s,2,type_cutoffs=table);self.assertEqual(r.removal_rounds,(1,2,1));self.assertEqual(rattler_analysis(s,0,cutoff=0.).flags,(0,)*3);self.assertEqual(rattler_analysis(s,1,cutoff=0.).flags,(1,)*3)
        excluded=SpecialBonds(((s.ids[0],s.ids[1]),),lj=(0.,0.,0.),coul=(0.,0.,0.));self.assertEqual(contact_numbers(s,special_bonds=excluded),(0,1,1));self.assertEqual(rattler_analysis(s,1,special_bonds=excluded).flags,(1,0,0))
        kept=SpecialBonds(((s.ids[0],s.ids[1]),),lj=(.1,0.,0.),coul=(0.,0.,0.));self.assertEqual(contact_numbers(s,special_bonds=kept),(1,2,1))

    def test_complete_self_images_supercell_identity_and_extreme_units(self):
        small=State((17,),(1.,),((0.,)*3,),((0.,)*3,),Cell((1.,)*3),radii=(.51,));positions=tuple(tuple(map(float,row)) for row in product(range(3),repeat=3));large=State(range(27),(1.,)*27,positions,((0.,)*3,)*27,Cell((3.,)*3),radii=(.51,)*27);self.assertEqual(contact_numbers(small,images=True),(6,));self.assertEqual(set(contact_numbers(large)),{6})
        for minimum in (6,7):
            a=rattler_analysis(small,minimum,images=True);b=rattler_analysis(large,minimum);self.assertEqual(set(a.flags),set(b.flags));self.assertEqual(a.rounds,b.rounds)
        s=core_branch();expected=rattler_analysis(s,2)
        for scale in (1e-200,1e-160,1e200):
            t=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions),radii=tuple(v*scale for v in s.radii),masses=tuple(v/scale for v in s.masses));self.assertEqual(contact_numbers(t),contact_numbers(s));self.assertEqual(rattler_analysis(t,2).flags,expected.flags)

    def test_long_chain_empty_group_and_validation(self):
        s=chain(1001);r=rattler_analysis(s,2);self.assertEqual(r.count,1001);self.assertEqual(r.rounds,501);self.assertEqual(r.removal_rounds[500],501)
        self.assertEqual(rattler_analysis(s,2,ids=()).count,0);self.assertEqual(rattler_analysis(s,0).flags,(0,)*1001)
        for kwargs in (dict(minimum_contacts=-1),dict(minimum_contacts=True),dict(max_iterations=0),dict(max_iterations=True),dict(max_terms=1),dict(max_pairs=1),dict(ids=(999999,)),dict(images=1),dict(cutoff=-1.),dict(type_cutoffs=((1,1,1.),(1,1,2.)))):
            with self.assertRaises(ValueError):rattler_analysis(chain(3),**kwargs)
        for function in (contact_numbers,rattler_analysis):
            with self.assertRaises(ValueError):function(replace(chain(3),radii=None,angular_velocities=None))
            with self.assertRaises(ValueError):function(chain(3),special_bonds=ImageSpecialBonds(()))


@skipUnless(np is not None,'requires arrays extra')
class ContactAnalysisContinuation(TestCase):
    def test_contacts_and_pruning_after_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=core_branch();s=replace(s,positions=tuple(tuple(v+3 for v in row) for row in s.positions),cell=Cell((10.,)*3));p=NMPair(epsilon=.003)
        def observable(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return contact_numbers(current),rattler_analysis(current,2)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.5,)*5),dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

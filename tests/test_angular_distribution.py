"""Typed shell angle counts, endpoint conventions and independent triangles."""

from dataclasses import replace
from itertools import combinations,product
from math import acos,cos,hypot,pi,sin
from unittest import TestCase,skipUnless

from matterweave import State,Cell,AngularDistribution,angular_distribution,SpecialBonds
from tests.test_mofff import system
from tests.test_ackland import profiles

try:
    import numpy as np
except ImportError:
    np=None


def triangle():
    return State((17,23,41),(1.,)*3,((0.,0.,0.),(1.,0.,0.),(0.,1.,0.)),((0.,)*3,)*3,types=(1,2,3))


def oracle(s,cutoff,bins=37,ordinate='degree',ids=None):
    selected=set(s.ids if ids is None else ids);counts=[0]*bins
    for i,pid in enumerate(s.ids):
        if pid not in selected:continue
        neighbors=[j for j,qid in enumerate(s.ids) if j!=i and qid in selected and hypot(*s.displacement(i,j))<=cutoff]
        for j,k in combinations(neighbors,2):
            a=hypot(*s.displacement(i,j));b=hypot(*s.displacement(i,k));c=hypot(*s.displacement(j,k));co=max(-1.,min(1.,(a*a+b*b-c*c)/(2*a*b)));angle=acos(co);position=(co+1)*bins/2 if ordinate=='cosine' else angle*bins/pi;index=int(position)
            if 0<=index<bins:counts[index]+=1
    return tuple(counts)


class AngularDistributionPhysics(TestCase):
    def test_exact_right_triangle_probability_and_cumulative_counts(self):
        r=angular_distribution(triangle(),2.,bins=12);self.assertIsInstance(r,AngularDistribution);expected=[0]*12;expected[3]=2;expected[6]=1;self.assertEqual(tuple(row[0] for row in r.counts),tuple(expected));self.assertEqual(r.center_counts,(3,));self.assertEqual(r.coordination[-1],(1.,));self.assertAlmostEqual(sum(row[0]*15 for row in r.probabilities),1.,delta=2e-16);self.assertEqual(r.rows[3],(52.5,2/45,2/3))

    def test_typed_shells_inclusive_bounds_unique_pairs_and_group_membership(self):
        s=triangle();s=replace(s,positions=((0.,)*3,(1.,0.,0.),(0.,2.,0.)));triples=((1,2,3,1.,1.2,1.5,2.),(1,3,2,1.5,2.,1.,1.2),(1,'*','*',0.,2.,0.,2.));r=angular_distribution(s,triples=triples,bins=37);self.assertEqual(tuple(sum(row[k] for row in r.counts) for k in range(3)),(1,1,1));self.assertEqual(r.center_counts,(1,1,1));self.assertEqual(r.coordination[-1],(1.,1.,1.))
        self.assertEqual(angular_distribution(s,2.1,ids=(17,23)).coordination[-1],(0.,));self.assertEqual(angular_distribution(s,2.1,ids=()).center_counts,(0,))
        excluded=SpecialBonds(((17,23),),lj=(0.,0.,0.),coul=(0.,0.,0.));self.assertEqual(angular_distribution(s,triples=triples,special_bonds=excluded).coordination[-1],(0.,0.,0.));retained=SpecialBonds(((17,23),),lj=(1e-50,0.,0.),coul=(0.,0.,0.));self.assertEqual(angular_distribution(s,triples=triples,special_bonds=retained).coordination[-1],(1.,1.,1.))

    def test_half_open_angular_endpoints_for_each_ordinate(self):
        s=replace(triangle(),types=(1,2,2));definition=((1,2,2,0.,2.,0.,2.),)
        for parallel in (False,True):
            t=replace(s,positions=((0.,)*3,(1.,0.,0.),((2. if parallel else -1.),0.,0.)))
            for ordinate in ('degree','radian','cosine'):
                r=angular_distribution(t,triples=definition,ordinate=ordinate,bins=37);count=sum(row[0] for row in r.counts);self.assertEqual(count,int(parallel if ordinate!='cosine' else not parallel))
                if count:self.assertEqual(r.counts[0],(1,))

    def test_independent_law_of_cosines_rotation_and_extreme_units(self):
        s=replace(system(),cell=None)
        for ordinate in ('degree','radian','cosine'):
            a=angular_distribution(s,2.8,bins=37,ordinate=ordinate);self.assertEqual(tuple(row[0] for row in a.counts),oracle(s,2.8,ordinate=ordinate));angle=.37;rotate=lambda v:(cos(angle)*v[0]-sin(angle)*v[1],sin(angle)*v[0]+cos(angle)*v[1],v[2]);self.assertEqual(angular_distribution(replace(s,positions=tuple(rotate(row) for row in s.positions)),2.8,bins=37,ordinate=ordinate).counts,a.counts)
            for scale in (1e-200,1e-160,1e200):
                r=angular_distribution(replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions)),2.8*scale,bins=37,ordinate=ordinate);self.assertEqual(r.counts,a.counts);self.assertEqual(r.probabilities,a.probabilities);self.assertEqual(r.coordination,a.coordination)

    def test_primitive_image_shells_resource_limits_and_overlap_validation(self):
        for (s,cut),(large,_) in zip(profiles(True),profiles()):
            a=angular_distribution(s,cut,bins=37,ordinate='cosine',images=True);b=angular_distribution(large,cut,bins=37,ordinate='cosine');self.assertEqual(a.coordination[-1],b.coordination[-1])
            for first,second in zip(a.probabilities,b.probabilities):self.assertAlmostEqual(first[0],second[0],delta=3e-15)
        s=triangle()
        for kwargs in (dict(bins=0),dict(bins=True),dict(ordinate='degrees'),dict(max_terms=1),dict(max_values=1),dict(max_pairs=1),dict(ids=(999,)),dict(images=1)):
            with self.assertRaises(ValueError):angular_distribution(s,2.,**kwargs)
        for triples in ((),((1,2,3),),((1,2,3,1.,1.,0.,2.),)):
            with self.assertRaises(ValueError):angular_distribution(s,triples=triples)
        with self.assertRaises(ValueError):angular_distribution(s)
        overlap=replace(s,positions=((0.,)*3,(0.,)*3,(1.,0.,0.)))
        with self.assertRaises(ValueError):angular_distribution(overlap,2.)
        self.assertEqual(angular_distribution(overlap,triples=((1,2,4,0.,2.,0.,2.),)).coordination[-1],(0.,))


@skipUnless(np is not None,'requires arrays extra')
class AngularDistributionContinuation(TestCase):
    def test_histograms_after_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observable(frame):return angular_distribution(replace(s,positions=frame.positions,cell=frame.settings.cell or Cell(frame.settings.box)),2.8,bins=37)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3])
                for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):self.assertEqual(observable(a),observable(b))

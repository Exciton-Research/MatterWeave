"""Independent crystal geometry, partial RDF normalization and snapshot analysis."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
from math import cos,hypot,isclose,pi,sin,sqrt
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,SpecialBonds,ImageSpecialBonds,coordination_numbers,
    centrosymmetry,radial_distribution,RadialDistribution)


try:
    import numpy as np
except ImportError:
    np=None


def cluster():
    return State((11,27,38,49,62),(1.,)*5,((1.,1.,1.),(2.13,1.17,1.08),(.63,2.21,1.36),(1.37,.43,2.18),(2.35,2.23,1.77)),((0.,)*3,)*5,Cell((8.,9.,10.),(.3,-.2,.4)),types=(1,2,2,3,1))


def crystal(kind='fcc',cells=3,defect=False):
    basis=((0.,0.,0.),(0.,.5,.5),(.5,0.,.5),(.5,.5,0.)) if kind=='fcc' else ((0.,0.,0.),(.5,.5,.5))
    positions=[tuple(2*(a+b) for a,b in zip(shift,point)) for shift in product(range(cells),repeat=3) for point in basis]
    if defect:positions[0]=tuple(v+d for v,d in zip(positions[0],(.073,-.041,.029)))
    return State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((2.*cells,)*3),types=tuple(1+i%2 for i in range(len(positions))))


def brute_neighbors(s,cutoff,images=False):
    """Explicit directed copies and Cartesian distances; no native neighbor helper."""
    stars=[[] for _ in s.ids];axes=[range(-4,5) if p else (0,) for p in (s.cell.periodic if s.cell else (False,)*3)]
    for i,x in enumerate(s.positions):
        for j,y in enumerate(s.positions):
            candidates=[]
            for shift in product(*axes):
                if i==j and not any(shift):continue
                move=s.cell.cartesian(shift) if s.cell else (0.,)*3;delta=tuple(b+d-a for a,b,d in zip(x,y,move));r=hypot(*delta);candidates.append((r,j,delta))
            if not images:
                if i==j:continue
                candidates=[min(candidates)]
            stars[i].extend(row for row in candidates if row[0]<cutoff)
    return stars


def centro_oracle(star,n):
    if len(star)<n:return 0.
    with localcontext() as ctx:
        ctx.prec=80;closest=sorted(star)[:n];values=[]
        for i in range(n):
            for j in range(i+1,n):values.append(sum((Decimal(a)+Decimal(b))**2 for a,b in zip(closest[i][2],closest[j][2])))
        return float(sum(sorted(values)[:n//2]))


class SnapshotStructure(TestCase):
    def test_independent_coordination_types_groups_strict_cutoff_and_duplicates(self):
        s=cluster();cutoff=1.85;stars=brute_neighbors(s,cutoff);expected=tuple(len(row) for row in stars);self.assertEqual(coordination_numbers(s,cutoff),expected)
        centers=(11,38,62);neighbors=(27,38,49);selected=({1,2},{2},{3});expected=tuple(tuple(sum(s.ids[j] in neighbors and s.types[j] in types for _,j,_ in row) if pid in centers else 0 for types in selected) for pid,row in zip(s.ids,stars))
        self.assertEqual(coordination_numbers(s,cutoff,type_sets=('1*2',2,(3,)),ids=centers,neighbor_ids=neighbors),expected)
        line=State((0,1,2),(1.,)*3,((0.,0.,0.),(1.,0.,0.),(0.,0.,0.)),((0.,)*3,)*3)
        self.assertEqual(coordination_numbers(line,1.),(1,0,1));self.assertEqual(coordination_numbers(line,1.01),(2,2,2))
        self.assertEqual(coordination_numbers(s,cutoff,ids=()),(0,)*5)

    def test_centrosymmetry_independent_neighbor_pair_selection_and_axes(self):
        s=cluster();stars=brute_neighbors(s,2.8);a=centrosymmetry(s,2.8,4);expected=tuple(centro_oracle(row,4) for row in stars)
        for x,y in zip(a,expected):self.assertAlmostEqual(x,y,delta=2e-15)
        rows=centrosymmetry(s,2.8,4,axes=True)
        for value,row in zip(a,rows):
            self.assertEqual(value,row[0]);u,v,w=row[1:4],row[4:7],row[7:10]
            for vector in (u,v,w):self.assertAlmostEqual(hypot(*vector),1.,delta=3e-16)
            self.assertAlmostEqual(sum(x*y for x,y in zip(u,w)),0.,delta=3e-16);self.assertAlmostEqual(sum(x*y for x,y in zip(v,w)),0.,delta=3e-16)
        order=(4,2,0,3,1);permuted=replace(s,ids=tuple(s.ids[i] for i in order),masses=tuple(s.masses[i] for i in order),positions=tuple(s.positions[i] for i in order),velocities=tuple(s.velocities[i] for i in order),types=tuple(s.types[i] for i in order));self.assertEqual(centrosymmetry(permuted,2.8,4),tuple(a[i] for i in order))
        angle=.37;rotate=lambda v:(cos(angle)*v[0]-sin(angle)*v[1],sin(angle)*v[0]+cos(angle)*v[1],v[2]);rotated=replace(s,cell=None,positions=tuple(rotate(v) for v in s.positions));actual=centrosymmetry(rotated,2.8,4,axes=True)
        for before,after in zip(rows,actual):
            self.assertAlmostEqual(before[0],after[0],delta=4e-15)
            for start in (1,4,7):
                for x,y in zip(rotate(before[start:start+3]),after[start:start+3]):self.assertAlmostEqual(x,y,delta=2e-15)
        # The two smallest pair sums can share a neighbor: do not solve an
        # optimal disjoint-pair matching in place of the source definition.
        positions=((0.,0.,0.),(1.,0.,0.),(-1.,0.,0.),(-1.01,0.,0.),(3.,0.,0.));t=State(range(5),(1.,)*5,positions,((0.,)*3,)*5)
        self.assertAlmostEqual(centrosymmetry(t,4.,4,ids=(0,))[0],.0001,delta=3e-18)
        self.assertEqual(centrosymmetry(s,.1,4,axes=True),((0.,)*10,)*5)
        self.assertEqual(centrosymmetry(t,4.,2,axes=True)[0][4:],(0.,)*6)

    def test_perfect_and_defective_fcc_bcc_lattices_and_unit_scaling(self):
        for kind,n,cutoff in (('fcc',12,1.6),('bcc',8,1.9)):
            s=crystal(kind);self.assertEqual(coordination_numbers(s,cutoff),(n,)*len(s.ids));self.assertEqual(centrosymmetry(s,cutoff,kind),(0.,)*len(s.ids))
            defect=crystal(kind,defect=True);values=centrosymmetry(defect,cutoff,kind);self.assertGreater(values[0],.01)
            expected=n*(.073**2+.041**2+.029**2)*2;self.assertAlmostEqual(values[0],expected,delta=3e-15)
        s=cluster();original=centrosymmetry(s,2.8,4)
        for scale in (.01,100.):
            scaled=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions),cell=Cell(tuple(v*scale for v in s.cell.lengths),tuple(v*scale for v in s.cell.tilts)))
            self.assertEqual(coordination_numbers(s,1.85),coordination_numbers(scaled,1.85*scale))
            for a,b in zip(original,centrosymmetry(scaled,2.8*scale,4)):self.assertAlmostEqual(a,b/scale**2,delta=8e-15)

    def test_complete_periodic_copies_wrapping_and_image_molecular_topology(self):
        for tilted in (False,True):
            s=State((0,1),(1.,)*2,((.2,.3,.4),(.9,.8,.7)),((0.,)*3,)*2,Cell((1.7,1.9,2.1),(.2,-.1,.3) if tilted else (0.,)*3),types=(1,2));cutoff=2.4;stars=brute_neighbors(s,cutoff,True)
            self.assertEqual(coordination_numbers(s,cutoff,images=True),tuple(len(row) for row in stars))
            for a,b in zip(centrosymmetry(s,cutoff,8,images=True),(centro_oracle(row,8) for row in stars)):self.assertAlmostEqual(a,b,delta=2e-14)
            shifted=replace(s,positions=(s.positions[0],tuple(a+b for a,b in zip(s.positions[1],s.cell.cartesian((2,-1,1))))));self.assertEqual(coordination_numbers(s,cutoff,images=True),coordination_numbers(shifted,cutoff,images=True))
        one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.,)*3));self.assertEqual(coordination_numbers(one,1.1,images=True),(6,));self.assertEqual(centrosymmetry(one,1.1,6,images=True),(0.,))
        special=ImageSpecialBonds(((0,0,1,0,0),),lj=(0.,1.,1.),coul=(0.,1.,1.));self.assertEqual(coordination_numbers(one,1.1,images=True,special_bonds=special),(4,))
        r=radial_distribution(one,1.1,5,images=True);self.assertEqual(sum(row[0] for row in r.counts),6);self.assertEqual(r.values,((0.,),)*5);self.assertEqual(r.coordination,((0.,),)*5)

    def test_partial_radial_distribution_exact_counts_and_ideal_pair_normalization(self):
        s=State((0,1),(1.,)*2,((0.,0.,0.),(1.2,0.,0.)),((0.,)*3,)*2,Cell((8.,)*3),types=(1,2));r=radial_distribution(s,3.,3,type_pairs=((None,None),(1,2),(2,1),(1,1)))
        self.assertIsInstance(r,RadialDistribution);self.assertEqual(r.radii,(.5,1.5,2.5));self.assertEqual(r.counts,((0,0,0,0),(2,1,1,0),(0,0,0,0)));self.assertEqual(r.coordination[1],(1.,1.,1.,0.));expected=512/(4*pi/3*(8-1))
        for g in r.values[1][:3]:self.assertAlmostEqual(g,expected,delta=3e-15)
        self.assertEqual(r.rows[1],(1.5,expected,1.,expected,1.,expected,1.,0.,0.))
        s=cluster();pairs=(('1*2','2*3'),(1,2),(2,1),(4,4));r=radial_distribution(s,2.8,7,type_pairs=pairs);stars=brute_neighbors(s,2.8);hist=[[0]*4 for _ in range(7)];sets=(({1,2},{2,3}),({1},{2}),({2},{1}),({4},{4}))
        for i,row in enumerate(stars):
            for distance,j,_ in row:
                for col,(a,b) in enumerate(sets):hist[int(distance/2.8*7)][col]+=int(s.types[i] in a and s.types[j] in b)
        self.assertEqual(r.counts,tuple(map(tuple,hist)));self.assertEqual(r.center_counts,(4,2,2,0));self.assertEqual(r.neighbor_counts,(3,2,2,0));self.assertEqual(r.overlap_counts,(2,0,0,0))
        for index,row in enumerate(hist):
            lower=index*.4;upper=(index+1)*.4;shell=4*pi/3*(upper**3-lower**3)
            for col,count in enumerate(row):
                ideal=r.center_counts[col]*r.neighbor_counts[col]-r.overlap_counts[col];expected=count*s.cell.volume/shell/ideal if ideal else 0.
                self.assertAlmostEqual(r.values[index][col],expected,delta=5e-14)
        self.assertEqual(radial_distribution(s,2.8,7,ids=()).counts,((0,),)*7)

    def test_two_dimensional_shells_groups_and_special_factors_are_not_weights(self):
        s=State((0,1,2),(1.,)*3,((1.,1.,0.),(2.2,1.,0.),(3.5,1.,0.)),((0.,)*3,)*3,Cell((8.,9.,1.),(.3,0.,0.),(True,True,False)),types=(1,2,2));r=radial_distribution(s,3.,3,dimension=2,type_pairs=((1,2),(2,1)))
        self.assertEqual(r.coordination[-1],(2.,1.));self.assertAlmostEqual(r.values[1][0],72/(pi*(4-1)*2),delta=1e-15)
        special=SpecialBonds(((0,1),(1,2)),lj=(0.,.2,1.),coul=(0.,0.,1.));self.assertEqual(coordination_numbers(s,3.,special_bonds=special),(1,0,1));self.assertEqual(sum(row[0] for row in radial_distribution(s,3.,3,dimension=2,special_bonds=special).counts),2)
        retained=SpecialBonds(special.bonds,lj=(1e-100,.2,1.),coul=(0.,0.,1.));self.assertEqual(coordination_numbers(s,3.,special_bonds=retained),(2,2,2))
        subset=radial_distribution(s,3.,3,dimension=2,ids=(0,1));self.assertEqual(subset.coordination[-1],(1.,))

    def test_input_validation_resource_limits_and_empty_populations(self):
        s=cluster()
        for call in (lambda:coordination_numbers(s,-1.),lambda:coordination_numbers(s,1.,ids=(99,)),lambda:coordination_numbers(s,1.,ids=(11,11)),lambda:coordination_numbers(s,1.,type_sets=()),lambda:coordination_numbers(s,1.,type_sets=('bad',)),lambda:coordination_numbers(s,1.,max_images=True),lambda:coordination_numbers(s,2.8,max_pairs=1),lambda:coordination_numbers(s,1.,images=1),lambda:centrosymmetry(s,2.,3),lambda:centrosymmetry(s,2.,0),lambda:centrosymmetry(s,2.,1000,max_terms=10),lambda:radial_distribution(s,2.,0),lambda:radial_distribution(s,2.,2,dimension=2),lambda:radial_distribution(s,2.,100,max_values=2),lambda:radial_distribution(replace(s,cell=None),2.),lambda:radial_distribution(s,2.,2,type_pairs=()),lambda:coordination_numbers(s,1.,images=True,special_bonds=SpecialBonds((),lj=(0.,0.,0.)))):
            with self.assertRaises(ValueError):call()
        for scale in (1e-200,1e200):
            t=State((0,1),(1.,)*2,((0.,)*3,(scale,0.,0.)),((0.,)*3,)*2);self.assertEqual(coordination_numbers(t,2*scale),(1,1))


@skipUnless(np is not None,'requires arrays extra')
class StructureContinuation(TestCase):
    def test_analysis_of_restarted_snapshots_in_all_ensembles(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(cluster(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def observables(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box))
            return coordination_numbers(current,2.4),centrosymmetry(current,2.4,4,axes=True),radial_distribution(current,2.4,17,type_pairs=((None,None),(1,2),(2,1)))
        with TemporaryDirectory() as tmp:
            for controls in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**controls));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3])
                for a,b in zip(restart(saved,steps=5,pressure=True),frames[3:]):self.assertEqual(observables(a),observables(b))
        self.assertEqual(coordination_numbers(s,np.float32(2.4)),coordination_numbers(s,float(np.float32(2.4))))

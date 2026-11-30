"""Independent lattice prototypes and physical common-neighbor graph signatures."""

from dataclasses import replace
from itertools import combinations,product
from math import cos,hypot,sin,sqrt
from unittest import TestCase,skipUnless

from matterweave import Cell,State,CommonNeighborAnalysis,common_neighbor_analysis
from tests.test_structure import crystal

try:
    import numpy as np
except ImportError:
    np=None


def hcp(cells=3):
    lengths=(1.,sqrt(3.),sqrt(8/3));basis=((0.,0.,0.),(.5,.5,0.),(.5,1/6,.5),(0.,2/3,.5));positions=tuple(tuple((a+b)*length for a,b,length in zip(shift,point,lengths)) for shift in product(range(cells),repeat=3) for point in basis)
    return State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell(tuple(cells*v for v in lengths)))


def icosahedron():
    phi=(1+sqrt(5))/2;positions=[(0.,0.,0.)]
    for a,b in product((-1.,1.),repeat=2):positions.extend(((0.,a,b*phi),(a,b*phi,0.),(b*phi,0.,a)))
    return State(range(13),(1.,)*13,positions,((0.,)*3,)*13)


def independent_signatures(s,cutoff):
    """Global adjacency intersections, independent of local image-vector tests."""
    adjacent={pid:set() for pid in s.ids}
    for i,j in combinations(range(len(s.ids)),2):
        if hypot(*(a-b for a,b in zip(s.positions[i],s.positions[j])))<cutoff:adjacent[s.ids[i]].add(s.ids[j]);adjacent[s.ids[j]].add(s.ids[i])
    result={}
    for center,neighbors in adjacent.items():
        result[center]={}
        for neighbor in neighbors:
            common=neighbors&adjacent[neighbor];degree=[len(adjacent[atom]&common) for atom in common];result[center][neighbor]=(len(common),sum(degree)//2,max(degree,default=0),min(degree,default=0))
    return result


class CommonNeighborPhysics(TestCase):
    def test_four_analytic_crystal_prototypes_and_full_signatures(self):
        for name,s,cutoff,label,expected in (('fcc',crystal(cells=3),1.6,1,12),('hcp',hcp(),1.2,2,12),('bcc',crystal('bcc',cells=3),2.42,3,14)):
            r=common_neighbor_analysis(s,cutoff);self.assertIsInstance(r,CommonNeighborAnalysis);self.assertEqual(set(r.patterns),{label});self.assertEqual(set(r.neighbor_counts),{expected});self.assertEqual(set(r.labels),{name})
        r=common_neighbor_analysis(icosahedron(),2.3);self.assertEqual(r.patterns[0],4);self.assertEqual(r.neighbor_counts[0],12);self.assertEqual({row[2] for row in r.signatures[0]},{(5,5,2,2)});self.assertEqual(r.labels[0],'icosahedral')
        s=icosahedron();oracle=independent_signatures(s,2.3)
        for pid,rows in zip(r.ids,r.signatures):
            for neighbor,delta,signature in rows:self.assertEqual(signature,oracle[pid][neighbor])
        self.assertEqual(common_neighbor_analysis(crystal('bcc'),1.9).patterns,(5,)*54)

    def test_complete_primitive_image_shells_match_supercells(self):
        for primitive,large,cutoff,label in ((crystal(cells=1),crystal(cells=3),1.6,1),(hcp(cells=1),hcp(),1.2,2),(crystal('bcc',cells=1),crystal('bcc'),2.42,3)):
            a=common_neighbor_analysis(primitive,cutoff,images=True);b=common_neighbor_analysis(large,cutoff);self.assertEqual(set(a.patterns),{label});self.assertEqual(set(b.patterns),{label});self.assertEqual(set(a.neighbor_counts),set(b.neighbor_counts))
            for row in a.signatures:self.assertEqual(sorted(v[2] for v in row),sorted(v[2] for v in b.signatures[0]))
            shifted=replace(primitive,positions=tuple(tuple(v+w for v,w in zip(row,primitive.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(primitive.positions)));self.assertEqual(common_neighbor_analysis(shifted,cutoff,images=True).patterns,a.patterns)

    def test_defects_groups_types_and_geometric_cutoff_sensitivity(self):
        s=crystal(cells=3);removed=replace(s,ids=tuple(s.ids[1:]),masses=s.masses[1:],positions=s.positions[1:],velocities=s.velocities[1:],types=s.types[1:],charges=s.charges[1:]);r=common_neighbor_analysis(removed,1.6);self.assertIn(1,r.patterns);self.assertIn(5,r.patterns);self.assertEqual(r.patterns.count(5),12)
        group=tuple(s.ids[::3]);r=common_neighbor_analysis(s,1.6,ids=group);self.assertEqual(r.patterns,tuple(1 if pid in group else 0 for pid in s.ids));self.assertEqual(common_neighbor_analysis(s,1.6,ids=()).patterns,(0,)*len(s.ids))
        typed=replace(s,types=tuple(1+i%3 for i in s.ids));self.assertEqual(common_neighbor_analysis(typed,1.6).patterns,(1,)*len(s.ids))
        self.assertEqual(common_neighbor_analysis(s,.5).patterns,(5,)*len(s.ids));self.assertEqual(common_neighbor_analysis(s,2.1).patterns,(5,)*len(s.ids))
        # Small displacements preserve the neighbor topology and class.
        self.assertEqual(set(common_neighbor_analysis(crystal(defect=True),1.6).patterns),{1})

    def test_rotation_permutation_and_extreme_length_units(self):
        s=icosahedron();a=common_neighbor_analysis(s,2.3);angle=.37;rotate=lambda v:(cos(angle)*v[0]-sin(angle)*v[1],sin(angle)*v[0]+cos(angle)*v[1],v[2]);self.assertEqual(common_neighbor_analysis(replace(s,positions=tuple(rotate(v) for v in s.positions)),2.3).patterns,a.patterns)
        order=tuple(reversed(range(13)));permuted=replace(s,ids=tuple(s.ids[i] for i in order),positions=tuple(s.positions[i] for i in order));self.assertEqual(common_neighbor_analysis(permuted,2.3).patterns,tuple(a.patterns[i] for i in order))
        for scale in (1e-200,1e200):
            t=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions));self.assertEqual(common_neighbor_analysis(t,2.3*scale).patterns,a.patterns)

    def test_dense_shells_degenerate_positions_and_limits(self):
        s=icosahedron();dense=replace(s,positions=tuple(tuple(.1*v for v in row) for row in s.positions));r=common_neighbor_analysis(dense,2.3);self.assertEqual(r.patterns,(5,)*13);self.assertEqual({row[2][0] for row in r.signatures[0]},{11})
        overlap=replace(s,positions=((0.,)*3,)*13);self.assertEqual(common_neighbor_analysis(overlap,2.3).patterns,(5,)*13)
        for kwargs in (dict(max_terms=1),dict(max_pairs=1),dict(ids=(999,)),dict(images=1),dict(max_terms=True)):
            with self.assertRaises(ValueError):common_neighbor_analysis(s,2.3,**kwargs)
        with self.assertRaises(ValueError):common_neighbor_analysis(s,0.)
        if np is not None:self.assertEqual(common_neighbor_analysis(s,np.float32(2.3)),common_neighbor_analysis(s,float(np.float32(2.3))))


@skipUnless(np is not None,'requires arrays extra')
class CommonNeighborContinuation(TestCase):
    def test_classes_and_signatures_after_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=icosahedron();s=replace(s,positions=tuple(tuple(v+5 for v in row) for row in s.positions),cell=Cell((10.,)*3));p=NMPair(epsilon=.03)
        def observables(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box))
            return common_neighbor_analysis(current,2.3)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*13),dict(semiaxes=((.2,.3,.4),)*13,angular_momenta=((.01,.02,.03),)*13)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3])
                for a,b in zip(restart(saved,steps=5,pressure=True),frames[3:]):self.assertEqual(observables(a),observables(b));self.assertEqual(observables(a).patterns[0],4)

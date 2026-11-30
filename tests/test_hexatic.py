"""Independent projected-angle sums, planar crystals and length-unit covariance."""

from dataclasses import replace
from itertools import product
from math import atan2,cos,hypot,pi,sin,sqrt
from unittest import TestCase,skipUnless

from matterweave import State,Cell,SpecialBonds,hexatic_order
from tests.test_structure import cluster,brute_neighbors

try:
    import numpy as np
except ImportError:
    np=None


def triangular(cells=3):
    # Orthogonal two-site triangular conventional cell.
    lengths=(1.,sqrt(3.),1.);basis=((0.,0.),(.5,.5));positions=tuple(((a+x)*lengths[0],(b+y)*lengths[1],0.) for a,b in product(range(cells),repeat=2) for x,y in basis)
    return State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions),Cell((cells,cells*sqrt(3.),1.),periodic=(True,True,False)))


def oracle(star,degree,neighbors=None):
    if not star or neighbors is not None and len(star)<neighbors:return 0.j
    selected=sorted(star)[:neighbors] if neighbors is not None else star;angles=[atan2(-vector[1],-vector[0])*degree for _,_,vector in selected]
    return complex(sum(cos(t) for t in angles)/len(angles),sum(sin(t) for t in angles)/len(angles))


class HexaticPhysics(TestCase):
    def test_independent_angle_averages_all_nearest_and_odd_degrees(self):
        s=cluster();stars=brute_neighbors(s,2.8)
        for degree,neighbors in product((0,1,2,4,6,12,31),(None,3)):
            actual=hexatic_order(s,2.8,degree=degree,neighbors=neighbors)
            for value,star in zip(actual.values,stars):self.assertAlmostEqual(abs(value-oracle(star,degree,neighbors)),0.,delta=8e-15)
        self.assertEqual(hexatic_order(s,2.8,neighbors=0),hexatic_order(s,2.8,neighbors=None))

    def test_triangular_square_and_rotated_crystals(self):
        s=triangular();a=hexatic_order(s,1.1);self.assertEqual(a.neighbor_counts,(6,)*len(s.ids))
        for value in a.values:self.assertAlmostEqual(abs(value-1),0.,delta=1e-15)
        primitive=triangular(cells=1);b=hexatic_order(primitive,1.1,images=True)
        for value in b.values:self.assertAlmostEqual(abs(value-1),0.,delta=2e-15)
        positions=tuple((float(i),float(j),0.) for i,j in product(range(4),repeat=2));square=State(range(16),(1.,)*16,positions,((0.,)*3,)*16,Cell((4.,4.,1.),periodic=(True,True,False)));self.assertEqual(hexatic_order(square,1.1,degree=4,neighbors=4).values,(1.+0.j,)*16)
        s=replace(cluster(),cell=None);a=hexatic_order(s,2.8,neighbors=None);angle=.37;rotate=lambda v:(cos(angle)*v[0]-sin(angle)*v[1],sin(angle)*v[0]+cos(angle)*v[1],v[2]);b=hexatic_order(replace(s,positions=tuple(rotate(v) for v in s.positions)),2.8,neighbors=None);phase=complex(cos(6*angle),sin(6*angle))
        for first,second in zip(a.values,b.values):self.assertAlmostEqual(abs(second-first*phase),0.,delta=2e-15)

    def test_three_dimensional_neighbor_selection_and_projected_singularities(self):
        s=State((0,1,2),(1.,)*3,((0.,0.,0.),(1.,0.,0.),(.1,.1,2.)),((0.,)*3,)*3);a=hexatic_order(s,1.5,degree=4,neighbors=None);self.assertEqual(a.values,(1.+0.j,1.+0.j,0.j));self.assertEqual(a.neighbor_counts,(1,1,0))
        vertical=State((0,1),(1.,)*2,((0.,0.,0.),(0.,0.,1.)),((0.,)*3,)*2)
        with self.assertRaises(ValueError):hexatic_order(vertical,1.1,neighbors=None)
        self.assertEqual(hexatic_order(vertical,1.1,degree=0,neighbors=None).values,(1.+0.j,)*2);self.assertEqual(hexatic_order(vertical,1.1,ids=()).values,(0.j,)*2);self.assertEqual(hexatic_order(vertical,1.1,neighbors=6).values,(0.j,)*2)

    def test_groups_exclusions_permutations_and_extreme_units(self):
        s=replace(cluster(),cell=None);a=hexatic_order(s,2.8,neighbors=None);order=(4,2,0,3,1);t=replace(s,ids=tuple(s.ids[i] for i in order),positions=tuple(s.positions[i] for i in order));self.assertEqual(hexatic_order(t,2.8,neighbors=None).values,tuple(a.values[i] for i in order))
        for scale in (1e-200,1e-160,1e200):
            t=replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions));b=hexatic_order(t,2.8*scale,neighbors=None)
            for first,second in zip(a.values,b.values):self.assertAlmostEqual(abs(first-second),0.,delta=2e-15)
        b=hexatic_order(s,2.8,neighbors=None,ids=(11,));self.assertEqual(b.values[1:],(0.j,)*4);self.assertEqual(b.values[0],a.values[0]);special=SpecialBonds(((11,27),),lj=(0.,)*3,coul=(0.,)*3);b=hexatic_order(s,2.8,neighbors=None,special_bonds=special);self.assertEqual(b.neighbor_counts,(3,3,4,4,4))
        for kwargs in (dict(degree=-1),dict(degree=1.5),dict(degree=True),dict(degree=2147483648),dict(neighbors=-1),dict(neighbors=True),dict(ids=(999,)),dict(max_pairs=1)):
            with self.assertRaises(ValueError):hexatic_order(s,2.8,**kwargs)


@skipUnless(np is not None,'requires arrays extra')
class HexaticContinuation(TestCase):
    def test_all_ensemble_shapes_and_integer_phase_limits(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(cluster(),cell=Cell((8.,9.,10.)));p=NMPair(epsilon=.03)
        def analyze(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return hexatic_order(current,2.4,neighbors=None)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*5),dict(semiaxes=((.2,.3,.4),)*5,angular_momenta=((.01,.02,.03),)*5)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3])
                for a,b in zip(restart(saved,steps=5,pressure=True),frames[3:]):self.assertEqual(analyze(a),analyze(b))
        t=State((0,1),(1.,)*2,((0.,)*3,(1.,0.,0.)),((0.,)*3,)*2)
        self.assertEqual(hexatic_order(t,1.1,degree=2147483647,neighbors=1).values,(-1.+0.j,1.+0.j))
        self.assertEqual(hexatic_order(t,np.float32(1.1),degree=np.int64(4),neighbors=np.int64(1)),hexatic_order(t,float(np.float32(1.1)),degree=4,neighbors=1))

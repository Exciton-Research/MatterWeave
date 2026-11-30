"""Angular-shell invariants, source variants, scale limits and continuation."""

from dataclasses import replace
from itertools import product
from math import cos,sin,sqrt
from unittest import TestCase,skipUnless

from matterweave import State,Cell,AcklandAnalysis,ackland_analysis,SpecialBonds,ImageSpecialBonds
from tests.test_structure import crystal
from tests.test_common_neighbors import hcp,icosahedron

try:
    import numpy as np
except ImportError:
    np=None


PROTOTYPES=(('fcc',2,12,(6,0,0,24,12,0,24,0)),('bcc',1,14,(7,0,0,36,12,0,36,0)),('hcp',3,12,(3,0,6,21,12,0,24,0)))


def profiles(primitive=False):
    count=1 if primitive else 3
    return ((crystal(cells=count),2.1),(crystal('bcc',cells=count),2.42),(hcp(cells=count),1.45))


class AcklandPhysics(TestCase):
    def test_exact_lattice_angular_histograms_and_both_variants(self):
        for legacy,((s,cut),(name,pattern,n0,hist)) in product((False,True),zip(profiles(),PROTOTYPES)):
            r=ackland_analysis(s,cut,legacy=legacy);self.assertIsInstance(r,AcklandAnalysis);self.assertEqual(set(r.patterns),{pattern});self.assertEqual(set(r.labels),{name});self.assertEqual(set(r.histograms),{hist});self.assertEqual(set(r.inner_counts),{n0});self.assertEqual(set(r.outer_counts),{n0})
            self.assertEqual(sum(hist),n0*(n0-1)//2)
        s=icosahedron();a=ackland_analysis(s,2.3);b=ackland_analysis(s,2.3,legacy=True);self.assertEqual(a.histograms[0],(6,0,0,30,0,0,30,0));self.assertEqual(a.patterns[0],2);self.assertEqual(b.patterns[0],4)

    def test_primitive_supercell_and_translated_physical_images(self):
        for legacy,((s,cut),(large,_)) in product((False,True),zip(profiles(True),profiles())):
            a=ackland_analysis(s,cut,legacy=legacy,images=True);b=ackland_analysis(large,cut,legacy=legacy);self.assertEqual(set(a.patterns),set(b.patterns));self.assertEqual(set(a.histograms),set(b.histograms));self.assertEqual(set(a.inner_counts),set(b.inner_counts));self.assertEqual(set(a.outer_counts),set(b.outer_counts))
            shifted=replace(s,positions=tuple(tuple(x+y for x,y in zip(row,s.cell.cartesian((i,-i,2*i)))) for i,row in enumerate(s.positions)));c=ackland_analysis(shifted,cut,legacy=legacy,images=True);self.assertEqual(c.patterns,a.patterns);self.assertEqual(c.histograms,a.histograms)

    def test_groups_molecular_exclusions_empty_and_undercoordinated_shells(self):
        s=crystal();ids=s.ids[::3];r=ackland_analysis(s,2.1,ids=ids);self.assertEqual(r.patterns,tuple(2 if pid in ids else 0 for pid in s.ids));self.assertTrue(all(not sum(row) for pid,row in zip(s.ids,r.histograms) if pid not in ids))
        self.assertEqual(ackland_analysis(s,2.1,ids=()).neighbor_counts,(0,)*len(s.ids))
        s=icosahedron();bonds=tuple((0,j) for j in range(1,13));special=SpecialBonds(bonds,lj=(0.,0.,0.),coul=(0.,0.,0.));r=ackland_analysis(s,2.3,special_bonds=special);self.assertEqual(r.neighbor_counts[0],0);self.assertEqual(r.patterns[0],0)
        retained=ackland_analysis(s,2.3,special_bonds=SpecialBonds(bonds,lj=(0.,0.,0.),coul=(.1,.1,.1)));self.assertEqual(retained.histograms,ackland_analysis(s,2.3).histograms)
        for n in range(1,7):
            t=State(range(n),(1.,)*n,tuple((float(i),0.,0.) for i in range(n)),((0.,)*3,)*n);a=ackland_analysis(t,10.);self.assertEqual(a.patterns,(0,)*n)
        t=replace(s,positions=((0.,)*3,)*13);self.assertEqual(ackland_analysis(t,2.3).inner_counts,(0,)*13)

    def test_rotation_permutation_and_extreme_length_covariance(self):
        s=icosahedron();a=ackland_analysis(s,2.3);theta=.37;rotate=lambda v:(cos(theta)*v[0]-sin(theta)*v[1],sin(theta)*v[0]+cos(theta)*v[1],v[2]);r=ackland_analysis(replace(s,positions=tuple(rotate(v) for v in s.positions)),2.3);self.assertEqual(r.histograms,a.histograms);self.assertEqual(r.patterns,a.patterns)
        order=tuple(reversed(range(13)));t=replace(s,ids=tuple(s.ids[i] for i in order),positions=tuple(s.positions[i] for i in order));r=ackland_analysis(t,2.3);self.assertEqual(r.patterns,tuple(a.patterns[i] for i in order))
        for scale in (1e-200,1e-160,1e200):
            r=ackland_analysis(replace(s,positions=tuple(tuple(v*scale for v in row) for row in s.positions)),2.3*scale);self.assertEqual(r.patterns,a.patterns);self.assertEqual(r.histograms,a.histograms)
            for x,y in zip(r.reference_distances,a.reference_distances):self.assertAlmostEqual(x/scale,y,delta=2e-15)

    def test_cutoff_boundary_overlap_shells_and_limits(self):
        s=State((0,1,2),(1.,)*3,((0.,)*3,(1.,0.,0.),(0.,)*3),((0.,)*3,)*3);a=ackland_analysis(s,1.);self.assertEqual(a.neighbor_counts,(1,0,1));self.assertEqual(a.reference_distances,(0.,0.,0.))
        for kwargs in (dict(legacy=1),dict(images=1),dict(ids=(999,)),dict(max_pairs=1),dict(max_terms=1),dict(max_terms=True),dict(special_bonds=ImageSpecialBonds(()))):
            with self.assertRaises(ValueError):ackland_analysis(icosahedron(),2.3,**kwargs)
        with self.assertRaises(ValueError):ackland_analysis(s,0.)
        if np is not None:self.assertEqual(ackland_analysis(s,np.float32(1.1)),ackland_analysis(s,float(np.float32(1.1))))


@skipUnless(np is not None,'requires arrays extra')
class AcklandContinuation(TestCase):
    def test_histograms_after_ensemble_continuation(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=icosahedron();s=replace(s,positions=tuple(tuple(v+5 for v in row) for row in s.positions),cell=Cell((10.,)*3));p=NMPair(epsilon=.03)
        def observables(frame,legacy):
            return ackland_analysis(replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box)),2.3,legacy=legacy)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*13),dict(semiaxes=((.2,.3,.4),)*13,angular_momenta=((.01,.02,.03),)*13)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3])
                for a,b in zip(restart(saved,steps=5,pressure=True),frames[3:]):
                    for legacy in (False,True):self.assertEqual(observables(a,legacy),observables(b,legacy));self.assertEqual(observables(a,legacy).patterns[0],4 if legacy else 2)

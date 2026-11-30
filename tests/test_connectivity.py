"""Independent graph traversal, group semantics and exact integer component IDs."""

from dataclasses import replace
from itertools import combinations,product
from math import hypot
from unittest import TestCase,skipUnless

from matterweave import (Cell,State,SpecialBonds,ImageSpecialBonds,cluster_ids,fragment_ids,aggregate_ids)

try:
    import numpy as np
except ImportError:
    np=None


def system():
    return State((29,17,41,83,97,109,131),(1.,)*7,((1.,1.,1.),(1.7,1.,1.),(2.4,1.,1.),(4.,1.,1.),(4.7,1.,1.),(7.,1.,1.),(8.5,1.,1.)),((0.,)*3,)*7,Cell((12.,)*3))


def traversal(ids,edges,selected=None):
    selected=set(ids if selected is None else selected);adjacent={pid:set() for pid in selected}
    for a,b in edges:
        if a in selected and b in selected:adjacent[a].add(b);adjacent[b].add(a)
    labels={}
    for start in selected:
        if start in labels:continue
        visited={start};frontier=[start]
        while frontier:
            for pid in adjacent[frontier.pop()]-visited:visited.add(pid);frontier.append(pid)
        for pid in visited:labels[pid]=min(visited)
    return tuple(labels.get(pid) for pid in ids)


class ConnectivityPhysics(TestCase):
    def test_independent_spatial_components_transitive_chains_and_strict_cutoff(self):
        s=system();edges=[(s.ids[i],s.ids[j]) for i,j in combinations(range(7),2) if hypot(*(a-b for a,b in zip(s.positions[i],s.positions[j])))<.8];self.assertEqual(cluster_ids(s,.8),traversal(s.ids,edges));self.assertEqual(cluster_ids(s,.8),(17,17,17,83,83,109,131));self.assertEqual(cluster_ids(s,.7),(29,17,41,83,97,109,131))
        # Binary .7 is not an exact distance between these decimal coordinates.
        t=replace(s,positions=tuple((float(i),0.,0.) for i in range(7)));self.assertEqual(cluster_ids(t,1.),tuple(t.ids));self.assertEqual(cluster_ids(t,1.01),(17,)*7)
        self.assertEqual(cluster_ids(s,.8,ids=()),(None,)*7)

    def test_bond_components_singletons_groups_and_unselected_bridge(self):
        s=system();bonds=((29,41),(41,97),(83,109));self.assertEqual(fragment_ids(s,bonds),(29,None,29,83,29,83,None));self.assertEqual(fragment_ids(s,bonds,single=True),traversal(s.ids,bonds))
        ids=(29,97,131);self.assertEqual(fragment_ids(s,bonds,ids=ids),(29,None,None,None,97,None,None));self.assertEqual(fragment_ids(s,bonds,ids=ids,single=True),(29,None,None,None,97,None,131))
        self.assertEqual(fragment_ids(s,(),single=False),(None,)*7)
        self.assertEqual(fragment_ids(s,SpecialBonds(bonds,lj=(0.,)*3)),fragment_ids(s,bonds))

    def test_aggregates_union_bonds_and_distance_edges(self):
        s=system();bonds=((41,83),(97,131));self.assertEqual(aggregate_ids(s,.8,bonds),(17,17,17,17,17,109,17));spatial=((29,17),(17,41),(83,97));self.assertEqual(aggregate_ids(s,.8,bonds),traversal(s.ids,(*bonds,*spatial)))
        ids=(29,41,83,97,109,131);self.assertEqual(aggregate_ids(s,.8,bonds,ids=ids),traversal(s.ids,(*bonds,*spatial),ids))
        excluded=SpecialBonds(((29,17),(17,41),(83,97)),lj=(0.,)*3,coul=(0.,)*3);self.assertEqual(aggregate_ids(s,.8,bonds,special_bonds=excluded),fragment_ids(s,bonds,single=True))

    def test_periodic_connections_image_topology_and_wrapping(self):
        s=State((11,7,19),(1.,)*3,((.1,.2,.3),(1.9,.2,.3),(1.,1.,1.)),((0.,)*3,)*3,Cell((2.,)*3));self.assertEqual(cluster_ids(s,.3),(7,7,19));self.assertEqual(cluster_ids(s,1.8,images=True),(7,7,7))
        shifted=replace(s,positions=(s.positions[0],tuple(a+b for a,b in zip(s.positions[1],s.cell.cartesian((2,-1,1)))),s.positions[2]));self.assertEqual(cluster_ids(shifted,.3),cluster_ids(s,.3));self.assertEqual(cluster_ids(shifted,1.8,images=True),cluster_ids(s,1.8,images=True))
        graph=ImageSpecialBonds(((11,7,-1,0,0),),lj=(0.,)*3,coul=(0.,)*3);self.assertEqual(fragment_ids(s,graph),(7,7,None));self.assertEqual(cluster_ids(s,.3,images=True,special_bonds=graph),(11,7,19))
        one=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.,)*3));chain=ImageSpecialBonds(((0,0,1,0,0),));self.assertEqual(fragment_ids(one,chain),(0,));self.assertEqual(aggregate_ids(one,1.1,chain,images=True),(0,))

    def test_zero_large_ids_permutations_and_changed_bond_topology(self):
        s=system();ids=(0,2**60+3,2**60+7,2**60+11,2**60+13,2**60+17,2**60+19);s=replace(s,ids=ids);self.assertEqual(cluster_ids(s,.8)[:3],(0,0,0));self.assertEqual(fragment_ids(s,((ids[1],ids[2]),))[:3],(None,ids[1],ids[1]));self.assertEqual(fragment_ids(s,((ids[1],ids[2]),(ids[2],ids[3])))[3],ids[1])
        order=(6,4,2,0,5,3,1);t=replace(s,ids=tuple(s.ids[i] for i in order),positions=tuple(s.positions[i] for i in order));self.assertEqual(cluster_ids(t,.8),tuple(cluster_ids(s,.8)[i] for i in order))
        self.assertEqual(fragment_ids(s,((ids[1],ids[2]),(ids[2],ids[1]))),fragment_ids(s,((ids[1],ids[2]),)))

    def test_validation_limits_and_coordinate_unit_scales(self):
        s=system()
        for call in (lambda:fragment_ids(s,((29,29),)),lambda:fragment_ids(s,((29,999),)),lambda:fragment_ids(s,((29,17,1),)),lambda:fragment_ids(s,None),lambda:fragment_ids(s,(),single=1),lambda:fragment_ids(s,((29,17),(17,41)),max_bonds=1),lambda:cluster_ids(s,.8,max_pairs=1),lambda:aggregate_ids(s,.8,((29,999),)),lambda:cluster_ids(s,.8,ids=(29,29))):
            with self.assertRaises(ValueError):call()
        for scale in (1e-200,1e200):
            t=replace(s,cell=None,positions=tuple(tuple(v*scale for v in row) for row in s.positions));self.assertEqual(cluster_ids(t,.8*scale),cluster_ids(s,.8))


@skipUnless(np is not None,'requires arrays extra')
class ConnectivityContinuation(TestCase):
    def test_component_labels_after_all_ensemble_shape_continuations(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();p=NMPair(epsilon=.01);bonds=((41,83),(97,131))
        def observables(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box))
            return cluster_ids(current,.8),fragment_ids(current,bonds),aggregate_ids(current,.8,bonds)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*7),dict(semiaxes=((.2,.3,.4),)*7,angular_momenta=((.01,.02,.03),)*7)),({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.00001,steps=8,pressure=True,**geometry,**controls));saved=Path(tmp)/'saved.npz';save_checkpoint(saved,frames[3])
                for a,b in zip(restart(saved,steps=5,pressure=True),frames[3:]):self.assertEqual(observables(a),observables(b))
        cutoff=np.float32(1e-20);distance=float(cutoff)*.9999999;t=State((0,1),(1.,)*2,((0.,)*3,(distance,0.,0.)),((0.,)*3,)*2)
        self.assertEqual(cluster_ids(t,cutoff),(0,0));self.assertEqual(cluster_ids(t,cutoff),cluster_ids(t,float(cutoff)))
        cutoff=1e-160;distance=cutoff*(1-1e-10);t=State((0,1),(1.,)*2,((0.,)*3,(distance,0.,0.)),((0.,)*3,)*2);self.assertEqual(cluster_ids(t,cutoff),(0,0))
        t=replace(t,positions=((0.,)*3,(cutoff*(1+1e-10),0.,0.)));self.assertEqual(cluster_ids(t,cutoff),(0,1))

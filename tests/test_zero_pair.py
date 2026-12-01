"""Zero pair forces, type-cutoff neighbors, coefficient import and restart."""

from dataclasses import replace
from decimal import Decimal,localcontext
import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless
from unittest.mock import patch

from matterweave import State,Cell,ZeroPair,ZeroPairNeighbor,SpecialBonds,evaluate,read_lammps_data
from matterweave.native import potential_spec,potential_from_spec
from matterweave.runfile import read_run
from tests.test_datafile import FULL

try:
    import numpy as np
except ImportError:
    np=None


def fixture():return State((7,3,9,2),(1.,)*4,((0.,0.,0.),(.5,0.,0.),(1.,0.,0.),(1.5,0.,0.)),((0.,)*3,)*4,types=(1,2,1,2))


class ZeroPairPhysics(TestCase):
    def test_uniform_neighbor_search_reuses_cutoff_without_changing_pairs(self):
        count=12
        state=State(tuple(range(count)),(1.,)*count,tuple((i*.01,0.,0.) for i in range(count)),((0.,)*3,)*count)
        original=ZeroPair.cutoff_for
        with patch.object(ZeroPair,'cutoff_for',autospec=True,side_effect=original) as lookup:
            rows=ZeroPair(1.,search='all').neighbors(state)
        self.assertEqual(len(rows),count*(count-1)//2)
        self.assertTrue(all(row.cutoff==1. for row in rows))
        self.assertEqual(lookup.call_count,1)

    def test_public_roundtrip_uniform_and_explicit_type_cutoffs(self):
        import matterweave
        self.assertIn('ZeroPair',matterweave.__all__);self.assertIn('ZeroPairNeighbor',matterweave.__all__)
        model=ZeroPair(2.,((1,1,1.),(2,2,4.),(3,1,.7)),full=True);self.assertEqual(potential_from_spec(potential_spec(model)),model);self.assertEqual(model.cutoff_for(1,2),2.);self.assertEqual(model.cutoff_for(1,3),.7);self.assertEqual(model.cutoff_for(5,5),2.)
        self.assertEqual(ZeroPair(2.,((1,1,1.),(2,2,4.)),mix='arithmetic').cutoff_for(1,2),2.5)

    def test_dimensional_mixing_against_100_digit_reference(self):
        with localcontext() as context:
            context.prec=100;D=Decimal
            for a,b in ((.3,1.7),(1e-300,1e300),(1e-300,2e-300),(1e300,2e300)):
                for mode in ('geometric','arithmetic','sixthpower'):
                    model=ZeroPair(1.,((1,1,a),(2,2,b)),mix=mode);expected=(D(a)*D(b)).sqrt() if mode=='geometric' else (D(a)+D(b))/2 if mode=='arithmetic' else (((D(a)**6+D(b)**6)/2).ln()/6).exp();actual=model.cutoff_for(1,2);self.assertLess(abs(actual/float(expected)-1),3e-15)
                    self.assertEqual(model.cutoff_for(1,1),a)

    def test_strict_cutoffs_overlap_full_reverse_and_singular_force_geometry(self):
        state=fixture();half=ZeroPair(1.).neighbors(state);self.assertEqual({(r.first,r.second) for r in half},{(7,3),(3,9),(9,2)})
        full=ZeroPair(1.,full=True).neighbors(state);self.assertEqual(len(full),2*len(half))
        for a,b in zip(full[::2],full[1::2]):self.assertEqual((a.first,a.second),(b.second,b.first));self.assertEqual(a.displacement,tuple(-v for v in b.displacement));self.assertIsInstance(a,ZeroPairNeighbor)
        for positions in (((0.,)*3,)*4,((1e308,0.,0.),(-1e308,0.,0.),(0.,1e308,0.),(0.,0.,-1e308))):
            current=replace(state,positions=positions);result=evaluate(current,(ZeroPair(1.),),virial=True);self.assertEqual(result.energy,0.);self.assertEqual(result.forces,((0.,)*3,)*4);self.assertEqual(result.virial,(0.,)*6)
        overlap=replace(state,positions=((0.,)*3,)*4);self.assertEqual(len(ZeroPair(1.).neighbors(overlap)),6)
        tiny=replace(state,positions=((0.,0.,0.),(1e-200,0.,0.),(2e-200,0.,0.),(3e-200,0.,0.)));self.assertEqual(len(ZeroPair(1.5e-200).neighbors(tiny)),3)

    def test_periodic_minimum_image_and_explicit_cell_search(self):
        state=State((0,1),(1.,1.),((.1,0.,0.),(7.9,0.,0.)),((0.,)*3,)*2,Cell((8.,)*3));row=ZeroPair(.3).neighbors(state)[0];self.assertAlmostEqual(row.distance,.2);self.assertAlmostEqual(row.displacement[0],.2)
        positions=tuple((.4*i,.4*j,.4*k) for i in range(5) for j in range(4) for k in range(4));state=State(range(len(positions)),(1.,)*len(positions),positions,((0.,)*3,)*len(positions));expected={(i,j) for i in range(len(positions)) for j in range(i+1,len(positions)) if hypot(*(a-b for a,b in zip(positions[i],positions[j])))<.61}
        for search in ('all','auto','cell'):self.assertEqual({(row.first,row.second) for row in ZeroPair(.61,search=search).neighbors(state)},expected)

    def test_special_bond_dual_weights_and_resource_limits(self):
        state=fixture();graph=SpecialBonds(((7,3),(3,9),(9,2)),lj=(0.,0.,.5),coul=(0.,1.,1.));rows=ZeroPair(2.,special_bonds=graph).neighbors(state);self.assertEqual({(r.first,r.second) for r in rows},{(7,9),(7,2),(3,2)});self.assertEqual(next(r for r in rows if (r.first,r.second)==(7,2)).lj_weight,.5)
        with self.assertRaises(ValueError):ZeroPair(2.,max_pairs=2).neighbors(state)
        with self.assertRaises(ValueError):evaluate(state,(ZeroPair(1.,max_atoms=3),))
        with self.assertRaises(ValueError):ZeroPair(1.,special_bonds=SpecialBonds(((0,1),),(0.,)*3)).neighbors(state)
        for options in (dict(cutoff=0),dict(cutoff=1.,full=1),dict(cutoff=1.,mix='bad'),dict(cutoff=1.,coefficients=((1,2,.3),(2,1,.4))),dict(cutoff=1.,coefficients=((1,2,0.),))):
            with self.assertRaises(ValueError):ZeroPair(**options)

    def test_pair_and_pairij_import_type_only_and_nocoeff(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'system.data'
            for section,body,expected in [('Pair Coeffs','1\n2 2.5',((1,1,1.5),(2,2,2.5))),('PairIJ Coeffs','1 1\n1 2 2.5\n2 2',((1,1,1.5),(1,2,2.5),(2,2,1.5)))]:
                path.write_text(FULL+'\n'+section+'\n\n'+body+'\n');data=read_lammps_data(path);self.assertEqual(data.pair_coefficients('zero',1.5),expected)
                with self.assertRaises(ValueError):data.pair_coefficients('lj/cut',1.5)
            path.write_text(FULL+'\nPair Coeffs\n\n1 arbitrary ignored\n2 .3 .5 .7\n');data=read_lammps_data(path);self.assertEqual(data.pair_coefficients('zero/nocoeff',1.5),((1,1,1.5),(2,2,1.5)))
            with self.assertRaises(ValueError):data.pair_coefficients('zero/nocoeff')

    def test_imported_zero_pair_graph_and_full_survive_deleted_inputs(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'system.data').write_text(FULL+'\nPair Coeffs\n\n1\n2\n');path=root/'run.json';path.write_text(json.dumps(dict(version=1,system=dict(file='system.data'),potentials=[dict(style='zero_bonds',topology='system',lammps_coefficients='zero/nocoeff'),dict(style='zero_pair',cutoff=3.,full=True,lammps_coefficients='zero')],special_bonds=dict(lj=[0.,0.,.5],coul=[0.,0.,.5]),dt=.001,steps=3)));run=read_run(path);path.unlink();(root/'system.data').unlink();pair=run.potentials[-1];self.assertTrue(pair.full);self.assertEqual(len(pair.special_bonds.bonds),3);self.assertEqual(pair.cutoff_for(1,2),3.);evaluate(run.state,run.potentials)


@skipUnless(np is not None,'NumPy is optional')
class ZeroPairDynamics(TestCase):
    def test_numpy_ballistic_motion_and_checkpoint_neighbor_behavior(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        state=fixture();model=ZeroPair(.9,((1,1,.7),(2,2,1.1)),full=True);frames=list(periodic_md(state.positions,state.velocities,(8.,)*3,masses=state.masses,types=state.types,potentials=[model],dt=.01,steps=8,pressure=True))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=5,pressure=True))
            for a,b in zip(tail,frames[3:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
            restored=frames[-1].settings.potentials[0];self.assertEqual(restored,model);self.assertEqual(restored.neighbors(state),model.neighbors(state));self.assertEqual(len(restored.neighbors(state)),8)

    def test_deleted_protocol_restarts_with_retained_neighbor_cutoff_and_mode(self):
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'run.json';state=fixture();model=ZeroPair(.6,full=True);path.write_text(json.dumps(dict(version=1,positions=state.positions,velocities=state.velocities,masses=state.masses,types=state.types,box=(8.,)*3,potentials=[potential_spec(model)],dt=.01,stages=[dict(name='half',steps=3),dict(name='full',steps=4,dt=.02)])));run=read_run(path);path.unlink();frames=list(run_protocol(run,pressure=True));self.assertEqual(frames[2].settings.potentials[0].full,True);self.assertEqual(frames[-1].settings.potentials[0].full,True)
            for mid in (2,3,4,6):
                checkpoint=root/'phase.npz';save_checkpoint(checkpoint,frames[mid]);tail=list(restart(checkpoint,steps=None,pressure=True));self.assertEqual(len(tail),len(frames[mid:]))
                for a,b in zip(tail,frames[mid:]):np.testing.assert_array_equal(a.positions,b.positions);self.assertEqual(a.settings.potentials,b.settings.potentials)

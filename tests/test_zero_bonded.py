"""Zero bonded topology import, singular geometry, exclusions and continuation."""

from dataclasses import replace
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import State,Cell,ZeroBonds,ZeroAngles,ZeroDihedrals,ZeroImpropers,evaluate,read_lammps_data
from matterweave.native import potential_spec,potential_from_spec,validate_topology
from matterweave.runfile import read_run
from tests.test_datafile import FULL as BASE
FULL=BASE+'\nImproper Coeffs # harmonic\n\n1 3 45\n'

try:
    import numpy as np
except ImportError:
    np=None


CLASSES=(ZeroBonds,ZeroAngles,ZeroDihedrals,ZeroImpropers)
FIELDS=('bonds','angles','dihedrals','impropers')


def models():return tuple(cls(((*range(arity),1),),((1,),)) for cls,arity in zip(CLASSES,(2,3,4,4)))


class ZeroTopologySettings(TestCase):
    def test_public_settings_roundtrip_metadata_and_permuted_ids(self):
        import matterweave
        state=State((7,2,9,5),(1.,2.,3.,4.),((0.,)*3,)*4,((0.,)*3,)*4)
        for cls,name,arity in zip(CLASSES,FIELDS,(2,3,4,4)):
            self.assertIn(cls.__name__,matterweave.__all__);model=cls(((*state.ids[:arity],3),),((3,),));self.assertEqual(potential_from_spec(potential_spec(model)),model);result=evaluate(state,(model,),virial=True);self.assertEqual(result.energy,0.);self.assertEqual(result.forces,((0.,)*3,)*4);self.assertEqual(result.virial,(0.,)*6)
        self.assertEqual(ZeroBonds((),((1,2.),(2,))).equilibrium_distance(1),2.)
        self.assertEqual(ZeroBonds((),((1,),)).equilibrium_distance(1),0.)
        self.assertEqual(ZeroAngles((),((1,pi/3),)).equilibrium_angle(1),pi/3)
        with self.assertRaises(ValueError):ZeroAngles((),((1,),)).equilibrium_angle(2)

    def test_invalid_topology_coefficients_and_unknown_owners(self):
        for cls,arity in zip(CLASSES,(2,3,4,4)):
            row=(*range(arity),1)
            for topology,coeff in [((row,),()),((row,row),((1,),)),(((0,)*arity+(1,),),((1,),)),((row,),((1,),(1,))),((row,),((1,float('nan')),)),((row,),((1,2.,3.),)),((tuple([False]+list(range(1,arity)))+(1,),),((1,),))]:
                with self.assertRaises(ValueError):cls(topology,coeff)
            model=cls((row,),((1,),))
            with self.assertRaises(ValueError):validate_topology(model,arity-1)
            with self.assertRaises(ValueError):evaluate(State((0,),(1.,),((0.,)*3,),((0.,)*3,)),(model,))
        for cls in (ZeroDihedrals,ZeroImpropers):
            with self.assertRaises(ValueError):cls((),((1,.3),))

    def test_degenerate_and_extreme_positions_never_form_geometry(self):
        for positions in (((0.,)*3,)*4,((1e308,0.,0.),(-1e308,0.,0.),(0.,1e308,0.),(0.,0.,-1e308))):
            state=State(range(4),(1.,)*4,positions,((0.,)*3,)*4);result=evaluate(state,models(),virial=True);self.assertEqual(result.energy,0.);self.assertEqual(result.forces,((0.,)*3,)*4);self.assertEqual(result.virial,(0.,)*6)

    def test_zero_and_nocoeff_import_and_angle_conversion(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'system.data';path.write_text(FULL);data=read_lammps_data(path)
            self.assertEqual(data.typed_coefficients('Bonds','zero/nocoeff'),((1,),(2,)))
            self.assertEqual(data.typed_coefficients('Angles','zero/nocoeff'),((1,),))
            for kind in ('Bonds','Angles','Dihedrals','Impropers'):
                with self.assertRaises(ValueError):data.typed_coefficients(kind,'zero')
            text=FULL.replace('1 30 1.1','1 1.1').replace('2 10 1.3','2 1.3')
            # Build explicit source-style coefficient rows independently of fixture values.
            import re
            for section,rows in [('Bond Coeffs','1 1.1\n2'),('Angle Coeffs','1 120'),('Dihedral Coeffs','1'),('Improper Coeffs','1')]:
                text=re.sub(r'(?ms)^'+section+r'[^\n]*\n.*?(?=^[A-Za-z]|\Z)',section+'\n\n'+rows+'\n\n',text)
            path.write_text(text);data=read_lammps_data(path);self.assertEqual(data.typed_coefficients('Bonds','zero'),((1,1.1),(2,)));self.assertAlmostEqual(data.typed_coefficients('Angles','zero')[0][1],2*pi/3)
            for kind in ('Dihedrals','Impropers'):self.assertEqual(data.typed_coefficients(kind,'zero'),((1,),))

    def test_imported_zero_topology_retains_special_bond_graph_after_input_deletion(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'system.data';data.write_text(FULL);path=root/'run.json';spec=dict(version=1,system=dict(file=str(data),format='lammps_data'),potentials=[dict(style='zero_'+name,topology='system',lammps_coefficients='zero/nocoeff') for name in FIELDS]+[dict(style='morse',depth=.03,alpha=1.3,length=1.1,cutoff=3.)],special_bonds=dict(lj=[0.,0.,.5]),dt=.001,steps=3);path.write_text(json.dumps(spec));run=read_run(path);data.unlink();path.unlink();self.assertEqual(len(run.potentials),5)
            for model,name in zip(run.potentials,FIELDS):self.assertTrue(getattr(model,name))
            self.assertEqual(len(run.potentials[-1].special_bonds.bonds),3)
            self.assertTrue(evaluate(run.state,run.potentials).energy==evaluate(run.state,(run.potentials[-1],)).energy)


@skipUnless(np is not None,'NumPy is optional')
class ZeroTopologyDynamics(TestCase):
    def test_numpy_ballistic_motion_and_complete_restart(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        x=np.asarray(((1.,2.,3.),(2.,2.,3.),(3.,2.,3.),(4.,2.,3.)));v=np.asarray(((.1,.2,.3),(-.1,.3,.2),(.2,-.1,.3),(.3,.2,-.1)));frames=list(periodic_md(x,v,(8.,)*3,masses=(1.,2.,3.,4.),potentials=models(),dt=.02,steps=9,pressure=True))
        np.testing.assert_allclose(frames[-1].positions,x+.18*v,atol=3e-15,rtol=0);np.testing.assert_array_equal(frames[-1].velocities,v)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'phase.npz';save_checkpoint(path,frames[3]);tail=list(restart(path,steps=6,pressure=True))
            for a,b in zip(tail,frames[3:]):
                for key in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,key),getattr(b,key))
                self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_scalar_numpy_pair_exclusions_and_minimization_agree(self):
        from matterweave.array_md import periodic_md
        from matterweave import Morse,SpecialBonds,minimize,MinimizationSettings
        state=State(range(4),(1.,2.,3.,4.),((1.,1.,1.),(2.,1.,1.),(3.,1.1,1.),(4.,1.,1.)),((0.,)*3,)*4,Cell((8.,)*3));graph=SpecialBonds(((0,1),(1,2),(2,3)),lj=(0.,0.,.5));terms=(*models(),Morse(depth=.03,alpha=1.3,length=1.1,cutoff=3.5,special_bonds=graph));scalar=evaluate(state,terms,virial=True);frame=list(periodic_md(state.positions,state.velocities,state.cell,masses=state.masses,potentials=terms,dt=.001,steps=0,pressure=True))[0];np.testing.assert_allclose(frame.forces,scalar.forces,atol=1e-16,rtol=0);self.assertAlmostEqual(frame.potential_energy,scalar.energy,delta=1e-16);result=minimize(state,models(),settings=MinimizationSettings());self.assertEqual(result.state.positions,state.positions)

"""Pure bonded children must preserve the outer contact-history ownership."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,GranularContact,TypedBonds,TypedAngles,TypedDihedrals,UreyBradleyAngles,
    TypedImpropers,CharmmDihedrals,CharmmForceSwitchDihedrals,CosineSquaredAngles,CosineDeltaAngles,
    FourierAngles,ExpandedFENEBonds,evaluate,velocity_verlet)

try:
    import numpy as np
except ImportError:
    np=None


def system():
    from tests.test_dihedral_models import system as chain
    s=chain();positions=((1.,1.,1.),(1.9,1.,1.))+tuple(tuple(v+4 for v in x) for x in s.positions)
    return State(range(6),(1.,1.,*s.masses),positions,((0.,.2,0.),(0.,-.1,0.),*s.velocities),
        Cell((14.,)*3),radii=(.5,.5,.1,.1,.1,.1),charges=(.1,-.1,.2,-.2,.1,-.1),
        contact_history=((0,0,1,0.,.005,0.),))


def contact():
    return GranularContact(normal_stiffness=100.,tangential_stiffness=20.,friction=.5,history=True)


def bonded_models():
    from tests.test_bond_extensions import models as bonds
    from tests.test_angle_extensions import models as angles
    from tests.test_bonded_expressions import models as expressions
    result=[TypedBonds(((2,3,1),(3,4,1)),((1,2.,1.),)),TypedAngles(((2,3,4,1),),((1,.4,1.1),)),
        TypedDihedrals(((2,3,4,5,1),),((1,((.2,2,.3),)),)),
        UreyBradleyAngles(((2,3,4,1),),((1,.4,1.1,.2,1.4),)),
        UreyBradleyAngles(((2,3,4,1),),((1,0.,1.1,.2,1.4),)),
        TypedImpropers(((2,3,4,5,1),),((1,.2,.3),)),
        CosineSquaredAngles(((2,3,4,1),),((1,.4,1.1),)),CosineDeltaAngles(((2,3,4,1),),((1,.4,1.1),)),
        FourierAngles(((2,3,4,1),),((1,.4,.2,.3,.1),)),
        ExpandedFENEBonds(((2,3,1),),((1,2.,2.4,.2,.9,.1),))]
    for cls in (CharmmDihedrals,CharmmForceSwitchDihedrals):
        result.append(cls(((2,3,4,5,1),),((1,.2,2,.3,.5),),((1,1,.2,1.,.1,.9),)))
    for m in bonds():result.append(replace(m,bonds=tuple((a+2,b+2,t) for a,b,t in m.bonds)))
    for m in angles():result.append(replace(m,angles=tuple((a+2,b+2,c+2,t) for a,b,c,t in m.angles)))
    for m in expressions():
        field=m.topology
        rows=tuple(tuple(v+2 for v in row[:-1])+(row[-1],) for row in getattr(m,field))
        result.append(replace(m,**{field:rows}))
    return result


class BondedContactComposition(TestCase):
    def test_additive_forces_virials_and_memory_with_every_nested_law(self):
        s=system();clean=replace(s,contact_history=());c=contact()
        for p in bonded_models():
            elastic=evaluate(clean,(p,),virial=True);history=evaluate(s,(c,),virial=True,contact_dt=.0002)
            for terms in ((c,p),(p,c)):
                actual=evaluate(s,terms,virial=True,contact_dt=.0002)
                self.assertAlmostEqual(actual.energy,history.energy+elastic.energy,delta=1e-14)
                for row,a,b in zip(actual.forces,history.forces,elastic.forces):
                    for x,y,z in zip(row,a,b):self.assertAlmostEqual(x,y+z,delta=1e-14)
                for x,y,z in zip(actual.virial,history.virial,elastic.virial):self.assertAlmostEqual(x,y+z,delta=1e-14)
                self.assertEqual(actual.torques,history.torques)
                self.assertEqual(actual.contact_history,history.contact_history)
        # The outer sum continues to reject missing original history owners.
        with self.assertRaises(ValueError):evaluate(s,(bonded_models()[0],))

    def test_scalar_contacts_and_typed_bond_evolve_with_existing_history(self):
        s=system();p=bonded_models()[0]
        frames=list(velocity_verlet(s,(contact(),p),dt=.0002,steps=8,virial=True))
        self.assertEqual(len(frames),9);self.assertNotEqual(frames[-1][0].positions,s.positions)
        self.assertTrue(frames[-1][0].contact_history)

    def test_mdr_particle_memory_and_prepared_radii_reach_bond_children(self):
        from tests.test_mdr import pair,model
        s=pair();p=TypedBonds(((0,1,1),),((1,.2,.9),));c=model()
        initial=evaluate(s,(c,),virial=True)
        saved=replace(s,contact_history=initial.contact_history,radii=initial.updated_radii)
        actual=evaluate(saved,(c,p),virial=True)
        only=evaluate(saved,(c,),virial=True)
        elastic=evaluate(replace(saved,contact_history=(),radii=only.updated_radii),(p,),virial=True)
        self.assertAlmostEqual(actual.energy,only.energy+elastic.energy,delta=1e-15)
        self.assertEqual(actual.updated_radii,only.updated_radii)
        self.assertEqual(actual.contact_history,only.contact_history)
        frames=list(velocity_verlet(saved,(c,p),dt=.0002,steps=8,virial=True))
        self.assertTrue(frames[-1][0].contact_history)

    @skipUnless(np is not None,'requires arrays extra')
    def test_all_nested_models_all_baths_exact_contact_restart(self):
        from matterweave import NoseHoover,IsotropicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for p in bonded_models():
                for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,charges=s.charges,radii=s.radii,
                        contact_history=s.contact_history,potentials=(contact(),p),dt=.0002,steps=6,pressure=True,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=4,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','angular_velocities','torques'):
                            np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.contact_history,b.contact_history);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

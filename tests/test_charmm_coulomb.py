"""CHARMM charge switches, implicit 1-4 energies and projected charge sites."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import nextafter,pi
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (CharmmCoulomb,CharmmImplicitDihedrals,CharmmLennardJones,CharmmDihedrals,
    RadialMixture,SpecialBonds,PeriodicImages,ImageSpecialBonds,State,Cell,evaluate,NoseHoover,IsotropicNPT,Langevin)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_from_spec,potential_spec
from tests.test_charmm import PAIRS,state

try:
    import numpy as np
except ImportError:
    np=None


def decimal_reference(r,inner,cutoff,dielectric=1.,implicit=False):
    with localcontext() as ctx:
        ctx.prec=80
        r,ri,rc,eps=map(Decimal.from_float,map(float,(r,inner,cutoff,dielectric)))
        if r>=rc:return 0.,0.
        a,b=ri*ri,rc*rc;denom=(b-a)**3
        if r<=ri:
            force=(2/r**3 if implicit else 1/r**2)/eps
            if implicit:return float(1/r**2/eps),float(force)
        switch=(b-r*r)**2*(b+2*r*r-3*a)/denom if r>ri else Decimal(1)
        if implicit:
            slope=-12*r*(b-r*r)*(r*r-a)/denom if r>ri else Decimal(0)
            return float(switch/r**2/eps),float((2*switch/r**3-slope/r**2)/eps)
        coefficients=(b*b*(b-3*a),6*a*b,-3*(a+b),Decimal(2));lo=max(r,ri);energy=Decimal(0)
        for k,c in enumerate(coefficients):
            power=2*k-1;energy+=c*(rc**power-lo**power)/power/denom
        if r<ri:energy+=1/r-1/ri
        return float(energy/eps),float(switch/r**2/eps)


def system():
    s=state()
    return replace(s,ids=range(6),masses=(*s.masses,1.,2.),types=(*s.types,1,2),charges=(*s.charges,.2,-.2),
        positions=(*s.positions,(2.7,3.1,2.2),(4.1,2.8,1.5)),velocities=(*s.velocities,(.02,-.01,.03),(-.02,.01,-.02)),cell=Cell((12.,)*3))


def models(implicit=False,dielectric=1.,weighted=True):
    bonds=((0,1),(1,2),(2,3));special=SpecialBonds(bonds,lj=(0.,)*3,coul=(0.,)*3) if weighted else None
    cls=CharmmImplicitDihedrals if implicit else CharmmDihedrals
    return (CharmmLennardJones(PAIRS,inner=1.1,cutoff=3.,special_bonds=special),
        CharmmCoulomb(1.4,3.2,dielectric,implicit,special_bonds=special),
        cls(((0,1,2,3,1),),((1,.2,3,pi,.75),),PAIRS,dielectric=dielectric))


class CharmmChargePhysics(TestCase):
    def test_independent_decimal_force_integrals_and_narrow_windows(self):
        for implicit,inner,cutoff in product((False,True),(0.,.1,1.4,2.4999999),(2.5,)):
            p=CharmmCoulomb(inner,cutoff,1.7,implicit)
            radii=(max(.01,.8*inner),max(.01,inner),inner+.25*(cutoff-inner),inner+.8*(cutoff-inner),nextafter(cutoff,0.))
            for r in radii:
                actual=p.radial(r);expected=decimal_reference(r,inner,cutoff,1.7,implicit)
                for a,b in zip(actual,expected):self.assertAlmostEqual(a,b,delta=max(1e-60,abs(b)*2e-11))
            self.assertEqual(p.radial(cutoff),(0.,0.))
            self.assertEqual(p.radial(cutoff+1.),(0.,0.))
        for implicit in (False,True):
            p=CharmmCoulomb(0.,2.5,implicit=implicit);a=p.radial(1e-20)
            self.assertGreater(a[0],0.);self.assertGreater(a[1],0.)

    def test_full_cartesian_and_nine_affine_work_in_charge_and_14_compositions(self):
        s=replace(system(),cell=Cell((12.,)*3,(.4,-.2,.3)));h=1e-6
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for implicit in (False,True):
            for terms in ((CharmmCoulomb(1.4,3.2,2.3,implicit),),models(implicit,2.3)):
                a=evaluate(s,terms,virial=True)
                for i,axis in product(range(6),range(3)):
                    energies=[]
                    for sign in (-1,1):
                        x=[list(row) for row in s.positions];x[i][axis]+=sign*h;energies.append(evaluate(replace(s,positions=x),terms).energy)
                    self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=3e-6)
                for first,second in product(range(3),repeat=2):
                    energies=[]
                    for sign in (-1,1):
                        transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                        cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                        energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),terms).energy)
                    self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=3e-6)

    def test_images_translated_exclusions_and_tip4p_charge_projection(self):
        from tests.test_charge_sites import system as water_state,model as water_model,BONDS
        s=State((0,),(1.,),((.1,.2,.3),),((0.,)*3,),Cell((2.1,)*3),charges=(.7,))
        for implicit in (False,True):
            p=CharmmCoulomb(1.4,3.2,implicit=implicit);a=evaluate(s,(PeriodicImages(p),),virial=True)
            self.assertEqual(a.forces,((0.,)*3,))
            edges=ImageSpecialBonds(((0,0,1,0,0),),coul=(0.,)*3)
            b=evaluate(s,(PeriodicImages(p,image_special_bonds=edges),))
            self.assertAlmostEqual(a.energy-b.energy,.7**2*p.radial(2.1)[0],delta=2e-16)
            special=SpecialBonds(BONDS,lj=(0.,)*3,coul=(0.,)*3)
            w=water_state();term=water_model(CharmmCoulomb(2.,4.5,implicit=implicit,special_bonds=special));actual=evaluate(w,(term,),virial=True)
            for i,axis in ((0,1),(1,2),(3,0),(4,1)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in w.positions];x[i][axis]+=sign*1e-6;values.append(evaluate(replace(w,positions=x),(term,)).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(values[1]-values[0])/2e-6,delta=2e-8)

    def test_implicit_14_half_energy_independent_force_and_ordinary_identity(self):
        s=state();weight=.75;term=CharmmImplicitDihedrals(((0,1,2,3,1),),((1,0.,1,0.,weight),),dielectric=2.3)
        result=evaluate(s,(term,),virial=True);arm=s.displacement(0,3);squared=sum(x*x for x in arm);charge=s.charges[0]*s.charges[3]/2.3
        self.assertAlmostEqual(result.energy,weight*charge/(2*squared),delta=2e-17)
        for value,x in zip(result.forces[0],arm):self.assertAlmostEqual(value,weight*charge*x/squared**2,delta=2e-17)
        ordinary=CharmmDihedrals(term.dihedrals,term.coefficients,dielectric=2.3);a=evaluate(s,(ordinary,))
        self.assertAlmostEqual(a.energy,weight*charge/squared**.5,delta=2e-17)

    def test_live_charges_composition_permutation_domains_and_serialization(self):
        s=system()
        for implicit in (False,True):
            p=CharmmCoulomb(1.4,3.2,2.3,implicit);a=evaluate(s,(p,),virial=True)
            table=RadialMixture(((1,1,p),(1,2,p),(2,2,p)))
            self.assertEqual(a,evaluate(s,(table,),virial=True));self.assertTrue(table.uses_charges)
            doubled=evaluate(replace(s,charges=tuple(2*q for q in s.charges)),(p,))
            self.assertEqual(doubled.energy,4*a.energy)
            for mode in ('none','energy_shift','force_shift'):self.assertEqual(evaluate(s,(replace(p,cutoff_mode=mode),)),evaluate(s,(p,)))
            self.assertEqual(p,potential_from_spec(json.loads(json.dumps(potential_spec(p)))))
            reverse=replace(s,ids=s.ids[::-1],types=s.types[::-1],charges=s.charges[::-1],masses=s.masses[::-1],positions=s.positions[::-1],velocities=s.velocities[::-1])
            b=evaluate(reverse,(p,),virial=True);self.assertAlmostEqual(a.energy,b.energy,delta=1e-15)
        for options in (dict(inner=-1.),dict(inner=10.),dict(dielectric=0.),dict(implicit=1)):
            with self.assertRaises(ValueError):CharmmCoulomb(**options)
        overlapping=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2,charges=(1.,1.))
        with self.assertRaises(ValueError):evaluate(overlapping,(CharmmCoulomb(1.,2.),))
        self.assertEqual(evaluate(replace(overlapping,charges=(0.,1.)),(CharmmCoulomb(1.,2.),)).energy,0.)


@skipUnless(np is not None,'requires arrays extra')
class CharmmChargeRuns(TestCase):
    def test_both_kernels_all_geometries_and_baths_continue_exactly(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=system()
        with TemporaryDirectory() as tmp:
            for implicit in (False,True):
                terms=models(implicit)
                for geometry in ({},dict(radii=(.2,)*6,angular_velocities=((.1,.2,.3),)*6),
                        dict(semiaxes=((.2,.3,.4),)*6,angular_momenta=((.01,.02,.03),)*6)):
                    for control in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,
                            dt=.0002,steps=6,pressure=True,**geometry,**control))
                        path=Path(tmp)/'state.npz';save_checkpoint(path,frames[2])
                        for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                            for name in ('positions','velocities','forces','charges','quaternions','angular_momenta','angular_velocities','torques'):
                                if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                            self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                            self.assertEqual(a.extended_energy,b.extended_energy)

    def test_imported_implicit_14_coefficients_deleted_data_and_protocols(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        from matterweave import read_lammps_data
        from tests.test_datafile import FULL
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'atoms.data';source=root/'run.json'
                text=FULL.replace('Dihedral Coeffs # opls','Dihedral Coeffs # charmm').replace('1 .1 .2 .3 .4','1 .3 2 0 1')
                data.write_text(text+'\nPair Coeffs # lj/charmm/coul/charmm/implicit\n\n1 .4 .9 .2 .8\n2 .3 1.1 .15 .95\n')
                imported=read_lammps_data(data)
                self.assertEqual(imported.pair_coefficients('lj/charmm/coul/charmm/implicit'),imported.pair_coefficients('lj/charmm'))
                specs=[dict(style='charmm_coulomb',inner=1.2,cutoff=3.2,implicit=True),
                    dict(style='charmm_implicit_dihedrals',topology='system',lammps_coefficients='charmm')]
                entries={row['style']:{k:v for k,v in row.items() if k!='style'} for row in specs} if dictionary else specs
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0002,
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'state.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

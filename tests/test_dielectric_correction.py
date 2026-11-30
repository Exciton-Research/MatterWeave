"""Implicit dielectric corrections, charge scaling, composition and persistence."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (DielectricCorrection,Coulomb,Ewald,Cell,State,evaluate,RadialMixture,PeriodicImages,SpecialBonds,
    NoseHoover,IsotropicNPT,Langevin,read_lammps_data)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_mofff import system,write_data as mofff_data,model as mofff_model

try:
    import numpy as np
except ImportError:
    np=None


def model():return DielectricCorrection(dielectric=78.)


def oracle(p,r,first=1.,second=1.):
    with localcontext() as ctx:
        ctx.prec=100;b,c,w,d,q,x,y=map(Decimal,(p.bulk,p.center,p.width,p.dielectric,r,first,second));contact=Decimal(5.2)
        if b==contact:return 0.,0.,float(contact)
        z=2*(q-c)/w;t=z.exp();eps=(contact+b*t)/(1+t);slope=2*(b-contact)*t/(w*(1+t)**2)
        if not x or not y:return 0.,0.,float(eps)
        correction=(b-contact)/(contact+b*t);energy=x*y/d*correction/q
        force=x*y/d*(correction/q**2+b*slope/(eps*eps*q))
        return float(energy),float(force),float(eps)


def rows(p=None,varied_bulk=False):
    p=model() if p is None else p
    return tuple((a,b,bulk,center,width,cut) for a,b,bulk,center,width,cut in (
        (1,1,p.bulk,1.375,.112,3.5),(1,2,40. if varied_bulk else p.bulk,1.2,.2,3.3),(2,2,12. if varied_bulk else p.bulk,1.5,.3,3.1)))


def mixture(coefficients=None,dielectric=78.,cutoff_mode='none',special=None):
    return RadialMixture(tuple((a,b,DielectricCorrection(bulk,center,width,cut,dielectric,cutoff_mode)) for a,b,bulk,center,width,cut in (rows() if coefficients is None else coefficients)),special_bonds=special)


def write_data(path,coefficients=None,s=None,special=None):
    s=system() if s is None else s;coefficients=rows() if coefficients is None else coefficients;mofff_data(path,s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start)
    text=text[:start]+'PairIJ Coeffs # coul/diel\n\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in coefficients)+text[end:]
    if special is not None:
        bonds=special.bonds;text=text.replace('2 atom types',f'2 atom types\n{len(bonds)} bonds\n1 bond types').replace('\n\nAtoms','\n\nBond Coeffs # harmonic\n\n1 0 1\n\nAtoms')
        text+='\nBonds\n\n'+'\n'.join(f'{i+1} 1 {a+1} {b+1}' for i,(a,b) in enumerate(bonds))+'\n'
    path.write_text(text.replace('MOF-FF data','Dielectric correction data',1))


class DielectricPhysics(TestCase):
    def test_independent_profile_energy_force_and_saturation_tails(self):
        for bulk,center,width in ((2.,1.3,.2),(78.,1.375,.112),(100.,-.3,.4),(1e-308,1.375,.112)):
            p=DielectricCorrection(bulk,center,width,3.5,78.)
            for r in (.2,.9,1.375,1.8,2.5,3.5,center+400*width):
                if r<=0:continue
                e,f,eps=oracle(p,r);a=p.radial(r)
                for x,y in zip(a,(e,f)):
                    if y:self.assertAlmostEqual(x/y,1.,delta=3e-13)
                    else:self.assertEqual(x,0.)
                self.assertAlmostEqual(p.permittivity(r)/eps,1.,delta=8e-15)
        p=model();self.assertNotEqual(p.radial(3.5)[0],0.)
        self.assertEqual(DielectricCorrection(5.2).radial(0.),(0.,0.))

    def test_full_coulomb_composition_and_extreme_charge_products(self):
        p=model()
        for r in (.5,1.1,1.375,2.3,3.4):
            s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=(.2,-.2));a=evaluate(s,(Coulomb(3.5,dielectric=78.),p))
            expected=oracle(p,r,.2,-.2);self.assertAlmostEqual(a.energy,-.04/(p.permittivity(r)*r),delta=4e-17)
            self.assertAlmostEqual(a.forces[1][0],expected[1]-.04/(78*r*r),delta=2e-16)
        for r,q,cut in ((1e-100,1e-200,3.5),(p.center+400*p.width,1e200,100.)):
            s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=(q,-q));potential=replace(p,cutoff=cut);a=evaluate(s,(potential,));e,f,_=oracle(potential,r,q,-q)
            self.assertAlmostEqual(a.energy/e,1.,delta=5e-13);self.assertAlmostEqual(a.forces[1][0]/f,1.,delta=5e-13)

    def test_cartesian_all_cell_changes_charge_weights_and_shifted_composition(self):
        s=system();h=2e-6;special=SpecialBonds(((0,1),(1,2)),(.0,.0,.0),(.3,.6,.9))
        for mode in ('none','energy_shift','force_shift'):
            p=mixture(cutoff_mode=mode,special=special);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=3e-10)
            self.affine(p,s,a)
        p=replace(model(),special_bonds=special);doubled=replace(s,charges=tuple(2*q for q in s.charges));a=evaluate(s,(p,));b=evaluate(doubled,(p,));self.assertAlmostEqual(b.energy,4*a.energy,delta=1e-17)
        for x,y in zip(sum(a.forces,()),sum(b.forces,())):self.assertAlmostEqual(y,4*x,delta=1e-16)

    def affine(self,p,s,a,h=2e-6):
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                values.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(values[1]-values[0])/(2*h),delta=4e-10)

    def test_images_imports_serde_and_domain_limits(self):
        p=model();self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'system.data';write_data(path,rows(varied_bulk=True));table=RadialMixture(read_lammps_data(path).radial_pairs('coul/diel',dielectric=78.))
            self.assertEqual(table,mixture(rows(varied_bulk=True)))
        primitive=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),charges=(.2,));image=PeriodicImages(p);a=evaluate(primitive,(image,),virial=True);self.assertEqual(a.forces,((0.,)*3,));self.affine(image,primitive,a)
        overlap=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2,charges=(.2,-.2))
        with self.assertRaises(ValueError):evaluate(overlap,(p,))
        self.assertEqual(evaluate(replace(overlap,charges=(0.,0.)),(p,)).energy,0.)
        self.assertEqual(evaluate(overlap,(replace(p,bulk=5.2),)).energy,0.)
        for changes in (dict(bulk=0.),dict(width=0.),dict(dielectric=-1.),dict(center=True)):
            with self.assertRaises(ValueError):replace(p,**changes)


@skipUnless(np is not None,'requires arrays extra')
class DielectricRuns(TestCase):
    def test_modes_baths_finite_particles_numpy_scalars_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for mode in ('none','energy_shift','force_shift'):
                p=replace(model(),center=np.float32(1.375),width=np.float32(.112),cutoff_mode=mode)
                self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls));path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_protocol_forms_imports_and_deleted_sources(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data=root/'system.data';write_data(data);source=root/'run.json';params=dict(lammps_coefficients='coul/diel',dielectric=78.)
                entries=dict(radial_mixture=params) if dictionary else [dict(params,style='radial_mixture')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));saved=root/'saved.npz';save_checkpoint(saved,frames[2])
                for a,b in zip(restart(saved,steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)

"""Finite Slater charge pairs, regular overlap, cutoff mixing and persistence."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import factorial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import SlaterCoulomb,State,Cell,evaluate,RadialMixture,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests
from tests.test_mofff import system,write_data as mofff_data,model as mofff_model

try:
    import numpy as np
except ImportError:
    np=None


def model():return SlaterCoulomb()


def oracle(p,r,first=1.,second=1.):
    with localcontext() as ctx:
        ctx.prec=110;q,l,d,a,b=map(Decimal,(r,p.decay_length,p.dielectric,first,second));x=q/l
        if x<Decimal('.5'):
            energy=Decimal(1);force=Decimal(0)
            for k in range(2,80):
                c=Decimal(-2)**k*(1-k)/factorial(k+1);energy+=c*x**k;force-=k*c*x**(k-1)
            energy/=l;force/=l*l
        elif x>150:energy,force=1/q,1/(q*q)
        else:
            t=(-2*x).exp();energy=(1-(1+x)*t)/q;force=(1-(1+2*x*(1+x))*t)/(q*q)
        return float(a*b/d*energy),float(a*b/d*force)


def table(p=None,mix='geometric'):
    p=model() if p is None else p
    return SlaterCoulomb.mixture(((1,1,p.cutoff),(2,2,.85*p.cutoff)),decay_length=p.decay_length,dielectric=p.dielectric,mixing=mix,cutoff_mode=p.cutoff_mode)


def write_data(path,p,s=None,special=None):
    s=system() if s is None else s;mofff_data(path,s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start)
    text=text[:start]+'Pair Coeffs # coul/slater/cut\n\n'+'\n'.join(f'{a} {child.cutoff:.17g}' for a,b,child in p.pairs if a==b)+text[end:]
    if special is not None:
        text=text.replace('2 atom types',f'2 atom types\n{len(special.bonds)} bonds\n1 bond types').replace('\n\nAtoms','\n\nBond Coeffs # harmonic\n\n1 0 1\n\nAtoms')
        text+='\nBonds\n\n'+'\n'.join(f'{i+1} 1 {a+1} {b+1}' for i,(a,b) in enumerate(special.bonds))+'\n'
    path.write_text(text.replace('MOF-FF data','Slater charge pair data',1))


class SlaterPairPhysics(TestCase):
    def test_independent_law_core_series_point_limit_and_charge_scaling(self):
        for length,dielectric in product((.3,1.,2.,1e-309,1e100),(1.,78.)):
            p=SlaterCoulomb(length,dielectric=dielectric)
            for r in (0.,1e-200,1e-10,.01,.3,.49,.5,.51,1.,3.5):
                expected=oracle(p,r)
                if any(abs(v)==float('inf') for v in expected):
                    with self.assertRaises(ValueError):p.radial(r)
                    continue
                for a,b in zip(p.radial(r),expected):
                    if b:self.assertAlmostEqual(a/b,1.,delta=4e-13)
                    else:self.assertEqual(a,0.)
        for r,q,length in ((0.,1e-200,1e-309),(1e-100,1e-200,1e-100),(1.,1e200,1e200)):
            p=SlaterCoulomb(length);s=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=(q,-q));a=evaluate(s,(p,));e,f=oracle(p,r,q,-q)
            if e:self.assertAlmostEqual(a.energy/e,1.,delta=5e-13)
            if f:self.assertAlmostEqual(a.forces[1][0]/f,1.,delta=5e-13)

    def test_cartesian_nine_cell_changes_and_coulomb_weight_channel(self):
        s=system();h=2e-6;special=SpecialBonds(((0,1),(1,2)),(0.,0.,0.),(.3,.6,.9))
        for mode in ('none','energy_shift','force_shift'):
            p=replace(table(replace(model(),cutoff_mode=mode)),special_bonds=special);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=3e-10)
            dielectric_tests.DielectricPhysics.affine(self,p,s,a)

    def test_mixing_imports_images_serde_and_overlap_limits(self):
        for mix in ('geometric','arithmetic','sixthpower'):
            p=table(mix=mix)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'system.data';write_data(path,p);result=RadialMixture(read_lammps_data(path).radial_pairs('coul/slater/cut',decay_length=1.,dielectric=1.,mixing=mix));self.assertEqual(result,p)
        p=model();s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),charges=(.2,));a=evaluate(s,(PeriodicImages(p),),virial=True);self.assertEqual(a.forces,((0.,)*3,));dielectric_tests.DielectricPhysics.affine(self,PeriodicImages(p),s,a)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        overlap=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2,charges=(.2,-.2));a=evaluate(overlap,(p,));self.assertAlmostEqual(a.energy,-.04,delta=2e-17);self.assertEqual(a.forces,((0.,)*3,)*2)
        with self.assertRaises(ValueError):evaluate(overlap,(replace(p,cutoff_mode='force_shift'),))
        for changes in (dict(decay_length=0.),dict(dielectric=0.),dict(decay_length=True)):
            with self.assertRaises(ValueError):replace(p,**changes)


@skipUnless(np is not None,'requires arrays extra')
class SlaterPairRuns(TestCase):
    def test_scalar_normalization_modes_shapes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for mode in ('none','energy_shift','force_shift'):
                p=replace(model(),decay_length=np.float32(.9),dielectric=np.float32(2.),cutoff_mode=mode);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for name in ('positions','velocities','forces','charges','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_json_forms_source_mixing_deleted_inputs_and_protocols(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'system.data';write_data(path,table(mix='sixthpower'));params=dict(lammps_coefficients='coul/slater/cut',decay_length=1.,mixing='sixthpower');entries=dict(radial_mixture=params) if dictionary else [dict(params,style='radial_mixture')]
                source=root/'run.json';source.write_text(json.dumps(dict(version=1,system=dict(file=path.name),potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);path.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)

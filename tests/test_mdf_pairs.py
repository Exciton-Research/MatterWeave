"""MDF taper calculus, pair mixing, cutoff limits and complete continuation."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import MDFPairs,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests
from tests.test_mofff import system,write_data as mofff_data,model as mofff_model

try:
    import numpy as np
except ImportError:
    np=None


STYLES={'lj':'lj/mdf','lennard':'lennard/mdf','buck':'buck/mdf'}


def model(kind='lj',mix='geometric'):
    if kind=='lj':rows=((1,1,.3,.9,1.5,3.),(2,2,.18,1.08,1.4,2.7))
    elif kind=='lennard':rows=((1,1,.12,.2,1.5,3.),(1,2,.14,.22,1.6,2.8),(2,2,.1,.18,1.4,2.7))
    else:rows=((1,1,1.2,.3,.12,1.5,3.),(1,2,1.4,.35,.14,1.6,2.8),(2,2,1.1,.4,.1,1.4,2.7))
    return MDFPairs(rows,model=kind,mix=mix)


def oracle(p,r,first=1,second=1):
    with localcontext() as ctx:
        ctx.prec=100;row=list(map(Decimal,p._parameters[first,second]));q=Decimal(r);inner,cut=row[-2:];raw=row[:-2]
        if q>=cut:return 0.,0.
        if p.model=='lj':
            e,s=raw;t=(s/q)**6;energy=4*e*(t*t-t);force=24*e/q*(2*t*t-t)
        elif p.model=='lennard':
            a,b=raw;energy=a/q**12-b/q**6;force=12*a/q**13-6*b/q**7
        else:
            a,rho,c=raw;rep=a*(-q/rho).exp();energy=rep-c/q**6;force=rep/rho-6*c/q**7
        if q>inner:
            x=(q-inner)/(cut-inner);t=1-10*x**3+15*x**4-6*x**5;dt=(-30*x*x+60*x**3-30*x**4)/(cut-inner);energy,force=energy*t,force*t-energy*dt
        return float(energy),float(force)


def write_data(path,p,s=None,special=None):
    s=replace(system(),charges=(0.,)*4) if s is None else s;mofff_data(path,s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start);diagonal=p.model=='lj' and all(a==b for a,b,*_ in p.coefficients)
    lines=[' '.join(format(v,'.17g') for v in ((row[0],*row[2:]) if diagonal else row)) for row in p.coefficients];section='Pair Coeffs' if diagonal else 'PairIJ Coeffs'
    text=text[:start]+section+' # '+STYLES[p.model]+'\n\n'+'\n'.join(lines)+text[end:]
    if special is not None:
        text=text.replace('2 atom types',f'2 atom types\n{len(special.bonds)} bonds\n1 bond types').replace('\n\nAtoms','\n\nBond Coeffs # harmonic\n\n1 0 1\n\nAtoms')
        text+='\nBonds\n\n'+'\n'.join(f'{i+1} 1 {a+1} {b+1}' for i,(a,b) in enumerate(special.bonds))+'\n'
    path.write_text(text.replace('MOF-FF data','MDF pair data',1))


class MDFPhysics(TestCase):
    def test_independent_laws_taper_derivative_and_cutoff_tails(self):
        for kind in STYLES:
            p=model(kind)
            for types in ((1,1),(1,2),(2,2)):
                inner,cut=p._parameters[types][-2:]
                for r in (.5,.9,inner,nextafter(inner,float('inf')),(inner+cut)/2,nextafter(cut,0.),cut):
                    expected=oracle(p,r,*types)
                    for a,b in zip(p.radial(r,*types),expected):
                        if b:self.assertAlmostEqual(a/b,1.,delta=2e-13)
                        else:self.assertEqual(a,0.)
            # Energy is cubic and force quadratic in the remaining cutoff gap.
            cut=p._parameters[1,1][-1];a=p.radial(cut-1e-5);b=p.radial(cut-2e-5)
            self.assertAlmostEqual(b[0]/a[0],8.,delta=.001);self.assertAlmostEqual(b[1]/a[1],4.,delta=.001)
        p=model();sigma=p._parameters[1,1][1]
        for r in (nextafter(sigma,0.),nextafter(sigma,float('inf'))):
            self.assertAlmostEqual(p.radial(r)[0]/oracle(p,r)[0],1.,delta=2e-14)
        p=MDFPairs(((1,1,0.,0.,1.,2.),),model='lennard');self.assertEqual(p.radial(0.),(0.,0.))

    def test_cartesian_and_nine_cell_changes_with_molecular_weights(self):
        s=system();h=2e-6;special=SpecialBonds(((0,1),(1,2)),(.3,.6,.9),(0.,0.,0.))
        for kind in STYLES:
            p=replace(model(kind),special_bonds=special);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=3e-10)
            dielectric_tests.DielectricPhysics.affine(self,p,s,a)

    def test_mixing_imports_and_explicit_overrides(self):
        for rule in ('geometric','arithmetic','sixthpower'):
            p=model(mix=rule);ea,sa,ia,ca=p._parameters[1,1];eb,sb,ib,cb=p._parameters[2,2];e,s,i,c=p._parameters[1,2];expected=(ea*eb)**.5
            if rule=='sixthpower':expected*=2*sa**3*sb**3/(sa**6+sb**6)
            self.assertAlmostEqual(e,expected,delta=2e-16)
            override=replace(p,coefficients=(*p.coefficients,(1,2,.9,1.2,1.3,2.8)));self.assertEqual(override._parameters[1,2],(.9,1.2,1.3,2.8))
        for kind in STYLES:
            p=model(kind)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'system.data';write_data(path,p);coeff=read_lammps_data(path).pair_coefficients(STYLES[kind]);self.assertEqual(MDFPairs(coeff,model=kind),p)
        p=model();coeff=tuple(row[:-2] for row in p.coefficients);self.assertEqual(MDFPairs(coeff)._parameters[1,1][-2:],(1.5,3.))

    def test_images_serde_domains_and_degenerate_taper(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),types=(1,))
        for kind in STYLES:
            p=model(kind);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            a=evaluate(s,(PeriodicImages(p),),virial=True);self.assertEqual(a.forces,((0.,)*3,));dielectric_tests.DielectricPhysics.affine(self,PeriodicImages(p),s,a)
            with self.assertRaises(ValueError):p.radial(0.)
        p=MDFPairs(((1,1,.3,.9,2.,2.),));self.assertNotEqual(p.radial(1.9)[0],0.);self.assertEqual(p.radial(2.),(0.,0.))
        for params in (dict(model='other'),dict(inner=-1.),dict(inner=4.),dict(mix='other'),dict(coefficients=()),dict(coefficients=((1,2,.3,.9),)),dict(coefficients=((1,1,.3,0.),))):
            with self.assertRaises(ValueError):replace(model(),**params)


@skipUnless(np is not None,'requires arrays extra')
class MDFRuns(TestCase):
    def test_numpy_scalars_shapes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for kind in STYLES:
                p=model(kind);p=replace(p,inner=np.float32(p.inner),cutoff=np.float32(p.cutoff),coefficients=tuple((*row[:2],*map(np.float32,row[2:])) for row in p.coefficients));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_json_forms_imported_sources_and_protocols(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for kind,dictionary in product(STYLES,(False,True)):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'system.data';p=model(kind);write_data(path,p);params=dict(lammps_coefficients=STYLES[kind]);entries=dict(mdf_pairs=params) if dictionary else [dict(params,style='mdf_pairs')]
                source=root/'run.json';source.write_text(json.dumps(dict(version=1,system=dict(file=path.name),potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);path.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)

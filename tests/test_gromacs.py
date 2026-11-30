"""Independent GROMACS inverse-power corrections, charge composition and persistence."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import GromacsLennardJones,GromacsCoulomb,RadialMixture,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests
from tests.test_mofff import system,write_data as mofff_data,model as mofff_model

try:
    import numpy as np
except ImportError:
    np=None


def models():return GromacsLennardJones(),GromacsCoulomb()


def oracle(p,r,first=1.,second=1.):
    with localcontext() as ctx:
        ctx.prec=120;q,a,c=map(Decimal,(r,p.inner,p.cutoff))
        def power(n,coefficient):
            if not coefficient:return Decimal(0),Decimal(0)
            value=coefficient/q**n;force=n*coefficient/q**(n+1);edge=coefficient/c**n;fedge=n*coefficient/c**(n+1);slope=-n*(n+1)*coefficient/c**(n+2);width=c-a
            if not width:return value-edge,force
            A=(3*fedge-width*slope)/width**2;B=(-2*fedge+width*slope)/width**3;offset=-edge-width*fedge/2+width**2*slope/12
            if q<=a:return value+offset,force
            t=q-a;return value+offset+A*t**3/3+B*t**4/4,force-A*t*t-B*t**3
        if isinstance(p,GromacsCoulomb):
            coefficient=Decimal(first)*Decimal(second)/Decimal(p.dielectric);e,f=power(1,coefficient)
        else:
            e,s=map(Decimal,(p.epsilon,p.sigma));a12,f12=power(12,4*e*s**12);a6,f6=power(6,-4*e*s**6);e,f=a12+a6,f12+f6
        if p.cutoff_mode=='force_shift' and p.inner==p.cutoff:
            if isinstance(p,GromacsCoulomb):edge_force=Decimal(first)*Decimal(second)/Decimal(p.dielectric)/(c*c)
            else:edge_force=24*Decimal(p.epsilon)*(Decimal(p.sigma)/c)**6*(2*(Decimal(p.sigma)/c)**6-1)/c
            e+=(q-c)*edge_force;f-=edge_force
        return (float(e),float(f)) if q<c else (0.,0.)


def actual(p,r):
    if r>=p.cutoff:return 0.,0.
    e,f=p.radial(r);edge,ef=p._cutoff_values()
    if p.cutoff_mode!='none':e-=edge
    if p.cutoff_mode=='force_shift':e+=(r-p.cutoff)*ef;f-=ef
    return e,f


def table(mix='geometric',uniform=False):
    p=models()[0];second=(.18,1.08,p.inner,p.cutoff) if uniform else (.18,1.08,1.5,2.8)
    return p.mixture(((1,1,p.epsilon,p.sigma,p.inner,p.cutoff),(2,2,*second)),mixing=mix)


def write_data(path,p,s=None,combined=False,special=None):
    s=system() if s is None else s;mofff_data(path,s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start);style='lj/gromacs/coul/gromacs' if combined else 'lj/gromacs'
    # Like-only source records exercise source mixing without duplicated rows.
    rows=tuple((a,child.epsilon,child.sigma,*(() if combined else (child.inner,child.cutoff))) for a,b,child in p.pairs if a==b)
    text=text[:start]+'Pair Coeffs # '+style+'\n\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in rows)+text[end:]
    if special is not None:
        text=text.replace('2 atom types',f'2 atom types\n{len(special.bonds)} bonds\n1 bond types').replace('\n\nAtoms','\n\nBond Coeffs # harmonic\n\n1 0 1\n\nAtoms')
        text+='\nBonds\n\n'+'\n'.join(f'{i+1} 1 {a+1} {b+1}' for i,(a,b) in enumerate(special.bonds))+'\n'
    path.write_text(text.replace('MOF-FF data','GROMACS switching data',1))


class GromacsPhysics(TestCase):
    def test_independent_switched_laws_zero_width_and_last_interior_float(self):
        lj,q=models();profiles=(lj,q,replace(q,inner=0.),replace(lj,inner=lj.cutoff),replace(q,inner=q.cutoff),replace(lj,inner=nextafter(lj.cutoff,0.)),replace(q,inner=nextafter(q.cutoff,0.)))
        for p in profiles:
            for r in (.01,.5,1.,p.inner or .1,(p.inner+p.cutoff)/2,2.5,nextafter(p.cutoff,0.),p.cutoff):
                for a,b in zip(actual(p,r),oracle(p,r)):self.assertAlmostEqual(a,b,delta=5e-13*max(1.,abs(b)))
            if p.inner<p.cutoff:
                r=nextafter(p.cutoff,0.)
                for a,b in zip(actual(p,r),oracle(p,r)):
                    if b:self.assertAlmostEqual(a/b,1.,delta=5e-13)
        for p in (replace(lj,inner=lj.cutoff,cutoff_mode='force_shift'),replace(q,inner=q.cutoff,cutoff_mode='force_shift')):
            for r in (.8,1.5,2.5,nextafter(p.cutoff,0.)):
                for a,b in zip(actual(p,r),oracle(p,r)):
                    if b:self.assertAlmostEqual(a/b,1.,delta=5e-13)
                    else:self.assertEqual(a,0.)

    def test_cartesian_cell_changes_composition_and_independent_weight_channels(self):
        s=system();h=2e-6;special=SpecialBonds(((0,1),(1,2)),(.2,.4,.6),(.8,.7,.5));lj=replace(table(),special_bonds=special);q=replace(models()[1],special_bonds=special);terms=(lj,q);a=evaluate(s,terms,virial=True)
        for i,axis in product(range(4),range(3)):
            values=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),terms).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=4e-10)
        for p in terms:dielectric_tests.DielectricPhysics.affine(self,p,s,evaluate(s,(p,),virial=True))
        self.assertAlmostEqual(a.energy,evaluate(s,(lj,)).energy+evaluate(s,(q,)).energy,delta=2e-16)

    def test_mixing_source_imports_and_explicit_overrides(self):
        for rule in ('geometric','arithmetic','sixthpower'):
            p=table(rule)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'system.data';write_data(path,p);result=RadialMixture(read_lammps_data(path).radial_pairs('lj/gromacs',mixing=rule));self.assertEqual(result,p)
                write_data(path,table(rule,True),combined=True);result=RadialMixture(read_lammps_data(path).radial_pairs('lj/gromacs/coul/gromacs',inner=1.6,cutoff=3.,mixing=rule));self.assertEqual(result,table(rule,True))
            override=GromacsLennardJones.mixture(((1,1,.3,.9,1.6,3.),(2,2,.2,1.,1.5,2.8),(1,2,.9,1.2,1.3,2.7)),mixing=rule);self.assertEqual(override._parameters[1,2].epsilon,.9)

    def test_images_serialization_inactive_domains_and_extreme_charge_products(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),charges=(.2,))
        for p in models():
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p);image=PeriodicImages(p);a=evaluate(s,(image,),virial=True);self.assertEqual(a.forces,((0.,)*3,));dielectric_tests.DielectricPhysics.affine(self,image,s,a)
            with self.assertRaises(ValueError):p.radial(0.)
        overlap=State((0,1),(1.,)*2,((0.,)*3,)*2,((0.,)*3,)*2)
        for p in (GromacsLennardJones(0.,0.),GromacsCoulomb()):self.assertEqual(evaluate(overlap,(p,)).energy,0.)
        for r,charge,p in ((1e-100,1e-200,models()[1]),(nextafter(1e100,0.),1e180,GromacsCoulomb(5e99,1e100))):
            state=State((0,1),(1.,)*2,((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,charges=(charge,-charge));a=evaluate(state,(p,));e,f=oracle(p,r,charge,-charge)
            self.assertAlmostEqual(a.energy/e,1.,delta=5e-13);self.assertAlmostEqual(a.forces[1][0]/f,1.,delta=5e-13)
        for cls,params in ((GromacsLennardJones,dict(inner=0.)),(GromacsLennardJones,dict(sigma=0.)),(GromacsCoulomb,dict(inner=-1.)),(GromacsCoulomb,dict(dielectric=True))):
            with self.assertRaises(ValueError):cls(**params)


@skipUnless(np is not None,'requires arrays extra')
class GromacsRuns(TestCase):
    def test_numpy_parameters_shapes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)));terms=(GromacsLennardJones(np.float32(.3),np.float32(.9),np.float32(1.6),np.float32(3.)),GromacsCoulomb(np.float32(1.2),np.float32(3.4),np.float32(2.)))
        for p in terms:self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with TemporaryDirectory() as tmp:
            for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                    ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=terms,dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                    for name in ('positions','velocities','forces','charges','quaternions','angular_momenta','angular_velocities','torques'):
                        if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_json_forms_combined_import_deleted_sources_and_protocols(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'system.data';write_data(path,table(uniform=True),combined=True);lj=dict(lammps_coefficients='lj/gromacs/coul/gromacs',inner=1.6,cutoff=3.);q=dict(inner=1.2,cutoff=3.4,dielectric=2.)
                entries=dict(radial_mixture=lj,gromacs_coulomb=q) if dictionary else [dict(lj,style='radial_mixture'),dict(q,style='gromacs_coulomb')]
                source=root/'run.json';source.write_text(json.dumps(dict(version=1,system=dict(file=path.name),potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);path.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)

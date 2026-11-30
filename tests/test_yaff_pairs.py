"""YAFF switched dispersion, Gaussian widths, exclusions, work and persistence."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import hypot,pi,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import YAFFPairs,Cell,State,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_mofff import system,gaussian_series,write_data as mofff_data,model as mofff_model

try:
    import numpy as np
except ImportError:
    np=None


def model(kind='lj',mix='geometric',width=.6):
    sigmas=(.8,1.) if kind=='lj' else (.5,.65)
    return YAFFPairs(((1,1,.1,sigmas[0],.6,3.2),(2,2,.2,sigmas[1],.9,3.)),model=kind,width=width,coulomb_cutoff=3.4,mix=mix)


def decimal_vdw(p,parameters,r):
    with localcontext() as ctx:
        ctx.prec=100;epsilon,sigma,_,cut,_=parameters;e,s,q,c,w=map(Decimal,(epsilon,sigma,r,cut,p.width))
        if not e or q>=c:return 0.,0.
        if p.model=='lj':
            sixth=(s/q)**6;value=4*e*(sixth*sixth-sixth);force=24*e/q*(2*sixth*sixth-sixth)
            edge=4*e*((s/c)**12-(s/c)**6)
        else:
            radius=2*s;rep=Decimal('1.84e5')*e*(-12*q/radius).exp();att=Decimal('2.25')*e*(radius/q)**6
            value=rep-att;force=12*rep/radius-6*att/q
            edge=Decimal('1.84e5')*e*(-12*c/radius).exp()-Decimal('2.25')*e*(radius/c)**6
        if p.energy_shift and not w:value-=edge
        if w and q>c-w:
            x=(c-q)/w;switch=3*x*x-2*x**3;slope=(-6*x+6*x*x)/w
            value,force=value*switch,force*switch-value*slope
        return float(value),float(force)


def charge_oracle(p,parameters,r,weight):
    *_,beta,cut,child=parameters
    in_real=r<p.coulomb_cutoff;in_gauss=r<cut and beta
    if in_real and in_gauss:
        a=gaussian_series(beta,r);b=gaussian_series(p.alpha,r);return tuple(weight*x-y for x,y in zip(a,b))
    if in_real:
        g,f=gaussian_series(p.alpha,r);return weight/r-g,weight/r**2-f
    if in_gauss:
        g,f=gaussian_series(beta,r);return -weight*(1/r-g),-weight*(1/r**2-f)
    return 0.,0.


def write_data(path,p,s=None):
    s=system() if s is None else s;mofff_data(path,s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start)
    full=any(a!=b for a,b,*_ in p.coefficients);header='PairIJ Coeffs' if full else 'Pair Coeffs'
    rows=[row if full else (row[0],*row[2:]) for row in p.coefficients]
    text=text[:start]+header+' # '+p.model+'/switch3/coulgauss/long\n\n'+'\n'.join(' '.join(format(v,'.17g') for v in row) for row in rows)+text[end:]
    if p.special_bonds is not None:
        bonds=p.special_bonds.bonds;text=text.replace('2 atom types',f'2 atom types\n{len(bonds)} bonds\n1 bond types')
        text=text.replace('\n\nAtoms','\n\nBond Coeffs # harmonic\n\n1 0 1\n\nAtoms')
        text+='\nBonds\n\n'+'\n'.join(f'{i+1} 1 {a+1} {b+1}' for i,(a,b) in enumerate(bonds))+'\n'
    path.write_text(text)


class YAFFPhysics(TestCase):
    def test_independent_cubic_switched_lj_mm3_and_gaussian_radial_laws(self):
        for kind,mix,width in product(('lj','mm3'),('geometric','arithmetic','sixthpower'),(0.,.6,4.)):
            p=model(kind,mix,width)
            for parameters in (p._parameters[1,1],p._parameters[1,2],p._parameters[2,2]):
                for r in (.7,1.,1.6,2.4,2.8,2.999999,3.199999):
                    for a,b in zip(p._vdw(parameters,r),decimal_vdw(p,parameters,r)):self.assertAlmostEqual(a,b,delta=3e-14*max(1.,abs(b)))
                for r,w in product((.01,.7,1.6,2.9,3.1,3.3,3.5),(0.,.3,1.)):
                    for a,b in zip(p._charge(parameters,r,w),charge_oracle(p,parameters,r,w)):self.assertAlmostEqual(a,b,delta=5e-14)
        p=replace(model(),energy_shift=True,width=0.);params=p._parameters[1,2]
        for a,b in zip(p._vdw(params,1.),decimal_vdw(p,params,1.)):self.assertAlmostEqual(a,b,delta=3e-15)

    def test_source_mixing_radii_and_ignored_unlike_gamma(self):
        for kind in ('lj','mm3'):
            p=model(kind);a,b=p._parameters[1,1],p._parameters[2,2];cross=p._parameters[1,2]
            self.assertAlmostEqual(cross[0],sqrt(.1*.2),delta=3e-17)
            self.assertAlmostEqual(cross[1],sqrt(a[1]*b[1]) if kind=='lj' else (a[1]+b[1])/2,delta=2e-16)
            self.assertAlmostEqual(cross[2],1/hypot(.6,.9),delta=2e-16)
            rows=(*p.coefficients,(1,2,cross[0],cross[1],99.,cross[3]));explicit=replace(p,coefficients=rows)
            self.assertEqual(evaluate(system(),(p,)),evaluate(system(),(explicit,)))
            point=replace(p,coefficients=tuple((*row[:4],0.,row[5]) for row in p.coefficients));self.assertEqual(point._parameters[1,2][2],0.)

    def test_cartesian_and_all_affine_derivatives_with_molecular_weights(self):
        s=system();x=list(s.positions);x[3]=(4.5,3.,2.8);s=replace(s,positions=x)
        special=SpecialBonds(((0,1),(1,2)),(.2,.4,.7),(.3,.6,.9));h=2e-6
        for kind,width in product(('lj','mm3'),(0.,.6)):
            p=replace(model(kind,width=width),special_bonds=special,kmax=4);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=4e-9)
            self.affine(p,s,a)

    def affine(self,p,s,a,h=2e-6):
        indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            values=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                values.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[indices[tuple(sorted((first,second)))]],-(values[1]-values[0])/(2*h),delta=4e-9)

    def test_overlap_limits_images_imports_serde_and_domains(self):
        s=State((0,1),(1.,)*2,((1.,1.,1.),)*2,((0.,)*3,)*2,Cell((8.,)*3),charges=(.2,-.2))
        p=replace(model(),coefficients=tuple((a,b,0.,sigma,gamma,cut) for a,b,epsilon,sigma,gamma,cut in model().coefficients))
        a=evaluate(s,(p,));self.assertLess(abs(a.energy),.1)
        point=replace(p,coefficients=tuple((*row[:4],0.,row[5]) for row in p.coefficients))
        with self.assertRaises(ValueError):evaluate(s,(point,))
        disabled=replace(point,special_bonds=SpecialBonds(((0,1),),(0.,)*3,(0.,)*3));self.assertAlmostEqual(evaluate(s,(disabled,)).energy,0.,delta=3e-17)
        for kind in ('lj','mm3'):
            p=replace(model(kind),kmax=3);self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'system.data';write_data(path,p);self.assertEqual(read_lammps_data(path).pair_coefficients(kind+'/switch3/coulgauss/long'),p.coefficients)
            primitive=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.7,)*3))
            images=PeriodicImages(p);a=evaluate(primitive,(images,),virial=True);self.assertEqual(a.forces,((0.,)*3,));self.affine(images,primitive,a)
        charged=replace(primitive,cell=Cell((1.73,)*3),charges=(.2,));images=PeriodicImages(replace(p,neutralizing_background=True));a=evaluate(charged,(images,),virial=True)
        self.affine(images,charged,a)
        for params in (dict(model='other'),dict(width=-1.),dict(mix='other'),dict(energy_shift=1),dict(kmax=True),dict(coefficients=()),dict(coefficients=((1,2,.1,.8,.6,3.),))):
            with self.assertRaises(ValueError):replace(model(),**params)


@skipUnless(np is not None,'requires arrays extra')
class YAFFRuns(TestCase):
    def test_baths_finite_particles_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for kind in ('lj','mm3'):
                p=replace(model(kind),kmax=3)
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**controls))
                    saved=Path(tmp)/'state.npz';save_checkpoint(saved,frames[3])
                    for a,b in zip(restart(saved,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_numpy_scalar_settings_keep_double_precision_and_serializable_coefficients(self):
        from matterweave import DampedBuckingham
        from tests.test_mofff import model as mofff,angle
        from tests.test_mm3_bonds import model as bond
        s=system()
        bases=((model(),dict(width=.6,alpha=.7,dielectric=1.3)),(mofff(),dict(cutoff=3.,smooth=.7,alpha=.7,dielectric=1.3)),
            (DampedBuckingham(),dict(amplitude=1.2,decay=2.1,dispersion=.15,damping=.4,cutoff=3.2,smooth=.7)))
        for base,values in bases:
            array_settings={name:np.float32(value) for name,value in values.items()}
            a=replace(base,**array_settings);b=replace(base,**{name:float(value) for name,value in array_settings.items()})
            self.assertEqual(evaluate(s,(a,),virial=True),evaluate(s,(b,),virial=True))
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(a)))),b)
            for name in values:self.assertIs(type(getattr(a,name)),float)
        a=replace(angle(),coefficients=((np.int64(1),np.float32(.4),np.int64(3),np.float32(.6)),),cutoff=np.float32(3.),smooth=np.float32(.7))
        b=replace(bond(),coefficients=((np.int64(1),np.float32(.4),np.float32(1.2)),),angstrom=np.float32(.7))
        for potential in (a,b):
            restored=potential_from_spec(json.loads(json.dumps(potential_spec(potential))))
            self.assertEqual(evaluate(s,(potential,),virial=True),evaluate(s,(restored,),virial=True))

        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        potential=replace(model(),width=np.float32(.6),alpha=np.float32(.7),kmax=np.int64(3))
        frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,charges=s.charges,potentials=(potential,),dt=.0001,steps=8,pressure=True))
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'numpy-scalars.npz';save_checkpoint(path,frames[3])
            for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)

    def test_both_protocol_forms_imports_and_deleted_sources(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary,kind in product((False,True),('lj','mm3')):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'system.data';p=model(kind);write_data(path,p);source=root/'run.json'
                params=dict(model=kind,lammps_coefficients=kind+'/switch3/coulgauss/long',width=.6,cutoff=3.,coulomb_cutoff=3.4,kmax=3)
                entries=dict(yaff_pairs=params) if dictionary else [dict(params,style='yaff_pairs')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=path.name),potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);path.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));saved=root/'saved.npz';save_checkpoint(saved,frames[2])
                for a,b in zip(restart(saved,steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)

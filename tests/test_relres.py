"""Fine/coarse RelRes polynomials, source endpoint slopes and continued dynamics."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import RelResLennardJones,RelResPairs,SmoothLennardJones,State,Cell,evaluate,PeriodicImages,SpecialBonds,NoseHoover,IsotropicNPT,Langevin,read_lammps_data
from matterweave.native import potential_spec,potential_from_spec
from tests import test_dielectric_correction as dielectric_tests
from tests.test_mofff import system,write_data as mofff_data,model as mofff_model

try:
    import numpy as np
except ImportError:
    np=None


FIELDS=('fine_epsilon','fine_sigma','coarse_epsilon','coarse_sigma','fine_inner','fine_outer','coarse_inner','cutoff')


def model():return RelResLennardJones()


def table(kind='hybrid',mix='geometric',mode='energy_shift'):
    coarse=(.2,1.) if kind=='hybrid' else (0.,0.)
    rows=((1,1,.3,.9,*coarse,1.3,1.7,2.2,3.),(2,2,.2,.8,.1,.95,1.2,1.6,2.1,2.9))
    return RelResPairs(rows,mix=mix,cutoff_mode=mode)


def oracle(p,r):
    with localcontext() as ctx:
        ctx.prec=110;ef,sf,ec,sc,a,b,c,d=map(Decimal,(getattr(p,name) for name in FIELDS));r=Decimal(r)
        def core(e,s,q):
            if not e:return Decimal(0),Decimal(0),Decimal(0)
            x=(s/q)**6;return 4*e*x*(x-1),24*e*x*(2*x-1)/q,24*e*x*(7-26*x)/(q*q)
        def polynomial(force,slope,width):
            if not width:return (force,slope,Decimal(0),Decimal(0))
            u=-3*force/width**2-2*slope/width;v=2*force/width**3+slope/width**2
            return force,slope,u,v
        def integrate(coeff,q):return sum(value*q**(k+1)/(k+1) for k,value in enumerate(coeff))
        cg0,fcg,dcg=core(ec,sc,c);outer=polynomial(fcg,dcg,d-c)
        edge=cg0-integrate(outer,d-c) if d>c else cg0
        edge_force=Decimal(0) if d>c else fcg
        def coarse(q):
            if q<c or c==d:return core(ec,sc,q)[:2]
            t=q-c;return cg0-integrate(outer,t),sum(value*(t**k if k else 1) for k,value in enumerate(outer))
        e0,f0,s0=core(ef,sf,a);right=coarse(b)[0]
        if b>a:
            width=b-a;fine=polynomial(f0,s0,width);_,f1,s1=core(ec,sc,b)
            turnon=(Decimal(0),Decimal(0),3*f1/width**2+s1/width,-2*f1/width**3-s1/width**2)
            bridge=tuple(x+y for x,y in zip(fine,turnon));join=right+integrate(bridge,width)
        else:bridge=(Decimal(0),)*4;join=right
        if r<a:e,f=core(ef,sf,r)[:2];e+=join-e0
        elif r<b:
            t=r-a;e=join-integrate(bridge,t);f=sum(value*(t**k if k else 1) for k,value in enumerate(bridge))
        else:e,f=coarse(r)
        if d==a:edge_force=core(ef,sf,d)[1]
        if p.cutoff_mode!='none':e-=edge
        if p.cutoff_mode=='force_shift':e+=(r-d)*edge_force;f-=edge_force
        return (float(e),float(f)) if r<d else (0.,0.)


def actual(p,r):
    if r>=p.cutoff:return 0.,0.
    e,f=p.radial(r);edge,force=p._cutoff_values()
    if p.cutoff_mode!='none':e-=edge
    if p.cutoff_mode=='force_shift':e+=(r-p.cutoff)*force;f-=force
    return e,f


def write_data(path,p,s=None,special=None):
    s=replace(system(),charges=(0.,)*4) if s is None else s;mofff_data(path,s,mofff_model());text=path.read_text();start=text.index('PairIJ Coeffs');end=text.index('\n\nAtoms',start)
    diagonal=all(a==b for a,b,*_ in p.coefficients);section='Pair Coeffs' if diagonal else 'PairIJ Coeffs'
    text=text[:start]+section+' # lj/relres\n\n'+'\n'.join(' '.join(format(v,'.17g') for v in ((row[0],*row[2:]) if diagonal else row)) for row in p.coefficients)+text[end:]
    if max(s.types)>2:
        text=text.replace('2 atom types',f'{max(s.types)} atom types').replace('Masses\n\n1 1\n2 1','Masses\n\n'+'\n'.join(f'{i} 1' for i in range(1,max(s.types)+1)))
    if special is not None:
        text=text.replace(f'{max(s.types)} atom types',f'{max(s.types)} atom types\n{len(special.bonds)} bonds\n1 bond types').replace('\n\nAtoms','\n\nBond Coeffs # harmonic\n\n1 0 1\n\nAtoms')
        text+='\nBonds\n\n'+'\n'.join(f'{i+1} 1 {a+1} {b+1}' for i,(a,b) in enumerate(special.bonds))+'\n'
    path.write_text(text.replace('MOF-FF data','RelRes pair data',1))


class RelResPhysics(TestCase):
    def test_independent_polynomials_degenerate_joins_and_tiny_tails(self):
        p=model();profiles=(p,replace(p,coarse_epsilon=0.,coarse_sigma=0.),replace(p,fine_epsilon=0.,fine_sigma=0.),replace(p,fine_outer=p.fine_inner),replace(p,coarse_inner=p.cutoff),replace(p,fine_inner=1.7,fine_outer=1.7,coarse_inner=1.7,cutoff=1.7))
        for base,mode in product(profiles,('none','energy_shift','force_shift')):
            p=replace(base,cutoff_mode=mode)
            for r in (.5,.9,1.2,p.fine_inner,(p.fine_inner+p.fine_outer)/2,p.fine_outer,2.1,2.5,nextafter(p.cutoff,0.),p.cutoff):
                a=actual(p,r);expected=oracle(p,r)
                for x,y in zip(a,expected):self.assertAlmostEqual(x,y,delta=2e-13*max(1.,abs(y)))
        p=replace(model(),coarse_epsilon=0.,coarse_sigma=0.);r=nextafter(p.cutoff,0.)
        for a,b in zip(actual(p,r),oracle(p,r)):self.assertAlmostEqual(a/b,1.,delta=6e-14)
        smooth=SmoothLennardJones(p.fine_epsilon,p.fine_sigma,p.fine_inner,p.fine_outer,'energy_shift')
        for r in (.9,1.3,1.5,1.65):
            for a,b in zip(actual(p,r),smooth.radial(r)):self.assertAlmostEqual(a,b,delta=2e-16)

    def test_cartesian_nine_cell_changes_and_source_endpoint_slope(self):
        s=system();h=2e-6;special=SpecialBonds(((0,1),(1,2)),(.3,.6,.9),(0.,)*3)
        for mode in ('none','energy_shift','force_shift'):
            p=replace(table(mode=mode),special_bonds=special);a=evaluate(s,(p,),virial=True)
            for i,axis in product(range(4),range(3)):
                values=[]
                for sign in (-1,1):
                    x=[list(row) for row in s.positions];x[i][axis]+=sign*h;values.append(evaluate(replace(s,positions=x),(p,)).energy)
                self.assertAlmostEqual(a.forces[i][axis],-(values[1]-values[0])/(2*h),delta=4e-9)
            dielectric_tests.DielectricPhysics.affine(self,p,s,a)
        p=model();r=p.fine_outer;step=1e-6;left=(p.radial(r)[1]-p.radial(r-step)[1])/step;right=(p.radial(r+step)[1]-p.radial(r)[1])/step;expected=p._coarse._core(r,with_slope=True)[2]
        self.assertAlmostEqual(left,-expected,delta=2e-5);self.assertAlmostEqual(right,expected,delta=2e-5)

    def test_source_classification_mixing_imports_and_overrides(self):
        rows=((1,1,.3,.9,.2,1.),(2,2,.2,.8,0.,0.),(3,3,0.,0.,.15,1.1))
        for rule in ('geometric','arithmetic','sixthpower'):
            p=RelResPairs(rows,mix=rule);mixed=p._table._parameters
            self.assertEqual(mixed[1,2].coarse_epsilon,0.);self.assertEqual(mixed[1,2].cutoff,mixed[1,2].fine_outer)
            self.assertEqual(mixed[1,3].fine_epsilon,0.);self.assertGreater(mixed[1,3].coarse_epsilon,0.)
            self.assertEqual(mixed[2,3].fine_epsilon,0.);self.assertEqual(mixed[2,3].coarse_epsilon,0.)
            override=replace(p,coefficients=(*p.coefficients,(1,2,.8,1.,.3,1.1,1.3,1.7,2.2,3.)));self.assertEqual(override._table._parameters[1,2].coarse_epsilon,.3)
            s=replace(system(),types=(1,2,3,1))
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'system.data';write_data(path,p,s);result=RelResPairs(read_lammps_data(path).relres_coefficients(),mix=rule);self.assertEqual(result,p)

    def test_images_serde_inactive_plateaus_and_domains(self):
        s=State((0,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.73,)*3),types=(1,))
        for p in (model(),table()):
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p);a=evaluate(s,(PeriodicImages(p),),virial=True);self.assertEqual(a.forces,((0.,)*3,));dielectric_tests.DielectricPhysics.affine(self,PeriodicImages(p),s,a)
        p=replace(model(),fine_epsilon=0.,fine_sigma=0.);self.assertEqual(actual(p,0.)[1],0.);self.assertEqual(actual(p,0.),actual(p,.1))
        with self.assertRaises(ValueError):actual(model(),0.)
        for params in (dict(fine_inner=0.),dict(fine_outer=2.5),dict(fine_sigma=0.),dict(coarse_epsilon=-1.)):
            with self.assertRaises(ValueError):replace(model(),**params)


@skipUnless(np is not None,'requires arrays extra')
class RelResRuns(TestCase):
    def test_numpy_scalars_shapes_modes_baths_and_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),cell=Cell((8.,9.,10.)))
        with TemporaryDirectory() as tmp:
            for mode in ('none','energy_shift','force_shift'):
                p=table(mode=mode);p=replace(p,coefficients=tuple((*row[:2],*map(np.float32,row[2:])) for row in p.coefficients));self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
                for geometry,controls in product(({},dict(radii=(.2,)*4),dict(semiaxes=((.2,.3,.4),)*4,angular_momenta=((.01,.02,.03),)*4)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(p,),dt=.0001,steps=6,pressure=True,**geometry,**controls));path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[2])
                    for a,b in zip(restart(path,steps=4,pressure=True),frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.pressure_tensor,b.pressure_tensor);self.assertEqual(a.extended_energy,b.extended_energy)

    def test_both_json_forms_imported_sources_deleted_inputs_and_protocols(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);path=root/'system.data';write_data(path,table());params=dict(lammps_coefficients='lj/relres');entries=dict(relres_pairs=params) if dictionary else [dict(params,style='relres_pairs')]
                source=root/'run.json';source.write_text(json.dumps(dict(version=1,system=dict(file=path.name),potentials=entries,dt=.0001,stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);path.unlink();source.unlink();frames=list(run_protocol(run,pressure=True));save_checkpoint(root/'saved.npz',frames[2])
                for a,b in zip(restart(root/'saved.npz',steps=None,pressure=True),frames[2:]):np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces);self.assertEqual(a.potential_energy,b.potential_energy)

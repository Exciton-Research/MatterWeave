"""SPICA radial forms, conservative 1-3 cores, angle paths and persistence."""

from dataclasses import replace
from decimal import Decimal,localcontext
from itertools import product
import json
from math import cos,hypot,nextafter,pi,sin
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (SPICAAngles,SPICAPairs,Mie,HarmonicAngles,PeriodicImages,
    Cell,State,evaluate,read_lammps_data,NoseHoover,IsotropicNPT,Langevin)
from matterweave.spica import POWERS,_repulsion
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_spec,potential_from_spec
from tests.test_angle_extensions import system
from tests.test_gaussian_angles import write_data as gaussian_data,model as gaussian_model
from tests.test_mie import system as fluid

try:
    import numpy as np
except ImportError:
    np=None


def angle(kind='lj12_6',scale=1.):
    return SPICAAngles(((0,1,2,1),),((1,.4,.8,scale),),((1,1,kind,.1,1.2),))


def pairs(kind=None):
    kinds=(kind,)*3 if kind else ('lj9_6','lj12_4','lj12_5')
    return SPICAPairs(tuple((a,b,name,e,s,r) for name,(a,b,e,s,r) in zip(kinds,
        ((1,1,.1,.9,2.8),(1,2,.2,1.1,3.),(2,2,.3,1.2,3.2)))))


def write_data(path,p,s=None):
    gaussian_data(path,gaussian_model(),s)
    values=list(p.coefficients[0]);values[2]*=180/pi
    text=path.read_text();start=text.index('Angle Coeffs');end=text.index('\n\nAtoms',start)
    text=text[:start]+'Angle Coeffs # spica\n\n'+' '.join(format(v,'.17g') for v in values)+text[end:]
    text=text.replace('1 angles\n','2 bonds\n1 bond types\n1 angles\n')+'\nBonds\n\n1 1 1 2\n2 1 2 3\n'
    if s is not None:
        for axis,length in zip('xyz',s.cell.lengths):
            text=text.replace(f'0 10 {axis}lo {axis}hi',f'0 {length:.17g} {axis}lo {axis}hi')
        if any(s.cell.tilts):text=text.replace('\n\nMasses','\n'+' '.join(map(str,s.cell.tilts))+' xy xz yz\n\nMasses')
    path.write_text(text.replace('Gaussian angle import','SPICA angle import',1))


def decimal_repulsion(parameters,r):
    _,epsilon,_,cutoff,n,m=parameters
    if r>=cutoff or not epsilon:return 0.,0.
    with localcontext() as ctx:
        ctx.prec=100
        e,c,n,m,r=map(Decimal.from_float,map(float,(epsilon,cutoff,n,m,r)))
        x=(c/r).ln();a,b=(n*x).exp(),(m*x).exp()
        return float(e*(m*a-n*b+n-m)/(n-m)),float(e*n*m*(a-b)/(n-m)/r)


class SPICAPhysics(TestCase):
    def test_named_pairs_equal_mie_and_all_types_are_explicit(self):
        for kind in (*POWERS,None):
            p=pairs(kind);s=fluid();actual=evaluate(s,(p,),virial=True)
            from matterweave import RadialMixture
            expected=RadialMixture(tuple((a,b,Mie(e,sigma,*POWERS[name],cutoff)) for a,b,name,e,sigma,cutoff in p.coefficients))
            self.assertEqual(actual,evaluate(s,(expected,),virial=True))
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        p=SPICAPairs(((1,1,'lj12_6',.1,1.,3.),))
        with self.assertRaisesRegex(ValueError,'explicit'):evaluate(fluid(),(p,))
        with self.assertRaises(ValueError):SPICAPairs(((1,1,'bad',.1,1.,3.),))

    def test_stable_minimum_roots_against_decimal(self):
        for kind in POWERS:
            p=angle(kind);parameters=p._terms[0].pairs[1,1];cutoff=parameters[3]
            for r in (.8*cutoff,.95*cutoff,cutoff-1e-8,nextafter(cutoff,0.)):
                observed=_repulsion(parameters,r);expected=decimal_repulsion(parameters,r)
                for a,b in zip(observed,expected):self.assertAlmostEqual(a/b,1.,delta=3e-14)
            self.assertEqual(_repulsion(parameters,cutoff),(0.,0.))
            self.assertEqual(_repulsion(parameters,cutoff+1.),(0.,0.))

    def test_harmonic_plus_independent_endpoint_mie_composition(self):
        s=system()
        for kind,scale in product(POWERS,(0.,.3,1.)):
            p=angle(kind,scale);actual=evaluate(s,(p,),virial=True)
            harmonic=evaluate(s,(HarmonicAngles(((0,1,2),),.8,.8),),virial=True)
            endpoints=State((0,2),(1.,)*2,(s.positions[0],s.positions[2]),((0.,)*3,)*2,s.cell)
            params=p._terms[0].pairs[1,1];cutoff=params[3]
            radial=evaluate(endpoints,(Mie(.1,1.2,*POWERS[kind],cutoff,cutoff_mode='energy_shift'),),virial=True)
            self.assertAlmostEqual(actual.energy,harmonic.energy+scale*radial.energy,delta=6e-16)
            for i,extra in ((0,radial.forces[0]),(1,(0.,)*3),(2,radial.forces[1])):
                for v,w,z in zip(actual.forces[i],harmonic.forces[i],extra):self.assertAlmostEqual(v,w+scale*z,delta=2e-14)

    def test_cartesian_all_affine_work_and_unfolded_angle_path(self):
        p=angle();s=replace(system(),cell=Cell((10.,)*3,(.4,-.3,.2)));h=1e-6;a=evaluate(s,(p,),virial=True)
        for i,axis in product(range(3),range(3)):
            energies=[]
            for sign in (-1,1):
                x=[list(row) for row in s.positions];x[i][axis]+=sign*h
                energies.append(evaluate(replace(s,positions=x),(p,)).energy)
            self.assertAlmostEqual(a.forces[i][axis],-(energies[1]-energies[0])/(2*h),delta=2e-8)
        index={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
        for first,second in product(range(3),repeat=2):
            energies=[]
            for sign in (-1,1):
                transform=lambda row:tuple(v+sign*h*row[first] if axis==second else v for axis,v in enumerate(row))
                cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                energies.append(evaluate(replace(s,cell=cell,positions=tuple(rotate(rotation,transform(row)) for row in s.positions)),(p,)).energy)
            self.assertAlmostEqual(a.virial[index[tuple(sorted((first,second)))]],-(energies[1]-energies[0])/(2*h),delta=2e-8)
        theta=2.5;s=State((0,1,2),(1.,)*3,((3.5,2.,2.),(2.,2.,2.),(2.+1.5*cos(theta),2.+1.5*sin(theta),2.)),((0.,)*3,)*3,
            Cell((4.,)*3),types=(1,2,1))
        p=replace(p,pairs=((1,1,'lj12_6',.1,1.6),))
        self.assertAlmostEqual(evaluate(s,(p,)).energy,evaluate(s,(HarmonicAngles(((0,1,2),),.8,.8),)).energy,delta=2e-15)
        self.assertGreater(_repulsion(p._terms[0].pairs[1,1],hypot(*s.displacement(0,2)))[0],0.)

    def test_scale_off_and_typed_native_scale_semantics(self):
        p=SPICAAngles(((0,1,2,1),),((1,.4,.8,0.),))
        actual,expected=evaluate(system(),(p,)),evaluate(system(),(HarmonicAngles(((0,1,2),),.8,.8),))
        self.assertAlmostEqual(actual.energy,expected.energy,delta=1e-16)
        for a,b in zip(actual.forces,expected.forces):
            for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=2e-16)
        params=angle()._terms[0].pairs[1,1]
        with self.assertRaises(ValueError):_repulsion(params,0.)
        zero=replace(angle(),pairs=((1,1,'lj12_6',0.,1.2),))
        self.assertEqual(_repulsion(zero._terms[0].pairs[1,1],0.),(0.,0.))
        for kwargs in (dict(pairs=()),dict(coefficients=((1,.4,.8,-1.),)),dict(pairs=((1,1,'bad',.1,1.2),))):
            with self.assertRaises(ValueError):replace(angle(),**kwargs)
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(angle())))),angle())

    def test_source_import_scale_default_and_legacy_alias(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'molecule.data';write_data(path,angle())
            text=path.read_text();line=text.split('Angle Coeffs # spica\n\n')[1].splitlines()[0]
            for ending,scale in (('',1.),(' 0.3',.3),(' lj9_6 0 .9',0.),(' lj12_4 .2 .9',1.)):
                path.write_text(text.replace(line,line.rsplit(' ',1)[0]+ending))
                for style in ('spica','sdk'):
                    row=read_lammps_data(path).typed_coefficients('Angles',style)[0]
                    self.assertEqual(row[-1],scale);self.assertAlmostEqual(row[2],.8,delta=2e-16)


@skipUnless(np is not None,'requires arrays extra')
class SPICARuns(TestCase):
    def test_both_models_baths_and_finite_body_exact_continuation(self):
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        p=pairs();numeric=SPICAPairs(tuple((np.int64(a),np.int64(b),kind,np.float64(e),np.float64(sigma),np.float64(cutoff))
            for a,b,kind,e,sigma,cutoff in p.coefficients))
        self.assertEqual(evaluate(fluid(),(p,),virial=True),evaluate(fluid(),(numeric,),virial=True))
        with TemporaryDirectory() as tmp:
            for p,s in ((angle(),system()),(pairs(),fluid())):
                n=len(s.ids)
                for geometry,control in product(({},dict(radii=(.2,)*n),dict(semiaxes=((.2,.3,.4),)*n,angular_momenta=((.01,.02,.03),)*n)),
                        ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=IsotropicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81)))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,
                        potentials=(p,),dt=.0001,steps=8,pressure=True,**geometry,**control))
                    path=Path(tmp)/'state.npz';save_checkpoint(path,frames[3])
                    for a,b in zip(restart(path,steps=5,pressure=True),frames[3:]):
                        for field in ('positions','velocities','forces','quaternions','angular_momenta','angular_velocities','torques'):
                            if getattr(a,field) is not None:np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
                        self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)

    def test_imported_both_protocol_forms_and_deleted_files(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        for dictionary in (False,True):
            with TemporaryDirectory() as tmp:
                root=Path(tmp);data,source=root/'molecule.data',root/'run.json';p=angle();write_data(data,p)
                params=dict(topology='system',lammps_coefficients='spica',pairs=p.pairs)
                pair_params=dict(coefficients=((1,1,'lj12_6',.1,1.2,3.2),(1,2,'lj12_6',0.,1.,3.2),(2,2,'lj12_6',0.,1.,3.2)))
                entries=dict(spica_angles=params,spica_pairs=pair_params) if dictionary else [dict(params,style='spica_angles'),dict(pair_params,style='spica_pairs')]
                source.write_text(json.dumps(dict(version=1,system=dict(file=data.name),potentials=entries,dt=.0001,
                    special_bonds=dict(lj=[0.,0.,0.],bonds='system'),
                    stages=[dict(name='free',steps=3),dict(name='bath',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
                run=read_run(source);data.unlink();source.unlink();frames=list(run_protocol(run,pressure=True))
                path=root/'saved.npz';save_checkpoint(path,frames[2])
                for a,b in zip(restart(path,steps=None,pressure=True),frames[2:]):
                    np.testing.assert_array_equal(a.positions,b.positions);np.testing.assert_array_equal(a.forces,b.forces)
                    self.assertEqual(a.potential_energy,b.potential_energy);self.assertEqual(a.extended_energy,b.extended_energy)

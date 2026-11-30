"""Primitive covalent cells retain distinct neighbor images and complete stars."""

from dataclasses import replace
from itertools import product
import json
from math import cos,exp,pi,sin,sqrt
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase,skipUnless

from matterweave import (CovalentImages,StillingerWeber,Tersoff,TersoffZBL,ShiftedTersoff,
    Cell,State,Coulomb,PeriodicImages,evaluate)
from matterweave.cell_basis import canonical_cell,rotate
from matterweave.native import potential_from_spec,potential_spec
from tests.test_covalent_null import models as mixture_models
from tests.test_tersoff_modified import model as modified

try:
    import numpy as np
except ImportError:
    np=None


def models():
    singles=(StillingerWeber(epsilon=1.,sigma=1.,a=2.,lambda_=2.),
        Tersoff(A=20.,B=8.,lambda1=2.,lambda2=1.,c=2.,d=1.,beta=.1,n=1.,R=2.,D=.3),
        TersoffZBL(A=20.,B=8.,lambda1=2.,lambda2=1.,c=2.,d=1.,beta=.1,n=1.),modified())
    mixtures=tuple(mixture_models())
    return singles+mixtures+tuple(ShiftedTersoff(p,shift) for p in singles[1:]+mixtures[1:] for shift in (-.1,.1))


def system():
    return State((7,19),(1.,2.),((.3,.4,.5),(1.9,1.3,1.1)),((.01,-.02,.03),(-.02,.01,.01)),
        Cell((3.2,3.4,3.6),(.4,-.2,.3)),types=(1,2))


def replicate(s,factors):
    positions=[];types=[];masses=[];velocities=[]
    for image in product(*(range(n) for n in factors)):
        shift=s.cell.cartesian(image)
        positions.extend(tuple(x+d for x,d in zip(row,shift)) for row in s.positions)
        types.extend(s.types);masses.extend(s.masses);velocities.extend(s.velocities)
    lx,ly,lz=s.cell.lengths;xy,xz,yz=s.cell.tilts;nx,ny,nz=factors
    cell=Cell((nx*lx,ny*ly,nz*lz),(ny*xy,nz*xz,nz*yz),s.cell.periodic)
    return State(range(len(positions)),masses,positions,velocities,cell,types=types)


def simple_cubic_models():
    return (StillingerWeber(epsilon=.7,sigma=1.,a=1.6,lambda_=.4,gamma=1.,A=1.1,B=.3,p=4.,q=0.),
        Tersoff(m=1,gamma=1.,lambda3=.2,c=1.,d=.5,h=-.4,n=1.,beta=.1,lambda2=1.,B=2.,
            R=1.35,D=.2,lambda1=2.,A=4.))


def cubic_reference(p,r):
    if type(p) is StillingerWeber:
        factor=p.A*p.epsilon*exp(p.sigma/(r-p.cutoff))
        shape=p.B*(p.sigma/r)**p.p-(p.sigma/r)**p.q
        pair=factor*shape
        derivative=factor*((-p.p*p.B*(p.sigma/r)**p.p+p.q*(p.sigma/r)**p.q)/r-shape*p.sigma/(r-p.cutoff)**2)
        angular=(8/3)*p.lambda_*p.epsilon*exp(2*p.gamma*p.sigma/(r-p.cutoff))
        slope=3*derivative-angular*2*p.gamma*p.sigma/(r-p.cutoff)**2
        return 3*pair+angular,-r*slope/3
    f=.5*(1-sin(pi*(r-p.R)/(2*p.D)))
    df=-pi*cos(pi*(r-p.R)/(2*p.D))/(4*p.D)
    g=lambda c:p.gamma*(1+p.c*p.c/p.d**2-p.c*p.c/(p.d**2+(p.h-c)**2))
    angular=g(-1)+4*g(0);zeta=f*angular
    bond=1/sqrt(1+p.beta*zeta);db=-.5*p.beta*df*angular/(1+p.beta*zeta)**1.5
    rep,att=p.A*exp(-p.lambda1*r),p.B*exp(-p.lambda2*r)
    energy=3*f*(rep-bond*att)
    slope=3*(df*(rep-bond*att)+f*(-p.lambda1*rep-db*att+p.lambda2*bond*att))
    return energy,-r*slope/3


class CovalentImageGraphs(TestCase):
    def test_independent_one_atom_sw_and_tersoff_cubic_stars(self):
        s=State((7,),(1.,),((.2,.3,.4),),((0.,)*3,),Cell((1.2,)*3))
        for p in simple_cubic_models():
            result=evaluate(s,[CovalentImages(p)],virial=True)
            energy,diagonal=cubic_reference(p,1.2)
            self.assertAlmostEqual(result.energy,energy,delta=3e-16)
            self.assertEqual(result.forces,((0.,)*3,))
            for value in result.virial[:3]:self.assertAlmostEqual(value,diagonal,delta=8e-16)
            self.assertEqual(result.virial[3:],(0.,)*3)
            self.assertNotEqual(energy,0.)

    def test_all_models_match_replicated_minimum_image_cells(self):
        for p in models():
            for periodic in ((True,)*3,(True,True,False),(False,False,False)):
                s=replace(system(),cell=Cell(system().cell.lengths,system().cell.tilts,periodic))
                factors=tuple(3 if flag else 1 for flag in periodic);copies=factors[0]*factors[1]*factors[2]
                expanded=replicate(s,factors)
                actual=evaluate(s,[CovalentImages(p)],virial=True);expected=evaluate(expanded,[p],virial=True)
                self.assertAlmostEqual(actual.energy,expected.energy/copies,delta=8e-11)
                for a,b in zip(actual.virial,expected.virial):self.assertAlmostEqual(a,b/copies,delta=2e-10)
                for i,force in enumerate(expected.forces):
                    for a,b in zip(force,actual.forces[i%len(s.ids)]):self.assertAlmostEqual(a,b,delta=2e-10)

    def test_particle_and_nine_full_cell_derivatives(self):
        s=system();h=2e-6
        for parent in models()[:8]+(models()[8],models()[-1]):
            p=CovalentImages(parent);actual=evaluate(s,[p],virial=True)
            for i,a in product(range(2),range(3)):
                energies=[]
                for sign in (-2,-1,1,2):
                    x=[list(row) for row in s.positions];x[i][a]+=sign*h
                    energies.append(evaluate(replace(s,positions=x),[p]).energy)
                slope=(energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
                self.assertAlmostEqual(actual.forces[i][a],-slope,delta=2e-8)
            indices={(0,0):0,(1,1):1,(2,2):2,(0,1):3,(0,2):4,(1,2):5}
            for a,b in product(range(3),repeat=2):
                energies=[]
                for sign in (-2,-1,1,2):
                    transform=lambda row:tuple(v+sign*h*row[a] if axis==b else v for axis,v in enumerate(row))
                    cell,rotation=canonical_cell(tuple(transform(row) for row in s.cell.vectors),s.cell.periodic)
                    x=tuple(rotate(rotation,transform(row)) for row in s.positions)
                    energies.append(evaluate(replace(s,positions=x,cell=cell),[p]).energy)
                slope=(energies[0]-8*energies[1]+8*energies[2]-energies[3])/(12*h)
                self.assertAlmostEqual(actual.virial[indices[min(a,b),max(a,b)]],-slope,delta=5e-8)

    def test_null_overlap_lattice_translations_and_mapping_validation(self):
        base=system()
        state=State((7,19,41),(1.,2.,3.),base.positions+(base.positions[1],),base.velocities+((0.,)*3,),base.cell,types=(1,2,4))
        for parent in mixture_models():
            p=CovalentImages(parent);first=evaluate(base,[p],virial=True);second=evaluate(state,[p],virial=True)
            self.assertEqual(first.energy,second.energy);self.assertEqual(first.virial,second.virial)
            self.assertEqual(second.forces[:2],first.forces);self.assertEqual(second.forces[2],(0.,)*3)
            shifted=replace(state,positions=tuple(tuple(x+d for x,d in zip(row,state.cell.cartesian(image))) for row,image in
                zip(state.positions,((2,-1,1),(-1,2,0),(3,-2,1)))))
            result=evaluate(shifted,[p],virial=True)
            self.assertAlmostEqual(first.energy,result.energy,delta=5e-13)
            for a,b in zip(second.forces,result.forces):
                for x,y in zip(a,b):self.assertAlmostEqual(x,y,delta=2e-12)
            self.assertEqual(evaluate(replace(state,types=(4,4,4)),[p]).forces,((0.,)*3,)*3)
            with self.assertRaisesRegex(ValueError,'mapping'):evaluate(replace(state,types=(1,2,9)),[p])

    def test_local_scope_limits_and_safe_nested_specification(self):
        s=system();p=CovalentImages(models()[0])
        self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(p)))),p)
        with self.assertRaisesRegex(ValueError,'cutoff|box'):evaluate(s,[p.model])
        evaluate(s,[p])
        with self.assertRaisesRegex(ValueError,'cutoff|box'):evaluate(s,[p,Coulomb(cutoff=2.)])
        for change in (dict(max_images=0),dict(max_sites=True),dict(model=Coulomb())):
            with self.assertRaises(ValueError):replace(p,**change)
        with self.assertRaisesRegex(ValueError,'max_images'):evaluate(s,[replace(p,max_images=1)])
        with self.assertRaisesRegex(ValueError,'max_sites'):evaluate(s,[replace(p,max_sites=2)])
        with self.assertRaises(ValueError):PeriodicImages(p.model)
        with self.assertRaisesRegex(ValueError,'overlap'):evaluate(replace(s,positions=(s.positions[0],)*2),[p])


@skipUnless(np is not None,'requires arrays extra')
class CovalentImagesArrays(TestCase):
    def test_all_models_exact_point_finite_nuclear_ensemble_continuation(self):
        from matterweave import NoseHoover,AxisNPT,TriclinicNPT,Langevin
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        s=replace(system(),ids=(0,1),cell=Cell(system().cell.lengths))
        for parent in models()[:8]+(models()[8],models()[-1]):
            p=CovalentImages(parent)
            for kind,geometry in (('point',{}),('sphere',dict(radii=(.2,.3))),
                    ('body',dict(semiaxes=((.2,.3,.4),)*2,angular_momenta=((.01,.02,.03),)*2))):
                for bath in ({},dict(nvt=NoseHoover(.1,.3)),dict(npt=AxisNPT(.1,.001,.3,1.,axes=('x','y'),couple='xy')),
                        dict(npt=TriclinicNPT(.1,.001,.3,1.)),dict(thermostat=Langevin(.1,.3,81))):
                    frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=[p],
                        dt=.0001,steps=4,pressure=True,**geometry,**bath))
                    with TemporaryDirectory() as tmp:
                        path=Path(tmp)/'images.npz';save_checkpoint(path,frames[2]);actual=list(restart(path,steps=2,pressure=True))
                    for a,b in zip(actual,frames[2:]):
                        for name in ('positions','velocities','forces','quaternions','angular_momenta'):
                            if getattr(a,name) is not None:np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                        self.assertEqual(a.potential_energy,b.potential_energy)
                        self.assertEqual(a.pressure_tensor,b.pressure_tensor)
                        self.assertEqual(a.extended_energy,b.extended_energy)

    def test_runfile_embeds_shifted_mixture_without_source_files(self):
        from matterweave.runfile import read_run
        from matterweave.protocol import run_protocol
        from matterweave.checkpoint import save_checkpoint,restart
        s=system();parent=tuple(mixture_models())[-1]
        with TemporaryDirectory() as tmp:
            root=Path(tmp);coeff=root/'parameters.modc';source=root/'run.json'
            coeff.write_text('\n'.join(' '.join(map(str,row)) for row in parent.records)+'\n')
            source.write_text(json.dumps(dict(version=1,positions=s.positions,velocities=s.velocities,masses=s.masses,
                types=s.types,box=s.cell.lengths,tilts=s.cell.tilts,dt=.0001,potentials=[dict(style='covalent_images',
                    model=dict(style='shifted_tersoff',shift=-.1,pair=dict(style='tersoff_modified_mixture',
                        file=coeff.name,type_elements=parent.type_elements,constant_term=True)))],
                stages=[dict(name='free',steps=3),dict(name='warm',steps=3,nvt=dict(temperature=.1,tdamp=.3))])))
            run=read_run(source);self.assertIn(coeff,run.source_paths);coeff.unlink();source.unlink()
            frames=list(run_protocol(run,pressure=True));path=root/'saved.npz';save_checkpoint(path,frames[2])
            actual=list(restart(path,steps=None,pressure=True));self.assertEqual(len(actual),len(frames)-2)
            for a,b in zip(actual,frames[2:]):
                for name in ('positions','velocities','forces'):np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
                self.assertEqual(a.potential_energy,b.potential_energy)
                self.assertEqual(a.extended_energy,b.extended_energy)


if __name__=='__main__':
    import unittest
    unittest.main()

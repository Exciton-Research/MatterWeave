"""Conservative minimization in fixed coordinate subspaces."""

from dataclasses import replace
from decimal import Decimal,localcontext
from fractions import Fraction
from itertools import product
import json
from math import dist,hypot,ulp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from matterweave import (State,Cell,ParticleSprings,ForceOverride,AverageForce,ForceProjection,
    UniformField,CundallDamping,ViscousDrag,BlockRegion,Rattle,LennardJones,
    MinimizationSettings,minimize,evaluate)
from matterweave.native import potential_spec
from tests.test_intrinsic_torque import fixture,shaped


SETTINGS=MinimizationSettings(ftol=1e-10,maxiter=2000,maxeval=20000,dmax=.1)
MOVES=((.25,.125,-.125),(-.125,.25,.375),(.5,-.125,.25),(-.25,.375,-.125))


def system(shape='point'):
    reference=fixture() if shape=='point' else shaped(fixture(),shape);start=replace(reference,positions=tuple(tuple(v+d for v,d in zip(row,delta)) for row,delta in zip(reference.positions,MOVES)),step=7,removed_dof=1);spring=ParticleSprings.from_state(reference,stiffness=1.5)
    return reference,start,spring


def target(reference,start,projection):
    with localcontext() as context:
        context.prec=100;D=Decimal;chosen=set(start.ids if projection.particles is None else projection.particles);indices=tuple(i for i,pid in enumerate(start.ids) if pid in chosen);moves=tuple(tuple(D(x)-D(r) for x,r in zip(row,old)) for row,old in zip(start.positions,reference.positions));answer=[]
        for i,pid in enumerate(start.ids):
            if pid not in chosen:answer.append(reference.positions[i]);continue
            if isinstance(projection,ForceOverride):correction=tuple(D(0) if field==0. else -d for field,d in zip(projection.force,moves[i]))
            elif isinstance(projection,AverageForce):correction=tuple(-sum(moves[j][k] for j in indices)/len(indices) if field is not None else -moves[i][k] for k,field in enumerate(projection.force))
            else:
                direction=tuple(map(D,projection.direction));ratio=sum(a*b for a,b in zip(moves[i],direction))/sum(d*d for d in direction);along=tuple(ratio*d for d in direction);correction=tuple(-a if projection.mode=='line' else a-d for a,d in zip(along,moves[i]))
            answer.append(tuple(float(D(x)+change) for x,change in zip(start.positions[i],correction)))
        return tuple(answer)


class ProjectedMinimizationPhysics(TestCase):
    def test_frozen_coordinate_masks_all_shapes_and_exact_frozen_values(self):
        for shape in ('point','sphere','body','mixed'):
            reference,start,spring=system(shape);p=ForceOverride((0.,None,0.),particles=(1,3));result=minimize(start,(spring,p),SETTINGS);self.assertTrue(result.converged);self.assertLessEqual(result.force_norm,SETTINGS.ftol);expected=target(reference,start,p)
            for i,(row,other) in enumerate(zip(result.state.positions,expected)):
                for k,(actual,value) in enumerate(zip(row,other)):
                    self.assertAlmostEqual(actual,value,delta=2e-10)
                    if i in (1,3) and k in (0,2):self.assertEqual(actual,start.positions[i][k])
            self.assertEqual(replace(result.state,positions=start.positions),start)

    def test_line_and_plane_targets_agree_with_100_digit_restricted_quadratics(self):
        reference,start,spring=system()
        for mode,direction,ids in product(('line','plane'),((1.,0.,0.),(1.,2.,-3.)),(None,(0,2))):
            p=ForceProjection(direction,mode,particles=ids);result=minimize(start,(spring,p),SETTINGS);self.assertTrue(result.converged);self.assertLessEqual(result.force_norm,SETTINGS.ftol);expected=target(reference,start,p)
            for row,other in zip(result.state.positions,expected):
                for actual,value in zip(row,other):self.assertAlmostEqual(actual,value,delta=2e-10)

    def test_group_translation_preserves_relative_coordinates_and_ignores_masses(self):
        reference,start,spring=system();p=AverageForce((0.,None,0.),particles=(0,2));result=minimize(start,(spring,p),SETTINGS);self.assertTrue(result.converged);expected=target(reference,start,p)
        for row,other in zip(result.state.positions,expected):
            for actual,value in zip(row,other):self.assertAlmostEqual(actual,value,delta=2e-10)
        for k in (0,2):self.assertAlmostEqual(result.state.positions[2][k]-result.state.positions[0][k],start.positions[2][k]-start.positions[0][k],delta=3e-14)
        alternate=minimize(replace(start,masses=(4.,3.,2.,1.)),(spring,p),SETTINGS);self.assertEqual(alternate.state.positions,result.state.positions)

    def test_group_projection_with_unequal_spring_constants_has_weighted_elastic_target(self):
        reference,start,_=system();a=ParticleSprings.from_state(reference,stiffness=.5,particles=(0,1));b=ParticleSprings.from_state(reference,stiffness=2.,particles=(2,3));p=AverageForce((0.,None,None),particles=(0,2));result=minimize(start,(a,b,p),SETTINGS);self.assertTrue(result.converged)
        with localcontext() as context:
            context.prec=100;D=Decimal;shift=-(D('.5')*(D(start.positions[0][0])-D(reference.positions[0][0]))+D(2)*(D(start.positions[2][0])-D(reference.positions[2][0])))/D('2.5')
            expected=tuple(float(D(start.positions[i][0])+shift) for i in (0,2))
        for i,x in zip((0,2),expected):self.assertAlmostEqual(result.state.positions[i][0],x,delta=2e-10)
        self.assertAlmostEqual(result.state.positions[2][0]-result.state.positions[0][0],start.positions[2][0]-start.positions[0][0],delta=3e-14)

    def test_unwrapped_plane_with_reaction_energy_reaches_strict_force_tolerance(self):
        reference=fixture();reference=replace(reference,cell=Cell((8.,)*3),positions=tuple((x+8*i,y-8*i,z+16*i) for i,(x,y,z) in enumerate(reference.positions)));start=replace(reference,positions=tuple(tuple(x+d for x,d in zip(row,move)) for row,move in zip(reference.positions,MOVES)),step=7);spring=ParticleSprings.from_state(reference,stiffness=5.);p=ForceProjection((-.2,.3,.4),'plane');result=minimize(start,(spring,p),SETTINGS);self.assertTrue(result.converged);self.assertLessEqual(result.force_norm,SETTINGS.ftol);self.assertLess(result.iterations,100);expected=target(reference,start,p)
        for row,other in zip(result.state.positions,expected):
            for actual,value in zip(row,other):self.assertAlmostEqual(actual,value,delta=2e-10)
        self.assertGreater(result.evaluation.energy,.5)

    def test_convergence_is_restricted_force_and_retains_reaction_energy(self):
        reference,start,spring=system();p=ForceOverride((0.,)*3);result=minimize(start,(spring,p),SETTINGS);self.assertIs(result.state,start);self.assertTrue(result.converged);self.assertEqual(result.iterations,0);self.assertEqual(result.force_norm,0.);self.assertGreater(result.evaluation.energy,0.);self.assertTrue(any(any(row) for row in evaluate(start,(spring,)).forces));self.assertEqual(result.evaluation.energy,evaluate(start,(spring,)).energy)
        for options in (dict(maxiter=0),dict(maxeval=1)):
            limited=minimize(start,(spring,ForceProjection((1.,2.,-3.))),MinimizationSettings(ftol=0.,**options));self.assertFalse(limited.converged);self.assertIs(limited.state,start)

    def test_nonlinear_lj_pair_relaxes_with_one_owner_exactly_fixed(self):
        s=State((0,1),(1.,2.),((2.,2.,2.),(2.9,2.1,2.)),((.1,.2,.3),)*2);p=ForceOverride((0.,)*3,particles=(0,));result=minimize(s,(LennardJones(),p),MinimizationSettings(ftol=1e-9));self.assertTrue(result.converged);self.assertEqual(result.state.positions[0],s.positions[0]);self.assertAlmostEqual(dist(*result.state.positions),2**(1/6),delta=1e-10);self.assertEqual(result.state.velocities,s.velocities)

    def test_nonconstant_nonfinal_multiple_and_distance_constrained_cases_reject(self):
        reference,start,spring=system();bad=(ForceOverride((.1,None,None)),ForceOverride(('0*s',None,None)),ForceOverride((0.,)*3,region=BlockRegion((-1.,8.,-1.,8.,-1.,8.))),AverageForce((.1,None,None)),AverageForce(('0*s',None,None)),CundallDamping(.1,.1))
        for p in bad:
            with self.assertRaises(ValueError):minimize(start,(spring,p),SETTINGS)
        for terms in ((spring,ForceOverride((0.,)*3),UniformField(force=(0.,)*3)),(spring,ForceProjection((1.,0.,0.)),AverageForce((0.,)*3)),(spring,ViscousDrag(.1),ForceProjection((1.,0.,0.)))):
            with self.assertRaises(ValueError):minimize(start,terms,SETTINGS)
        with self.assertRaises(ValueError):minimize(start,(spring,ForceProjection((1.,0.,0.))),SETTINGS,constraints=Rattle(((0,1,1.),)))

    def test_json_minimization_accepts_only_supported_static_final_projections(self):
        from matterweave.runfile import read_run
        reference,start,spring=system()
        for p in (ForceOverride((0.,None,0.)),AverageForce((0.,None,0.)),ForceProjection((1.,2.,-3.),'plane')):
            with TemporaryDirectory() as tmp:
                path=Path(tmp)/'run.json';data=dict(version=1,positions=start.positions,velocities=start.velocities,masses=start.masses,box=start.cell.lengths,potentials=[potential_spec(spring),potential_spec(p)],minimize=dict(ftol=1e-9));path.write_text(json.dumps(data));run=read_run(path);result=minimize(run.state,run.potentials,run.minimize);self.assertTrue(result.converged);data['potentials'].append(potential_spec(UniformField(force=(0.,)*3)));path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):read_run(path)

    def test_coordinate_work_products_preserve_finite_energy_and_projection(self):
        positions=((1e308,0.,0.),)*5;reference=State(tuple(range(5)),(1.,)*5,positions,((0.,)*3,)*5);start=replace(reference,positions=tuple((x+ulp(x),y,z) for x,y,z in positions));spring=ParticleSprings.from_state(reference,stiffness=1e-277);result=minimize(start,(spring,ForceOverride((0.,)*3)),SETTINGS);self.assertTrue(result.converged);self.assertGreater(result.evaluation.energy,0.);self.assertEqual(result.force_norm,0.)
        state=State((0,),(1.,),((0.,)*3,),((0.,)*3,));result=minimize(state,(UniformField(force=(1.7e308,)*3),ForceProjection((.5,-1.,-1.))),MinimizationSettings(ftol=0.,maxiter=1,maxeval=2));self.assertEqual(result.iterations,1);self.assertEqual(result.reason,'iteration limit');self.assertLess(result.evaluation.energy,0.);self.assertNotEqual(result.state.positions,state.positions)

    def test_unrepresentable_numeric_inputs_raise_value_error_and_tiny_direction_is_zero(self):
        huge=10**1000
        for constructor in (lambda:ForceOverride((huge,0.,0.)),lambda:AverageForce((huge,0.,0.)),lambda:ForceProjection((huge,0.,0.)),lambda:CundallDamping(huge,0.),lambda:MinimizationSettings(ftol=huge),lambda:ForceProjection((Fraction(1,10**1000),0.,0.))):
            with self.assertRaises(ValueError):constructor()

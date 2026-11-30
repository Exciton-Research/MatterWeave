"""Assignments, NULL components, spatial fields and immutable state."""

from dataclasses import fields,replace
from decimal import Decimal,localcontext
from itertools import repeat
from unittest import TestCase

from matterweave import State,set_velocities,assign_velocities,ramp_velocities
from tests.test_mofff import system


def closed_ramp(position,low,high,first,last):
    with localcontext() as ctx:
        ctx.prec=100;D=Decimal;t=max(D(0),min(D(1),(D(position)-D(first))/(D(last)-D(first))));return float((1-t)*D(low)+t*D(high))


class VelocityAssignmentPhysics(TestCase):
    def test_null_add_and_selection_preserve_all_other_fields(self):
        s=system();result=set_velocities(s,(None,.25,-.5),ids=iter((0,2)),add=True)
        for i,row in enumerate(s.velocities):self.assertEqual(result.velocities[i],(row[0],row[1]+.25,row[2]-.5) if i in (0,2) else row)
        for field in fields(s):
            if field.name!='velocities':self.assertEqual(getattr(result,field.name),getattr(s,field.name))
        self.assertEqual(set_velocities(s,(None,)*3),s);self.assertIs(set_velocities(s,(1.,2.,3.),ids=()),s)

    def test_lattice_constants_and_physical_fields(self):
        s=system();row=(.5,None,-.25);self.assertEqual(set_velocities(s,row,lattice=(2.,3.,4.)),set_velocities(s,(1.,None,-1.)))
        rows=tuple((i+.5,None,-i) for i in range(4));result=assign_velocities(s,(iter(row) for row in rows),ids=(0,3))
        self.assertEqual(result.velocities[0],(.5,s.velocities[0][1],0.));self.assertEqual(result.velocities[3],(3.5,s.velocities[3][1],-3.));self.assertEqual(result.velocities[1],s.velocities[1])

    def test_snapshot_fields_read_old_velocities_once(self):
        s=system();rows=tuple((v[1],v[2],v[0]) for v in s.velocities);out=assign_velocities(s,rows)
        self.assertEqual(out.velocities,rows);self.assertEqual(assign_velocities(s,rows,add=True).velocities,tuple(tuple(a+b for a,b in zip(old,new)) for old,new in zip(s.velocities,rows)))

    def test_closed_ramps_reversed_bounds_and_wrapping(self):
        s=State(range(5),(1.,)*5,tuple((0.,y,0.) for y in (-1.,0.,1.,2.,3.)),((1.,2.,3.),)*5)
        for bounds in ((-2.,4.),(4.,-2.)):
            for coordinates in ((0.,2.),(2.,0.)):
                out=ramp_velocities(s,'x',bounds,'y',coordinates,ids=iter(s.ids));expected=tuple(closed_ramp(row[1],*bounds,*coordinates) for row in s.positions);self.assertEqual(tuple(row[0] for row in out.velocities),expected);self.assertTrue(all(row[1:]==(2.,3.) for row in out.velocities))
        s=system();a=ramp_velocities(s,'y',(-.5,.25),'x',(0.,4.),lattice=(2.,3.,4.));b=ramp_velocities(s,'y',(-1.5,.75),'x',(0.,8.));self.assertEqual(a,b)
        moved=replace(s,positions=tuple(tuple(a+b for a,b in zip(row,s.cell.cartesian((1,0,0)))) for row in s.positions));self.assertNotEqual(ramp_velocities(moved,'y',(0.,1.),'x',(0.,4.)).velocities,ramp_velocities(moved,'y',(0.,1.),'x',(0.,4.),wrapped=False).velocities)

    def test_extreme_ramp_and_addition(self):
        s=State((0,),(1.,),((0.,0.,0.),),((1e308,0.,0.),));self.assertEqual(set_velocities(s,(-1e308,None,None),add=True).velocities,((0.,0.,0.),));self.assertEqual(ramp_velocities(s,'y',(-1e308,1e308),'x',(-1.,1.)).velocities[0][1],0.)
        with self.assertRaises(ValueError):set_velocities(s,(1e308,None,None),add=True)

    def test_planar_validation_and_limits(self):
        s=system();out=set_velocities(s,(1.,None,None),dimension=2);self.assertEqual(tuple(v[2] for v in out.velocities),tuple(v[2] for v in s.velocities));self.assertTrue(all(v[2]==0. for v in set_velocities(s,(None,None,0.),dimension=2).velocities))
        for function,args,options in ((set_velocities,((1.,2.,3.),),dict(dimension=2)),(assign_velocities,(((0.,0.,1.),)*4,),dict(dimension=2)),(assign_velocities,((),),{}),(set_velocities,((0.,)*3,),dict(max_atoms=1)),(set_velocities,((0.,)*3,),dict(ids=(999,))),(set_velocities,((0.,)*3,),dict(lattice=(1.,0.,1.))),(set_velocities,((0.,)*3,),dict(add=1)),(set_velocities,((float('nan'),None,None),),{}),(ramp_velocities,('z',(0.,1.),'x',(0.,1.)),dict(dimension=2)),(ramp_velocities,('x',(0.,1.),'x',(1.,1.)),{})):
            with self.assertRaises(ValueError):function(s,*args,**options)
        with self.assertRaises(ValueError):assign_velocities(s,repeat((0.,)*3))

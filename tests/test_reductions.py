"""Independent particle/local reductions, region intersections and extremum owners."""

from dataclasses import replace
from fractions import Fraction
from itertools import repeat
from math import isclose,ulp
from unittest import TestCase,skipUnless

from matterweave import (State,Cell,BlockRegion,SphereRegion,MovingRegion,
    reduce_values,particle_reduce)
from tests.test_velocity_initialization import permuted

try:
    import numpy as np
except ImportError:
    np=None


MODES=('sum','min','minabs','max','maxabs','ave','sumsq','avesq','sumabs','aveabs')


def literal(values,mode):
    rows=tuple(map(Fraction,values))
    if mode in ('min','max'):return float((min if mode=='min' else max)(rows))
    if mode in ('minabs','maxabs'):return float((min if mode=='minabs' else max)(map(abs,rows)))
    if mode in ('sumsq','avesq'):rows=tuple(v*v for v in rows)
    if mode in ('sumabs','aveabs'):rows=tuple(map(abs,rows))
    return float(sum(rows,Fraction(0))/(len(rows) if mode in ('ave','aveabs','avesq') else 1))


class ReductionPhysics(TestCase):
    def test_exact_binary_fraction_all_modes_and_columns(self):
        rows=((.1,-.3,4.),(-.2,.4,2.),(.3,-.5,1.),(-.4,.6,3.))
        for mode in MODES:
            result=reduce_values(rows,mode=mode);self.assertEqual(result.count,4);self.assertEqual(result.columns,3)
            for k,value in enumerate(result.values):
                expected=literal(tuple(row[k] for row in rows),mode);self.assertAlmostEqual(value,expected,delta=ulp(expected))
            scalar=reduce_values(tuple(row[0] for row in rows),mode=mode);self.assertEqual(scalar.values,result.row[0]);self.assertTrue(scalar.scalar)

    def test_empty_additive_and_undefined_reductions(self):
        for mode in MODES:
            expected=0. if mode in ('sum','sumsq','sumabs') else None;self.assertEqual(reduce_values((),mode=mode).values,expected);r=reduce_values((),mode=mode,columns=3);self.assertEqual(r.row,(expected,)*3);self.assertEqual(r.indices,(None,)*3)
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,));self.assertEqual(particle_reduce(s,(1.,),ids=(),mode='ave').values,None)

    def test_absolute_extrema_large_values_and_stable_owner_ties(self):
        s=State((91,-4,7),(1.,)*3,((0.,)*3,)*3,((0.,)*3,)*3);values=(1e200,-1e200,2e200);self.assertEqual(particle_reduce(s,values,mode='minabs').values,1e200);self.assertEqual(particle_reduce(s,values,mode='minabs').owners,(-4,));self.assertEqual(particle_reduce(s,values,mode='max').owners,(7,));self.assertEqual(particle_reduce(s,values,mode='min').values,-1e200)
        order=(2,0,1);other=particle_reduce(permuted(s,order),tuple(values[i] for i in order),mode='minabs');self.assertEqual(other.owners,(-4,));self.assertEqual(other.indices,(2,))

    def test_replacement_uses_original_target_at_criterion_owner(self):
        rows=((10.,20.,.5),(11.,21.,.9),(12.,22.,.7));result=reduce_values(rows,mode='max',replace=((1,3),(2,3)));self.assertEqual(result.values,(11.,21.,.9));self.assertEqual(result.indices,(1,1,1));s=State((10,-2,7),(1.,)*3,((0.,)*3,)*3,((0.,)*3,)*3);r=particle_reduce(s,rows,mode='min',replace=((1,3),(2,3)));self.assertEqual(r.owners,(10,10,10));self.assertEqual(r.values,(10.,20.,.5))
        tied=((10.,20.,.9),(11.,21.,.9),(12.,22.,.7));self.assertEqual(particle_reduce(s,tied,mode='max',replace=((1,3),(2,3))).values,(11.,21.,.9))

    def test_group_region_primary_unwrapped_and_moving_step(self):
        s=State(range(4),(1.,)*4,((1.,1.,1.),(3.,1.,1.),(9.,1.,1.),(5.,1.,1.)),((0.,)*3,)*4,Cell((8.,)*3));region=BlockRegion((0.,2.,0.,2.,0.,2.));self.assertEqual(particle_reduce(s,(1.,2.,3.,4.),region=region).ids,(0,2));self.assertEqual(particle_reduce(s,(1.,2.,3.,4.),region=region,wrapped=False).ids,(0,));self.assertEqual(particle_reduce(s,(1.,2.,3.,4.),region=region,ids=(1,2)).values,3.)
        moving=MovingRegion(region,displacement=('s',0.,0.));self.assertEqual(particle_reduce(replace(s,step=2),(1.,2.,3.,4.),region=moving).ids,(1,))

    def test_signed_sum_mean_and_square_range(self):
        values=(1e308,1e308,-1e308);self.assertEqual(reduce_values(values).values,1e308);self.assertTrue(isclose(reduce_values((1e308,)*4,mode='ave').values,1e308,rel_tol=0.));self.assertAlmostEqual(reduce_values((2e154,0.,0.,0.),mode='avesq').values/1e308,1.,delta=2e-16)
        tiny=2.**-537;self.assertEqual(reduce_values((tiny,tiny),mode='avesq').values,2.**-1074)
        cancellation=(2.7972820058086185,-2.924962662463024,1.4382162694488994,.2901435598883464,-2.596767287826849,-.3354204962727141,1.1582393490423186);self.assertAlmostEqual(reduce_values(cancellation,mode='ave').values,literal(cancellation,'ave'),delta=ulp(literal(cancellation,'ave')))
        with self.assertRaises(ValueError):reduce_values((2e154,),mode='sumsq')

    def test_invalid_shape_modes_limits_and_replacements(self):
        for values,options in ((repeat(1.),dict(max_rows=2)),((1.,float('nan')),{}),((1+2j,),{}),(((1.,2.),(1.,)),{}),((1.,),dict(mode='bad')),((1.,),dict(max_rows=0)),((1.,),dict(columns=2)),(((1.,2.),),dict(max_columns=1)),(((1.,2.),),dict(mode='ave',replace=((1,2),))),(((1.,2.),),dict(mode='max',replace=((1,1),))),(((1.,2.),),dict(mode='max',replace=((1,3),))),(((1.,2.),),dict(mode='max',replace=((1,2),(2,1)))),(((1.,2.),),dict(mode='max',replace=(repeat(1),)))):
            with self.assertRaises(ValueError):reduce_values(values,**options)
        s=State((0,),(1.,),((0.,)*3,),((0.,)*3,))
        for values,options in (((),{}),((1.,2.),{}),((1.,),dict(ids=(99,))),((1.,),dict(wrapped=1))):
            with self.assertRaises(ValueError):particle_reduce(s,values,**options)


@skipUnless(np is not None,'requires arrays extra')
class ReductionContinuation(TestCase):
    def test_same_reductions_after_changing_cell_restart(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from matterweave import NMPair,IsotropicNPT
        from matterweave.array_md import periodic_md
        from matterweave.checkpoint import save_checkpoint,restart
        from tests.test_mofff import system
        s=replace(system(),cell=Cell((8.,9.,10.)));frames=list(periodic_md(s.positions,s.velocities,s.cell,masses=s.masses,types=s.types,potentials=(NMPair(epsilon=.03),),dt=.0001,steps=6,pressure=True,npt=IsotropicNPT(.1,.001,.3,1.)))
        def observe(frame):
            current=replace(s,positions=frame.positions,velocities=frame.velocities,cell=frame.settings.cell or Cell(frame.settings.box));return tuple(particle_reduce(current,current.velocities,mode=mode,region=SphereRegion((2.,2.,2.),4.)) for mode in MODES)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'saved.npz';save_checkpoint(path,frames[3]);self.assertEqual([observe(frame) for frame in restart(path,steps=3,pressure=True)],[observe(frame) for frame in frames[3:]])

"""Chunk numeric reductions, undefined statistics and per-owner spreading."""

from itertools import repeat
from math import fsum
from unittest import TestCase

from matterweave import chunk_reduce,spread_chunk_values
from tests.test_chunk_kinetics import fixture
from tests.test_velocity_initialization import permuted


class ChunkValuePhysics(TestCase):
    def test_closed_scalar_reductions_and_empty_values(self):
        s=fixture();labels=(1,1,2,2,0);values=(1.,3.,-2.,4.,999.)
        for mode,expected in (('sum',(4.,2.,0.)),('min',(1.,-2.,None)),('max',(3.,4.,None)),('mean',(2.,1.,None))):
            result=chunk_reduce(s,labels,values,mode=mode,chunks=(1,2,3));self.assertEqual(result.values,expected);self.assertEqual(result.counts,(2,2,0));self.assertTrue(result.scalar);self.assertEqual(result.to_mapping(),dict(zip((1,2,3),expected)))
        self.assertEqual(chunk_reduce(s,(0,)*5,values).rows,())

    def test_vector_fields_boolean_counts_and_owner_selection(self):
        s=fixture();labels=(1,1,2,2,0);values=tuple((float(i),-float(i),float(i*i)) for i in range(5));result=chunk_reduce(s,labels,values,ids=iter((0,2)));self.assertEqual(result.rows,((0.,0.,0.),(2.,-2.,4.)));self.assertFalse(result.scalar);self.assertEqual(result.columns,3);self.assertEqual(result.counts,(1,1));self.assertEqual(chunk_reduce(s,labels,(True,False,True,False,True)).values,(1.,1.))
        undefined=chunk_reduce(s,labels,values,mode='min',ids=());self.assertEqual(spread_chunk_values(s,labels,undefined),((0.,)*3,)*5);self.assertEqual(spread_chunk_values(s,labels,undefined.to_mapping()),((0.,)*3,)*5)

    def test_mapping_spread_missing_labels_partial_components_and_defaults(self):
        s=fixture();labels=(1,1,2,2,0);self.assertEqual(spread_chunk_values(s,labels,{1:7.,2**100:20.},default=-1.),(7.,7.,-1.,-1.,-1.));self.assertEqual(spread_chunk_values(s,labels,{1:7.},ids=(0,2)),(7.,0.,0.,0.,0.));mapping={1:(1.,None,3.),2:None};self.assertEqual(spread_chunk_values(s,labels,mapping,default=(9.,8.,7.)),((1.,8.,3.),(1.,8.,3.),(9.,8.,7.),(9.,8.,7.),(9.,8.,7.)))

    def test_mean_spreading_preserves_selected_sum(self):
        s=fixture();labels=(1,1,2,2,0);values=(.1,.3,-.2,.4,999.);ids=(0,2,3);result=chunk_reduce(s,labels,values,mode='mean',ids=ids);spread=spread_chunk_values(s,labels,result,ids=ids);self.assertAlmostEqual(fsum(spread),fsum(values[i] for i in ids),delta=6e-17);self.assertEqual(spread[1],0.);self.assertEqual(spread[4],0.)

    def test_extreme_sums_means_and_minmax_have_no_fixed_sentinel(self):
        s=fixture();labels=(1,1,1,1,0);self.assertEqual(chunk_reduce(s,labels,(1e308,1e308,-1e308,0.,0.)).values,(1e308,));self.assertEqual(chunk_reduce(s,(1,1,0,0,0),(1e308,1e308,0.,0.,0.),mode='mean').values,(1e308,));self.assertEqual(chunk_reduce(s,(1,1,0,0,0),(1e100,2e100,0.,0.,0.),mode='min').values,(1e100,));self.assertEqual(chunk_reduce(s,(1,1,0,0,0),(-1e100,-2e100,0.,0.,0.),mode='max').values,(-1e100,));tiny=float.fromhex('0x0.0000000000001p-1022');self.assertEqual(chunk_reduce(s,(1,1,0,0,0),(3*tiny,7*tiny,0.,0.,0.),mode='mean').values,(5*tiny,))
        with self.assertRaises(ValueError):chunk_reduce(s,(1,1,0,0,0),(1e308,1e308,0.,0.,0.))

    def test_permutation_validation_and_bounded_iterators(self):
        s=fixture();labels=(1,1,2,2,0);values=(.1,.3,-.2,.4,999.);order=(2,0,4,1,3);other=permuted(s,order);self.assertEqual(chunk_reduce(other,tuple(labels[i] for i in order),tuple(values[i] for i in order)),chunk_reduce(s,labels,values))
        for data,options in (((),{}),(repeat(1.),{}),((1.,(2.,),3.,4.,5.),{}),((float('nan'),)*5,{}),((1+2j,)*5,{}),((repeat(1.),)*5,dict(max_columns=2)),(values,dict(mode='median'))):
            with self.assertRaises(ValueError):chunk_reduce(s,labels,data,**options)
        for mapping,options in (({0:1.},{}),({1:(1.,2.),2:1.},{}),({1:float('inf')},{}),({1:1.,2:2.,3:3.},dict(max_chunks=2)),({1:(1.,2.)},dict(default=(1.,2.,3.)))):
            with self.assertRaises(ValueError):spread_chunk_values(s,labels,mapping,**options)

#!/usr/bin/env python3
"""Analytic FCC shells, reciprocal deformation and density-wave cancellation."""
from types import SimpleNamespace
from unittest import TestCase
import numpy as np
from matterweave import Cell
from benchmarks.copper_structure import measure, summarize


def crystal(side=2, lattice=3.615):
    basis=((0,0,0),(.5,.5,0),(.5,0,.5),(0,.5,.5))
    x=lattice*np.array([(i+a,j+b,k+c) for i in range(side) for j in range(side) for k in range(side) for a,b,c in basis])
    return x,Cell((side*lattice,)*3)


class Structure(TestCase):
    def test_ideal_fcc_has_twelve_neighbors_and_unit_allowed_bragg_peaks(self):
        x,cell=crystal()
        r=measure(x,cell,2)
        self.assertEqual((r['mean_coordination'],r['minimum_coordination'],r['maximum_coordination']),(12.,12,12))
        self.assertEqual(r['fraction_coordination_12'],1.)
        np.testing.assert_allclose([r[k] for k in ('bragg_200','bragg_020','bragg_002')],1.,atol=2e-15)
        deformation=np.eye(3);deformation[0,1]=.005
        tilted=Cell(cell.lengths,(.005*cell.lengths[1],0.,0.))
        result=measure(x@deformation.T+tilted.cartesian((2,-3,1)),tilted,2)
        self.assertEqual(result['fraction_coordination_12'],1.)
        np.testing.assert_allclose([result[k] for k in ('bragg_200','bragg_020','bragg_002')],1.,atol=2e-14)

    def test_quarter_lattice_shift_of_half_the_crystal_cancels_the_200_density_wave(self):
        x,cell=crystal();x[:len(x)//2,0]+=3.615/4
        result=measure(x,cell,2)
        self.assertLess(result['bragg_200'],1e-27)
        self.assertAlmostEqual(result['bragg_020'],1.)
        self.assertAlmostEqual(result['bragg_002'],1.)

    def test_primary_time_window_and_unsupported_geometry(self):
        x,cell=crystal()
        frames=[SimpleNamespace(step=step,positions=x,cell=cell) for step in (0,100,200)]
        result=summarize(frames,2,.002,.2,.4)
        self.assertEqual(result['selected_frames'],1)
        self.assertEqual(result['frames'],3)
        self.assertEqual(result['primary']['fraction_coordination_12']['mean'],1.)
        for bad in (Cell(cell.lengths,periodic=(True,True,False)),Cell((3.,)*3)):
            with self.assertRaises(ValueError):measure(x,bad,2)

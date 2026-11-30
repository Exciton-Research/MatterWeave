"""Periodic geometry retains its shape under extreme changes of length units."""

from itertools import product
from math import hypot
from unittest import TestCase

from matterweave import Cell


class ExtremeCells(TestCase):
    def test_reciprocal_face_heights_and_closest_vectors(self):
        for periodic in product((False,True),repeat=3):
            cell=Cell((3.,4.,5.),(1.3,-.7,1.8),periodic)
            for delta in ((1.7,2.1,2.8),(9.2,-14.1,22.3),(-3.1,4.7,-5.9)):
                expected=cell.minimum_image(delta)
                candidates=[tuple(v-w for v,w in zip(delta,cell.cartesian(shift))) for shift in product(*(range(-8,9) if flag else (0,) for flag in periodic))];best=min(candidates,key=lambda v:hypot(*v));self.assertAlmostEqual(hypot(*expected),hypot(*best),delta=1e-14)
                for scale in (1e-200,1e-160,1e200):
                    scaled=Cell(tuple(v*scale for v in cell.lengths),tuple(v*scale for v in cell.tilts),periodic);actual=scaled.minimum_image(tuple(v*scale for v in delta))
                    for a,b in zip(actual,expected):self.assertAlmostEqual(a/scale,b,delta=2e-14)
                    for a,b in zip(scaled.face_heights,cell.face_heights):self.assertAlmostEqual(a/scale,b,delta=2e-15)

"""Exact SU(2) identities and independent low-order bispectrum polynomials."""

from itertools import product
from math import cos,hypot,sin,sqrt
from unittest import TestCase

from matterweave.differentiation import Scalar,reverse,value
from matterweave.snap_math import matrix_layers,clebsch,indices,contract


def quaternion(vector,theta):
    length=hypot(*vector);x,y,z=(v/length for v in vector);s=sin(theta)
    return (cos(theta),-s*z),(s*y,-s*x)


class SNAPKernel(TestCase):
    def test_unitary_layers_identity_and_inversion(self):
        for theta,axis in product((0.,.2,1.3,2.9),((1.,0.,0.),(0.,1.,0.),(.3,-.2,.7))):
            layers=matrix_layers(*quaternion(axis,theta),8)
            for j,layer in enumerate(layers):
                dim=j+1;u=[complex(*z) for z in layer]
                for first,second in product(range(dim),repeat=2):
                    inner=sum(u[first*dim+ma].conjugate()*u[second*dim+ma] for ma in range(dim));self.assertAlmostEqual(abs(inner-(first==second)),0.,delta=3e-15)
                if not theta:self.assertEqual(u,[complex(ma==mb) for mb in range(dim) for ma in range(dim)])

    def test_clebsch_orthonormality_and_known_half_spin_couplings(self):
        self.assertEqual(clebsch(0,0,0,0,0),1.);self.assertAlmostEqual(clebsch(1,1,0,0,1),-1/sqrt(2),delta=2e-16);self.assertAlmostEqual(clebsch(1,1,0,1,0),1/sqrt(2),delta=2e-16)
        for j1,j2 in product(range(5),repeat=2):
            for j in range(abs(j1-j2),j1+j2+1,2):
                for m in range(j+1):
                    total=sum(clebsch(j1,j2,j,a,b)**2 for a,b in product(range(j1+1),range(j2+1)) if 2*a-j1+2*b-j2==2*m-j);self.assertAlmostEqual(total,1.,delta=4e-16)
        self.assertEqual(indices(2),((0,0,0),(1,0,1),(1,1,2),(2,0,2),(2,2,2)))

    def test_self_baselines_uniform_density_and_small_tail_remainders(self):
        for amount,subtract,normalize in product((0.,.2,-.3,1e-200),(False,True),(False,True)):
            layers=matrix_layers((1.,0.),(0.,0.),4);fields=tuple(tuple((a*amount,b*amount) for a,b in row) for row in layers)
            polynomial=3*amount+3*amount**2+amount**3
            if not subtract:polynomial+=1
            for j1,j2,j in indices(4):
                actual=contract(fields[j1],fields[j2],fields[j],j1,j2,j,subtract_self=subtract,normalize=normalize);expected=polynomial*(1 if normalize else j+1)
                self.assertAlmostEqual(actual,expected,delta=3e-15*max(1.,abs(expected)))
                if amount==1e-200 and subtract:self.assertAlmostEqual(actual/expected,1.,delta=2e-15)

    def test_complete_reverse_derivatives_of_trilinear_invariants(self):
        layers=matrix_layers(*quaternion((.3,-.2,.7),.7),3);amount=.2;h=1e-6
        for j1,j2,j in indices(3):
            tape=[];variable=Scalar(amount,tape);fields=tuple(tuple((a*variable,b*variable) for a,b in row) for row in layers);energy=contract(fields[j1],fields[j2],fields[j],j1,j2,j);reverse(energy)
            def evaluate(q):
                f=tuple(tuple((a*q,b*q) for a,b in row) for row in layers);return value(contract(f[j1],f[j2],f[j],j1,j2,j))
            self.assertAlmostEqual(variable.gradient,(evaluate(amount+h)-evaluate(amount-h))/(2*h),delta=2e-9)

    def test_rotational_invariance_of_complete_neighbor_density(self):
        vectors=((.3,-.2,.7),(-.4,.8,.2),(.6,.2,-.5));angles=(.7,1.2,2.1);weights=(.2,.3,-.1);angle=.37
        def descriptors(rotated):
            layers=[]
            for vector,theta in zip(vectors,angles):
                if rotated:vector=(cos(angle)*vector[0]-sin(angle)*vector[1],sin(angle)*vector[0]+cos(angle)*vector[1],vector[2])
                layers.append(matrix_layers(*quaternion(vector,theta),4))
            fields=tuple(tuple((sum(w*layer[j][index][0] for w,layer in zip(weights,layers)),sum(w*layer[j][index][1] for w,layer in zip(weights,layers))) for index in range((j+1)**2)) for j in range(5))
            return tuple(contract(fields[j1],fields[j2],fields[j],j1,j2,j) for j1,j2,j in indices(4))
        for first,second in zip(descriptors(False),descriptors(True)):self.assertAlmostEqual(first,second,delta=3e-15)

"""Mixture derivatives and portable covalent coefficients without file fixtures."""

from dataclasses import replace
import json
from itertools import product
from unittest import TestCase

from matterweave import (StillingerWeber, StillingerWeberMixture, Tersoff,
                         TersoffMixture, evaluate)
from matterweave.native import potential_from_spec, potential_spec
from tests.test_native import system


def mixture(single, heterogeneous=False):
    spec = potential_spec(single)
    values = tuple(value for key,value in spec.items() if key != 'style')
    rows = []
    for key in product(('A','B'), repeat=3):
        coefficients = list(values)
        if heterogeneous:
            # SW angular strength is symmetric under neighbor exchange.
            # Tersoff's gamma can depend on the ordered element triplet.
            index = 3 if isinstance(single,StillingerWeber) else 1
            coefficients[index] *= 1+.1*key.count('B')
        rows.append((*key,*coefficients,*((0.,) if isinstance(single,StillingerWeber) else ())))
    cls = StillingerWeberMixture if isinstance(single,StillingerWeber) else TersoffMixture
    return cls(rows,[(1,'A'),(2,'B')])


def models():
    return (StillingerWeber(epsilon=1.,sigma=1.,a=2.),
            Tersoff(A=10.,B=5.,lambda1=2.,lambda2=1.,n=1.,beta=.1,c=1.,d=1.,h=-.3,
                    lambda3=.2,R=2.,D=.3))


class Mixtures(TestCase):
    def test_equal_species_reduce_to_single_element(self):
        state = replace(system(),types=[1,2,1,2])
        for single in models():
            expected = evaluate(state,[single],virial=True)
            actual = evaluate(state,[mixture(single)],virial=True)
            self.assertEqual(actual,expected)

    def test_heterogeneous_energy_gradient(self):
        state = replace(system(),types=[1,2,1,2])
        for single in models():
            model = mixture(single,True)
            actual = evaluate(state,[model])
            for i,axis in product(range(4),range(3)):
                energies = []
                for sign in (-1,1):
                    x = [list(row) for row in state.positions]
                    x[i][axis] += sign*1e-6
                    energies.append(evaluate(replace(state,positions=x),[model]).energy)
                self.assertAlmostEqual(actual.forces[i][axis],-(energies[1]-energies[0])/2e-6,delta=2e-6)

    def test_roundtrip_and_incomplete_coefficients(self):
        for single in models():
            original = mixture(single,True)
            self.assertEqual(potential_from_spec(json.loads(json.dumps(potential_spec(original)))),original)
            with self.assertRaisesRegex(ValueError,'every active element triplet'):
                replace(original,records=original.records[:-1])

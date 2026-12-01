#!/usr/bin/env python3
"""Condition fluid MBAR by BAR-derived state constants, restoring all offsets."""

from contextlib import contextmanager
from dataclasses import replace
from math import fsum
from unittest.mock import patch


def conditioned_estimate(reduced,counts,*,solver=None,records=None,**kwargs):
    import numpy as np
    from matterweave import bennett_free_energy
    if solver is None:
        from matterweave.multistate import multistate_free_energy
        solver=multistate_free_energy
    values=np.asarray(reduced,dtype=float);counts=list(counts);starts=np.cumsum([0]+counts)
    sampled=[i for i,count in enumerate(counts) if count];offsets=np.zeros(len(counts))
    for previous,current in zip(sampled,sampled[1:]):
        forward=values[current,starts[previous]:starts[previous+1]]-values[previous,starts[previous]:starts[previous+1]]
        backward=values[previous,starts[current]:starts[current+1]]-values[current,starts[current]:starts[current+1]]
        offsets[current]=offsets[previous]+bennett_free_energy(forward,backward,1.)
    shifted=values-offsets[:,None];estimate=solver(shifted,counts,**kwargs)
    anchor=kwargs.get('reference',0);kt=kwargs.get('temperature',1.)*kwargs.get('boltzmann',1.)
    reduced_free=tuple(fsum((value,float(offsets[i]-offsets[anchor]))) for i,value in enumerate(estimate.reduced_free_energies))
    free=tuple(fsum((value,kt*float(offsets[i]-offsets[anchor]))) for i,value in enumerate(estimate.free_energies))
    if records is not None:records.append(dict(states=len(counts),samples=sum(counts),maximum_absolute_state_constant=float(np.max(abs(offsets))),iterations=estimate.iterations,residual=estimate.residual))
    return replace(estimate,reduced_free_energies=reduced_free,free_energies=free)


@contextmanager
def conditioned_analysis():
    import matterweave
    original=matterweave.multistate_free_energy;records=[]
    def solve(reduced,counts,**kwargs):return conditioned_estimate(reduced,counts,solver=original,records=records,**kwargs)
    with patch.object(matterweave,'multistate_free_energy',solve):yield records

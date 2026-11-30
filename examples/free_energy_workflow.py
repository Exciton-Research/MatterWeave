#!/usr/bin/env python3
"""Exactly enumerable two-configuration model: energies, weighted FEP and TI."""

import argparse
from dataclasses import replace
import json
from math import exp,fsum,log
from pathlib import Path

from matterweave import (Cell,State,SoftCoreLennardJones,energy_perturbation,
    free_energy_difference,thermodynamic_integration)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();temperature=.8;distances=(.9,1.5);first=SoftCoreLennardJones(.2,1.1,.2,cutoff=3.5);last=replace(first,activation=.8);observations=[];weights=[]
    for r in distances:
        state=State((0,1),(1.,1.),((0.,0.,0.),(r,0.,0.)),((0.,)*3,)*2,Cell((8.,)*3));observations.append(energy_perturbation(state,[first],[last],temperature));weights.append(exp(-first.radial(r)[0]/temperature))
    exact=-temperature*log(fsum(exp(-last.radial(r)[0]/temperature) for r in distances)/fsum(weights));fep=free_energy_difference([row.delta_energy for row in observations],temperature,weights=weights)
    def integrate(intervals):
        grid=tuple(first.activation+(last.activation-first.activation)*i/intervals for i in range(intervals+1));derivatives=[]
        for lam in grid:
            pair=replace(first,activation=lam);probabilities=tuple(exp(-pair.radial(r)[0]/temperature) for r in distances);derivatives.append(fsum(w*pair.activation_derivative(r) for w,r in zip(probabilities,distances))/fsum(probabilities))
        return thermodynamic_integration(grid,derivatives)
    coarse=integrate(250);fine=integrate(500)
    if abs(fep-exact)>5e-16 or abs(fine-exact)>abs(coarse-exact)/3.9:raise AssertionError('enumerable model FEP and TI refinement')
    result=dict(model='two discrete configurations; exactly enumerated canonical weights',distances=distances,temperature=temperature,activation=(first.activation,last.activation),delta_energies=[row.delta_energy for row in observations],exact_partition_difference=exact,weighted_fep=fep,ti_250_intervals=coarse,ti_500_intervals=fine,ti_error_reduction=abs((coarse-exact)/(fine-exact)));args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()

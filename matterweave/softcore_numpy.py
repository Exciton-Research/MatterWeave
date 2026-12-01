"""Opt-in float64 Beutler LJ evaluation with the reference range fallback."""

from dataclasses import dataclass
from functools import cached_property

from .core import Evaluation
from .softcore_lj import SoftCoreLennardJones


@dataclass(frozen=True)
class NumpySoftCoreLennardJones(SoftCoreLennardJones):
    """Vectorized uniform LJ in orthogonal periodic cells.

    Radial observations retain reference arithmetic. Cartesian evaluation uses
    float64 reductions, so it need not be bit-identical to the reference model.
    Other geometries, molecular weights and extreme ranges use that reference.
    The distinct registered class preserves the selected kernel in checkpoints.
    """

    @cached_property
    def _numpy_constants(self):
        edge=self.radial(self.cutoff) if self.cutoff_mode!='none' else (0.,0.)
        return float(self._scale),*edge

    def _evaluate(self,state,tally):
        try:import numpy as np
        except ImportError as exc:raise ValueError('NumPy soft-core LJ requires the arrays extra') from exc
        from .softcore_accumulation import _evaluate_softcore
        from .neighbors import _check_box
        def reference():
            return _evaluate_softcore(self,state,tally,error='shifted soft-core force is undefined at overlapping centers')
        if len(state.ids)>self.max_atoms:raise ValueError('soft-core owners exceed max_atoms')
        cell=state.cell
        if (not state.ids or cell is None or not all(cell.periodic) or any(cell.tilts) or
                self.special_bonds is not None or getattr(state,'_sum_periodic_images',False)):
            return reference()
        _check_box(state,self.cutoff)
        positions=np.asarray(state.positions)
        # This bounded domain keeps powers, contractions and reduced lengths
        # normal. Outside it the range-preserving reference is authoritative.
        if (positions.dtype!=np.dtype('float64') or
                not 1e-6<=self.sigma<=1e6 or not 1e-6<=self.cutoff<=1e6 or
                not 1e-6<=self.cutoff/self.sigma<=1e6 or
                not (self.epsilon==0 or 1e-12<=self.epsilon<=1e12) or
                not (self.activation==0 or self.activation>=1e-6) or
                not 1e-3<=self.exponent<=16 or
                not (self.softness==0 or 1e-6<=self.softness<=1e6) or
                min(cell.lengths)<1e-6 or max(cell.lengths)>1e6 or
                np.max(np.abs(positions))>2**20*min(cell.lengths)):
            return reference()
        from .array_md import _Bins
        box=np.asarray(cell.lengths,dtype=float)
        radius=self.cutoff*(1+64*np.finfo(float).eps)
        bins=_Bins(positions,box,radius)
        forces=np.zeros((len(positions),3));work=np.zeros(6);energy=0.;count=0
        scale,edge,edge_force=self._numpy_constants
        inactive=not self.activation or not self.epsilon
        for start in range(0,len(positions),128):
            owners=np.arange(start,min(start+128,len(positions)))
            row,partner=bins.neighbors(positions,owners,radius,half=True)
            first=owners[row]
            delta=positions[first]-positions[partner]
            delta-=box*np.rint(delta/box)
            squared=np.einsum('ij,ij->i',delta,delta);distance=np.sqrt(squared)
            # Include a shell in the candidate search so rounded squared
            # distances cannot silently select the wrong side of the cutoff.
            if np.any(abs(distance-self.cutoff)<=32*np.finfo(float).eps*self.cutoff):return reference()
            inside=distance<self.cutoff;first=first[inside];partner=partner[inside]
            delta=delta[inside];squared=squared[inside];distance=distance[inside]
            count+=len(first)
            if count>self.max_pairs:raise ValueError('soft-core neighbor list exceeds max_pairs')
            if inactive or not len(first):continue
            ratio=distance/self.sigma
            if np.any((ratio!=0)&((ratio<1e-6)|(ratio>1e6))):return reference()
            q2=squared/(self.sigma*self.sigma);sixth=q2*q2*q2
            denominator=self.softness*(1-self.activation)**2+sixth
            if np.any(denominator==0):return reference()
            inverse=1/denominator
            values=4*self.epsilon*scale*(inverse*inverse-inverse)
            factor=24*self.epsilon*scale*q2*q2/(self.sigma*self.sigma)*(2-denominator)*inverse**3
            if self.cutoff_mode!='none':
                values=values-edge
                if self.cutoff_mode=='force_shift':
                    if np.any(distance==0):return reference()
                    values=values+(distance-self.cutoff)*edge_force
                    factor=factor-edge_force/distance
            components=factor[:,None]*delta
            if not np.isfinite(values).all() or not np.isfinite(components).all():return reference()
            for axis in range(3):
                np.add.at(forces[:,axis],first,components[:,axis])
                np.subtract.at(forces[:,axis],partner,components[:,axis])
            energy+=float(values.sum())
            if tally is not None:
                for index,(a,b) in enumerate(((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))):work[index]+=np.dot(delta[:,a],components[:,b])
        if not np.isfinite(forces).all() or not np.isfinite(energy) or not np.isfinite(work).all():return reference()
        if tally is not None:
            for k,value in enumerate(work):tally[k]+=float(value)
        return Evaluation(energy,tuple(map(tuple,forces.tolist())))

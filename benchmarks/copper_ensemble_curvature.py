#!/usr/bin/env python3
"""Independent simple-shear energy, virial and analytic EAM derivatives.

This analysis helper leaves the force field and dynamics runtime unchanged.
Single-element, fully periodic orthogonal configurations only. The shell
term estimates the distributional derivative of a continuous energy with
an inside-cutoff force jump; it is not a smoothing of the potential.
"""

import numpy as np

from matterweave.array_eam import _ArrayTable
from matterweave.array_md import _Bins


def table_second(table,x):
    """Second derivative of the recorded cubic Hermite interpolation."""
    x=np.asarray(x,dtype=float);maximum=table.h*(len(table.values)-1)
    bounded=np.clip(x,0.,maximum)
    index=np.minimum(len(table.values)-2,np.floor(bounded/table.h).astype(np.intp))
    t=bounded/table.h-index
    value=(2*table.c[index]+6*t*table.d[index])/table.h**2
    return np.where((x<0)|(x>maximum),0.,value)


def cutoff_shell(coefficient,rprime,r,cutoff,width):
    if not np.isfinite(width) or width<=0:raise ValueError('positive finite shell halfwidth required')
    selected=abs(r-cutoff)<width
    return -float(np.sum(coefficient[selected]*rprime[selected]**2,dtype=np.longdouble))/(2*width)


class FrozenShear:
    def __init__(self,model,positions,cell,maximum_increment=.001,maximum_shell=.03):
        if len(model.elements)!=1 or len(model._density)!=1 or any(cell.tilts) or not all(cell.periodic):
            raise ValueError('single-element periodic orthogonal configuration required')
        self.x=np.asarray(positions,dtype=float);self.cell=cell;self.model=model
        if self.x.ndim!=2 or self.x.shape[1]!=3 or not np.isfinite(self.x).all():raise ValueError('finite positions required')
        if not np.isfinite(maximum_increment) or maximum_increment<=0 or not np.isfinite(maximum_shell) or maximum_shell<=0:
            raise ValueError('positive finite sweep bounds required')
        self.maximum_increment=maximum_increment;self.maximum_shell=maximum_shell
        # All pairs that can enter the original cutoff under this affine sweep.
        radius=model.cutoff+max(maximum_shell,2*maximum_increment*model.cutoff)+1e-8
        if radius>=min(cell.lengths)/2:raise ValueError('cutoff sweep must fit inside half the cell')
        a,b=_Bins(self.x,np.asarray(cell.lengths),radius).neighbors(self.x,np.arange(len(self.x)),radius,half=True)
        a,b=np.minimum(a,b),np.maximum(a,b);order=np.lexsort((b,a));self.i,self.j=a[order],b[order]
        self.delta=self.x[self.i]-self.x[self.j]
        lengths=np.asarray(cell.lengths);self.delta-=lengths*np.rint(self.delta/lengths)
        self.embedding=_ArrayTable(model._embedding[0]);self.density=_ArrayTable(model._density[0]);self.pair=_ArrayTable(model._pair[0])

    def evaluate(self,gamma=0.,second=False):
        if not np.isfinite(gamma) or abs(gamma)>self.maximum_increment:raise ValueError('strain outside declared sweep')
        delta=self.delta.copy();delta[:,0]+=gamma*delta[:,1]
        all_r=np.linalg.norm(delta,axis=1);keep=all_r<self.model.cutoff
        i,j=self.i[keep],self.j[keep];d=delta[keep];r=all_r[keep]
        if np.any(r==0):raise ValueError('overlapping particles')
        density,density_prime=self.density.at(r)
        labels=np.concatenate((i,j));n=len(self.x)
        def accumulate(value):return np.bincount(labels,weights=np.tile(value,2),minlength=n)
        rho=accumulate(density);embedding,embedding_prime=self.embedding.at(rho)
        value,derivative=self.pair.at(r);phi=value/r;phi_prime=(derivative-phi)/r
        rprime=d[:,0]*d[:,1]/r
        rho_prime=accumulate(density_prime*rprime)
        pair_terms=np.zeros(len(self.i));pair_terms[keep]=phi
        terms=np.concatenate((embedding,pair_terms))
        first=float(np.sum(embedding_prime*rho_prime,dtype=np.longdouble)+np.sum(phi_prime*rprime,dtype=np.longdouble))
        result=dict(energy=float(np.sum(terms,dtype=np.longdouble)),terms=terms,first=first)
        if second:
            rsecond=d[:,1]**2/r-(d[:,0]*d[:,1])**2/r**3
            rho_second=accumulate(table_second(self.density,r)*rprime**2+density_prime*rsecond)
            phi_second=(table_second(self.pair,r)-2*phi_prime)/r
            regular=float(np.sum(table_second(self.embedding,rho)*rho_prime**2+embedding_prime*rho_second,dtype=np.longdouble)
                +np.sum(phi_second*rprime**2+phi_prime*rsecond,dtype=np.longdouble))
            rc=self.model.cutoff;fc,dfc=self.model._density[0].at(rc);gc,dgc=self.model._pair[0].at(rc)
            phic=gc/rc;dphic=(dgc-phic)/rc
            coefficient=(embedding_prime[self.i]+embedding_prime[self.j])*dfc+dphic
            jump=(embedding_prime[self.i]+embedding_prime[self.j])*fc+phic
            result.update(regular=regular,r=all_r,rprime=delta[:,0]*delta[:,1]/all_r,
                cutoff_coefficient=coefficient,maximum_cutoff_energy_jump_eV=float(np.max(abs(jump),initial=0.)),
                cutoff_density=fc,cutoff_pair_energy=phic)
        return result

    def sweep(self,increments,shells):
        center=self.evaluate(second=True)
        if center['maximum_cutoff_energy_jump_eV']>1e-12:
            raise ValueError('cutoff energy jump requires a distributional energy-jump term')
        energies={};forces={};bulk={};crossings={}
        for h in increments:
            if h<=0:raise ValueError('positive increments required')
            minus,plus=self.evaluate(-h),self.evaluate(h)
            # Local term differences avoid cancellation of the bulk cohesive energy.
            local=(plus['terms']-center['terms'])+(minus['terms']-center['terms'])
            energies[str(h)]=float(np.sum(local,dtype=np.longdouble))/h**2
            bulk[str(h)]=(plus['energy']-2*center['energy']+minus['energy'])/h**2
            forces[str(h)]=(plus['first']-minus['first'])/(2*h)
            dm=self.delta.copy();dp=self.delta.copy();dm[:,0]-=h*dm[:,1];dp[:,0]+=h*dp[:,1]
            crossings[str(h)]=int(np.count_nonzero((np.linalg.norm(dm,axis=1)<self.model.cutoff)!=(np.linalg.norm(dp,axis=1)<self.model.cutoff)))
        correction={};counts={}
        for width in shells:
            if width>self.maximum_shell:raise ValueError('shell outside declared sweep')
            correction[str(width)]=cutoff_shell(center['cutoff_coefficient'],center['rprime'],center['r'],self.model.cutoff,width)
            counts[str(width)]=int(np.count_nonzero(abs(center['r']-self.model.cutoff)<width))
        return dict(energy_eV=center['energy'],derivative_eV=center['first'],regular_eV=center['regular'],
            energy_curvature_eV=energies,bulk_energy_curvature_eV=bulk,virial_curvature_eV=forces,
            cutoff_shell_eV=correction,cutoff_shell_pair_counts=counts,cutoff_crossing_pairs=crossings,
            maximum_cutoff_energy_jump_eV=center['maximum_cutoff_energy_jump_eV'])

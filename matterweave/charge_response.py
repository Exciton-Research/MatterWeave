"""Linear charge-potential response of native Ewald and mesh energies."""

from itertools import product
from math import cos,erfc,exp,fsum,isfinite,pi,sin,sqrt

from .electrostatics import Ewald,_ewald_cell,_ewald_geometry,_ewald_state
from .mesh import PPPM,_numpy,_spectrum,_stencils,_weights
from .neighbors import neighbor_pairs
from .periodic_images import PeriodicImages,_ImageState
from .special_bonds import _coulomb_exclusions


class ChargeResponse:
    """At fixed positions, apply the exact electrostatic charge Hessian.

    Reciprocal phases or assignment weights are prepared once, independently
    of trial charges. No charge basis is evaluated with physical neutrality
    checks; the caller validates the final constrained total charge.
    """

    def __init__(self,state,model):
        self.model = model
        if type(model) is PeriodicImages:
            if model.image_special_bonds is not None:
                model.image_special_bonds._validate_state(state)
            state,model = _ImageState(state,model.max_images,model.image_special_bonds),model.pair
        self.inner = model
        state = _ewald_geometry(state,model.slab_factor)
        _ewald_state(state,True)
        self.state,self.cell = state,_ewald_cell(state)
        self.count = len(state.ids)
        self.diagonal = -2*model.alpha/(sqrt(pi)*model.dielectric)
        self.background = -pi/(model.alpha**2*self.cell.volume*model.dielectric)
        self.pairs = []
        real = state._original if model.slab_factor is not None else state
        for i,j,_,squared in neighbor_pairs(real,model.cutoff):
            if squared == 0:
                raise ValueError('long-range QEq point centers overlap')
            r = sqrt(squared)
            self.pairs.append((i,j,erfc(model.alpha*r)/(r*model.dielectric)))
        special = model.special_bonds
        if special is not None or getattr(state,'_image_special',None) is not None:
            for i,j,delta,w in _coulomb_exclusions(state,special):
                r = sqrt(sum(d*d for d in delta))
                if r == 0:
                    raise ValueError('excluded long-range QEq centers overlap')
                self.pairs.append((i,j,(w-1)/(r*model.dielectric)))
        fractional = [tuple(f % 1. for f in self.cell.fractional(x)) for x in state.positions]
        if type(model) is Ewald:
            self.phases = []
            for indices in product(range(-model.kmax,model.kmax+1),repeat=3):
                if indices == (0,0,0) or next(n for n in indices if n) < 0:
                    continue
                k = self.cell.reciprocal(indices)
                squared = sum(v*v for v in k)
                coefficient = 8*pi/(self.cell.volume*model.dielectric)*exp(-squared/(4*model.alpha**2))/squared
                phase = [2*pi*sum(n*f for n,f in zip(indices,x)) for x in fractional]
                self.phases.append((coefficient,tuple(map(cos,phase)),tuple(map(sin,phase))))
        else:
            np = _numpy()
            fractional = np.asarray(fractional)
            parts = [_weights(fractional[:,a]*m,model.order,m) for a,m in enumerate(model.mesh)]
            self.nodes,self.weights,self.derivative = (np.stack(values,axis=1) for values in zip(*parts))
            self.green = _spectrum(self.cell,model.mesh,model.order,model.alpha,model.dielectric)[0]
        if model.slab_factor is not None:
            center = float(state._original.cell.lengths[2])/2
            self.z = tuple(float(x[2])-center for x in state.positions)

    def __call__(self,charges):
        values = [self.diagonal*q for q in charges]
        for i,j,value in self.pairs:
            values[i] += value*charges[j]
            values[j] += value*charges[i]
        total = fsum(charges)
        for i in range(self.count):
            values[i] += self.background*total
        model = self.inner
        if type(model) is Ewald:
            for coefficient,cs,ss in self.phases:
                re = fsum(q*c for q,c in zip(charges,cs))
                im = fsum(q*s for q,s in zip(charges,ss))
                for i,(c,s) in enumerate(zip(cs,ss)):
                    values[i] += coefficient*(re*c+im*s)
        else:
            np = _numpy()
            charges = np.asarray(charges)
            density = np.zeros(model.mesh)
            flat = density.reshape(-1)
            for part,indices,w,_ in _stencils(self.nodes,self.weights,self.derivative,model.mesh):
                shape = w[:,0,:,None,None]*w[:,1,None,:,None]*w[:,2,None,None,:]
                np.add.at(flat,indices.ravel(),(charges[part,None,None,None]*shape).ravel())
            grid = (np.fft.ifftn(self.green*np.fft.fftn(density)).real*density.size).reshape(-1)
            for part,indices,w,_ in _stencils(self.nodes,self.weights,self.derivative,model.mesh):
                sampled = grid[indices]*w[:,0,:,None,None]*w[:,1,None,:,None]*w[:,2,None,None,:]
                first,last,_ = part.indices(self.count)
                for i,v in zip(range(first,last),sampled.sum(axis=(1,2,3))):
                    values[i] += float(v)
        if model.slab_factor is not None:
            moment = fsum(q*z for q,z in zip(charges,self.z))
            second = fsum(q*z*z for q,z in zip(charges,self.z))
            c = 2*pi/(self.cell.volume*model.dielectric)
            constant = second+total*self.cell.lengths[2]**2/6
            for i,z in enumerate(self.z):
                values[i] += c*(2*moment*z-total*z*z-constant)
        if not all(map(isfinite,values)):
            raise ValueError('long-range charge response exceeds the finite range')
        return values

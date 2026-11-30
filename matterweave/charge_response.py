"""Linear charge-potential response of native Ewald and mesh energies."""

from dataclasses import replace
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
        self.linear = None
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
            self.wavevectors = []
            for indices in product(range(-model.kmax,model.kmax+1),repeat=3):
                if indices == (0,0,0) or next(n for n in indices if n) < 0:
                    continue
                k = self.cell.reciprocal(indices)
                squared = sum(v*v for v in k)
                coefficient = 8*pi/(self.cell.volume*model.dielectric)*exp(-squared/(4*model.alpha**2))/squared
                phase = [2*pi*sum(n*f for n,f in zip(indices,x)) for x in fractional]
                self.phases.append((coefficient,tuple(map(cos,phase)),tuple(map(sin,phase))))
                self.wavevectors.append(k)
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


class DipoleChargeResponse:
    """Charge Hessian and linear potential of fixed, oriented body dipoles."""

    def __init__(self,state,model):
        from .dipole_ewald import DipoleEwald
        from .dipole_mesh import DipolePPPM

        wrapped = type(model) is PeriodicImages
        polar = model.pair if wrapped else model
        options = dict(cutoff=polar.cutoff,alpha=polar.alpha,dielectric=polar.dielectric,
            neutralizing_background=polar.neutralizing_background,special_bonds=polar.special_bonds,
            slab_factor=polar.slab_factor)
        charge = (PPPM(mesh=polar.mesh,order=polar.order,differentiation=polar.differentiation,**options)
                  if type(polar) is DipolePPPM else Ewald(kmax=polar.kmax,**options))
        equivalent = replace(model,pair=charge) if wrapped else charge
        self.response = ChargeResponse(state,equivalent)
        self.include_charge_charge = polar.include_charge_charge
        view = self.response.state
        moments = polar.space_dipoles(view)
        linear = [0.]*len(state.ids)
        real = view._original if polar.slab_factor is not None else view
        for i,j,delta,squared in neighbor_pairs(real,polar.cutoff):
            if i == j:
                continue
            r = sqrt(squared)
            if r == 0:
                raise ValueError('polar charge-response centers overlap')
            a = polar.alpha
            coefficient = (erfc(a*r)/r+2*a/sqrt(pi)*exp(-a*a*squared))/(squared*polar.dielectric)
            linear[i] += coefficient*fsum(v*d for v,d in zip(moments[j],delta))
            linear[j] -= coefficient*fsum(v*d for v,d in zip(moments[i],delta))
        for i,j,delta,w in _coulomb_exclusions(view,polar.special_bonds):
            if i == j:
                continue
            squared = fsum(d*d for d in delta)
            if squared == 0:
                raise ValueError('excluded polar charge-response centers overlap')
            coefficient = (w-1)/(squared*sqrt(squared)*polar.dielectric)
            linear[i] += coefficient*fsum(v*d for v,d in zip(moments[j],delta))
            linear[j] -= coefficient*fsum(v*d for v,d in zip(moments[i],delta))
        if type(polar) is DipoleEwald:
            for k,(coefficient,cs,ss) in zip(self.response.wavevectors,self.response.phases):
                projection = [fsum(a*b for a,b in zip(k,mu)) for mu in moments]
                real = -fsum(d*s for d,s in zip(projection,ss))
                imag = fsum(d*c for d,c in zip(projection,cs))
                for i,(c,s) in enumerate(zip(cs,ss)):
                    linear[i] += coefficient*(real*c+imag*s)
        else:
            np = _numpy()
            moments = np.asarray(moments)
            density = np.zeros((3,*polar.mesh))
            flat = density.reshape(3,-1)
            stencils = (self.response.nodes,self.response.weights,self.response.derivative,polar.mesh)
            for part,indices,w,_ in _stencils(*stencils):
                shape = w[:,0,:,None,None]*w[:,1,None,:,None]*w[:,2,None,None,:]
                for axis in range(3):
                    np.add.at(flat[axis],indices.ravel(),(moments[part,axis,None,None,None]*shape).ravel())
            spectrum = np.fft.fftn(density,axes=(1,2,3))
            green,k,_ = _spectrum(view.cell,polar.mesh,polar.order,polar.alpha,polar.dielectric)
            potential = -1j*green*sum(v*p for v,p in zip(k,spectrum))
            grid = (np.fft.ifftn(potential).real*green.size).reshape(-1)
            for part,indices,w,_ in _stencils(*stencils):
                sampled = grid[indices]*w[:,0,:,None,None]*w[:,1,None,:,None]*w[:,2,None,None,:]
                first,last,_ = part.indices(len(linear))
                for i,v in zip(range(first,last),sampled.sum(axis=(1,2,3))):
                    linear[i] += float(v)
        if polar.slab_factor is not None:
            z = self.response.z
            total_moment = fsum(mu[2] for mu in moments)
            second = fsum(x*mu[2] for x,mu in zip(z,moments))
            coefficient = 4*pi/(view.cell.volume*polar.dielectric)
            for i,x in enumerate(z):
                linear[i] += coefficient*(x*total_moment-second)
        if not all(map(isfinite,linear)):
            raise ValueError('dipolar charge potential exceeds the finite range')
        self.linear = tuple(linear)

    def __call__(self,charges):
        return self.response(charges) if self.include_charge_charge else [0.]*len(charges)

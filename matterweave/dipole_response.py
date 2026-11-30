"""Exact fixed-geometry electric fields and potentials for polar Ewald sums."""

from itertools import product
from math import cos,erfc,exp,fsum,isfinite,pi,prod,sin,sqrt

from .dipoles import _dot
from .dipole_ewald import DipoleEwald
from .dipole_mesh import DipolePPPM
from .electrostatics import _ewald_cell,_ewald_geometry,_ewald_state
from .mesh import _numpy,_spectrum,_stencils,_weights
from .neighbors import neighbor_pairs
from .periodic_images import PeriodicImages,_ImageState
from .special_bonds import _coulomb_exclusions


class DipoleResponse:
    """Apply the same quadratic multipole functional without force tallies.

    Geometry, screened pair kernels, reciprocal phases or assignment stencils
    are prepared once. Trial charges need not be neutral: the caller checks
    its physical constrained charge before using this internal linear map.
    """

    def __init__(self,state,model):
        if type(model) is PeriodicImages:
            if model.image_special_bonds is not None:
                model.image_special_bonds._validate_state(state)
            state,model = _ImageState(state,model.max_images,model.image_special_bonds),model.pair
        if type(model) not in (DipoleEwald,DipolePPPM):
            raise ValueError('long-range dipole response requires polar Ewald or mesh electrostatics')
        self.model = model
        self.state = _ewald_geometry(state,model.slab_factor)
        _ewald_state(self.state,True)
        self.cell = _ewald_cell(self.state)
        self.count = len(state.ids)
        self.pairs = []
        scale,a = 1/model.dielectric,model.alpha
        real = self.state._original if model.slab_factor is not None else self.state
        for i,j,delta,_ in neighbor_pairs(real,model.cutoff):
            delta = tuple(map(float,delta))
            squared = _dot(delta,delta)
            if squared == 0:
                raise ValueError('long-range polarizable centers overlap')
            r = sqrt(squared)
            gaussian = exp(-(a*r)**2)/sqrt(pi)
            b0 = erfc(a*r)/r
            b1 = (b0+2*a*gaussian)/squared
            b2 = (3*b1+4*a**3*gaussian)/squared
            self.pairs.append((i,j,delta,scale*b0,scale*b1,scale*b2))
        if model.special_bonds is not None:
            model.special_bonds._validate_ids(state.ids)
        for i,j,delta,weight in _coulomb_exclusions(self.state,model.special_bonds):
            if weight == 1:
                continue
            delta = tuple(map(float,delta))
            squared = _dot(delta,delta)
            if squared == 0:
                raise ValueError('excluded polarizable centers overlap')
            inverse = 1/sqrt(squared)
            factor = scale*(weight-1)
            self.pairs.append((i,j,delta,factor*inverse,factor*inverse**3,3*factor*inverse**5))
        fractional = [tuple(f % 1. for f in self.cell.fractional(x)) for x in self.state.positions]
        if type(model) is DipoleEwald:
            self.phases = []
            for indices in product(range(-model.kmax,model.kmax+1),repeat=3):
                if indices == (0,0,0) or next(n for n in indices if n) < 0:
                    continue
                k = self.cell.reciprocal(indices)
                squared = _dot(k,k)
                coefficient = 8*pi*scale/self.cell.volume*exp(-squared/(4*a*a))/squared
                if coefficient == 0.:
                    continue
                phase = [2*pi*_dot(indices,x) for x in fractional]
                self.phases.append((k,coefficient,tuple(map(cos,phase)),tuple(map(sin,phase))))
        else:
            np = _numpy()
            fractional = np.asarray(fractional)
            parts = [_weights(fractional[:,axis]*m,model.order,m) for axis,m in enumerate(model.mesh)]
            nodes,weights,derivative = (np.stack(values,axis=1) for values in zip(*parts))
            self.stencils = []
            for part,indices,w,_ in _stencils(nodes,weights,derivative,model.mesh):
                shape = w[:,0,:,None,None]*w[:,1,None,:,None]*w[:,2,None,None,:]
                self.stencils.append((part,indices,shape))
            self.green,self.wavevectors,_ = _spectrum(self.cell,model.mesh,model.order,a,model.dielectric)
        if model.slab_factor is not None:
            center = float(self.state._original.cell.lengths[2])/2
            self.z = tuple(float(x[2])-center for x in self.state.positions)

    def fields(self,charges,moments):
        return self.apply(charges,moments,fields=True,potentials=False)[0]

    def potentials(self,charges,moments):
        return self.apply(charges,moments,fields=False,potentials=True)[1]

    def apply(self,charges,moments,*,fields=True,potentials=True):
        model = self.model
        electric = [[0.]*3 for _ in range(self.count)] if fields else None
        potential = [0.]*self.count if potentials else None
        for i,j,delta,b0,b1,b2 in self.pairs:
            first,second = _dot(moments[i],delta),_dot(moments[j],delta)
            if fields:
                for a,d in enumerate(delta):
                    electric[i][a] += b2*second*d-b1*moments[j][a]
                    electric[j][a] += b2*first*d-b1*moments[i][a]
                    if i != j:
                        electric[i][a] += b1*charges[j]*d
                        electric[j][a] -= b1*charges[i]*d
            if potentials:
                if model.include_charge_charge:
                    potential[i] += b0*charges[j]
                    potential[j] += b0*charges[i]
                if i != j:
                    potential[i] += b1*second
                    potential[j] -= b1*first
        if type(model) is DipoleEwald:
            for k,coefficient,cs,ss in self.phases:
                projection = [_dot(k,mu) for mu in moments]
                real = fsum(q*c-d*s for q,c,d,s in zip(charges,cs,projection,ss))
                imag = fsum(q*s+d*c for q,s,d,c in zip(charges,ss,projection,cs))
                if potentials and not model.include_charge_charge:
                    mr = -fsum(d*s for d,s in zip(projection,ss))
                    mi = fsum(d*c for d,c in zip(projection,cs))
                else:
                    mr,mi = real,imag
                for i,(c,s) in enumerate(zip(cs,ss)):
                    if fields:
                        factor = coefficient*(real*s-imag*c)
                        for a in range(3):
                            electric[i][a] += factor*k[a]
                    if potentials:
                        potential[i] += coefficient*(mr*c+mi*s)
        else:
            np = _numpy()
            density = np.zeros((4,*model.mesh))
            flat = density.reshape(4,-1)
            sources = np.column_stack((charges,moments))
            for part,indices,shape in self.stencils:
                for a in range(4):
                    np.add.at(flat[a],indices.ravel(),(sources[part,a,None,None,None]*shape).ravel())
            spectrum = np.fft.fftn(density,axes=(1,2,3))
            dipolar = -1j*sum(k*mu for k,mu in zip(self.wavevectors,spectrum[1:]))
            combined = spectrum[0]+dipolar
            count = prod(model.mesh)
            if fields:
                grids = [(np.fft.ifftn(-1j*k*self.green*combined).real*count).reshape(-1) for k in self.wavevectors]
            if potentials:
                grid = (np.fft.ifftn(self.green*(combined if model.include_charge_charge else dipolar)).real*count).reshape(-1)
            for part,indices,shape in self.stencils:
                first,last,_ = part.indices(self.count)
                if fields:
                    for a in range(3):
                        sampled = (grids[a][indices]*shape).sum(axis=(1,2,3))
                        for i,v in zip(range(first,last),sampled):
                            electric[i][a] += float(v)
                if potentials:
                    sampled = (grid[indices]*shape).sum(axis=(1,2,3))
                    for i,v in zip(range(first,last),sampled):
                        potential[i] += float(v)
        if fields:
            diagonal = 4*model.alpha**3/(3*sqrt(pi)*model.dielectric)
            for row,mu in zip(electric,moments):
                for a in range(3):
                    row[a] += diagonal*mu[a]
        total = fsum(charges)
        if potentials and model.include_charge_charge:
            diagonal = -2*model.alpha/(sqrt(pi)*model.dielectric)
            background = -pi*total/(model.alpha**2*self.cell.volume*model.dielectric)
            for i,q in enumerate(charges):
                potential[i] += diagonal*q+background
        if model.slab_factor is not None:
            coefficient = 2*pi/(self.cell.volume*model.dielectric)
            charge_moment = fsum(q*z for q,z in zip(charges,self.z))
            polar_moment = fsum(mu[2] for mu in moments)
            if fields:
                for row,z in zip(electric,self.z):
                    row[2] -= 2*coefficient*(charge_moment+polar_moment-total*z)
            if potentials:
                second = fsum(z*mu[2] for z,mu in zip(self.z,moments))
                if model.include_charge_charge:
                    second = 2*second+fsum(q*z*z for q,z in zip(charges,self.z))
                    for i,z in enumerate(self.z):
                        potential[i] += coefficient*(2*(charge_moment+polar_moment)*z-total*z*z
                            -second-total*self.cell.lengths[2]**2/6)
                else:
                    for i,z in enumerate(self.z):
                        potential[i] += 2*coefficient*(polar_moment*z-second)
        if ((fields and not all(isfinite(v) for row in electric for v in row))
                or (potentials and not all(map(isfinite,potential)))):
            raise ValueError('long-range multipole response exceeds the finite range')
        return (tuple(map(tuple,electric)) if fields else None,tuple(potential) if potentials else None)

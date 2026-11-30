"""Native FFT particle-particle/particle-mesh Coulomb electrostatics.

Cardinal B-spline assignment, alias-corrected Green function, and analytic
energy differentiation or reciprocal-space (ik) force interpolation. NumPy
is imported only when this optional solver is evaluated.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from math import erfc, pi, prod
from numbers import Integral
from typing import Optional

from .core import Evaluation
from .electrostatics import (_ewald_finish, _ewald_geometry, _ewald_real, _ewald_state,
                             _slab_correction, _validate_slab_factor)
from .interactions import _number
from .neighbors import _check_box
from .potentials import _VirialPotential
from .pressure import _COMPONENTS
from .special_bonds import SpecialBonds


def _numpy():
    try:
        import numpy as np
    except ImportError as exc:
        raise ValueError('PPPM electrostatics require the NumPy arrays extra') from exc
    return np


def _weights(coordinates, order, size):
    """Stable cardinal B-spline recursion and its exact first derivative."""
    np = _numpy()
    shifted = coordinates+order/2
    integer = np.floor(shifted).astype(np.int64)
    t = shifted-integer
    weights = np.stack((1-t,t),axis=-1)
    for p in range(3,order+1):
        previous = weights
        weights = np.empty((*t.shape,p))
        weights[...,0] = (1-t)*previous[...,0]/(p-1)
        weights[...,-1] = t*previous[...,-1]/(p-1)
        for j in range(1,p-1):
            weights[...,j] = ((p-1+t-j)*previous[...,j-1]+(j+1-t)*previous[...,j])/(p-1)
    # d M_p(x)/dx = M_(p-1)(x)-M_(p-1)(x-1).
    if order == 2:
        derivative = np.stack((-np.ones_like(t),np.ones_like(t)),axis=-1)
    else:
        derivative = np.empty_like(weights)
        derivative[...,0] = -previous[...,0]
        derivative[...,-1] = previous[...,-1]
        derivative[...,1:-1] = previous[...,:-1]-previous[...,1:]
    nodes = (integer[...,None]-order+1+np.arange(order)) % size
    return nodes,weights,derivative


def _stencils(nodes,weights,derivative,mesh):
    """Bound temporary stencil storage independently of particle count."""
    for start in range(0,len(nodes),512):
        part = slice(start,start+512)
        n,w,d = nodes[part],weights[part],derivative[part]
        indices = ((n[:,0,:,None,None]*mesh[1]+n[:,1,None,:,None])*mesh[2]+n[:,2,None,None,:])
        yield part,indices,w,d


@lru_cache(maxsize=2)
def _spectrum(cell,mesh,order,alpha,dielectric):
    np = _numpy()
    frequencies = [np.fft.fftfreq(m)*m for m in mesh]
    integer = np.meshgrid(*frequencies,indexing='ij')
    reciprocal = np.array([cell.reciprocal(e) for e in ((1,0,0),(0,1,0),(0,0,1))])
    k = tuple(sum(integer[a]*reciprocal[a,j] for a in range(3)) for j in range(3))
    squared = sum(v*v for v in k)
    valid = squared != 0
    transfer = np.ones(mesh)
    for axis,(frequency,m) in enumerate(zip(frequencies,mesh)):
        scaled = frequency/m
        # The denominator sums squared assignment aliases. Five images in
        # each direction converge well below mesh errors for orders >= 2.
        aliases = sum(np.sinc(scaled+image)**(2*order) for image in range(-5,6))
        factor = np.sinc(scaled)**(2*order)/aliases**2
        shape = [1,1,1]
        shape[axis] = m
        transfer *= factor.reshape(shape)
        # Even-grid Nyquist planes have no distinct -k partner. Remove them
        # so skewed-cell spectra and ik derivatives remain Hermitian.
        if m % 2 == 0:
            valid &= np.abs(integer[axis]) != m/2
    inverse = np.zeros(mesh)
    np.divide(1.,squared,out=inverse,where=valid)
    green = 4*pi/(cell.volume*dielectric)*np.exp(-squared/(4*alpha**2))*inverse*transfer
    for value in (*k,squared,green,inverse):
        value.flags.writeable = False
    return green,k,inverse


@dataclass(frozen=True)
class PPPM(_VirialPotential):
    """FFT electrostatics with explicit mesh, assignment order and splitting.

    Fully periodic orthorhombic/triclinic cells. Analytic differentiation
    (default) gives forces equal to the mesh energy gradient. ik instead
    preserves total momentum to roundoff. Parameters must be converged for
    the system; this solver does not automatically select an accuracy.
    slab_factor selects periodic-x/y, open-z slabs with vacuum extension.
    """
    uses_charges = True
    cutoff: float = 3.
    alpha: float = .8
    mesh: tuple = (32,32,32)
    order: int = 6
    dielectric: float = 1.
    neutralizing_background: bool = False
    special_bonds: object = None
    differentiation: str = 'analytic'
    skin: float = .3
    slab_factor: Optional[float] = None
    _real_cache: object = field(default=None,init=False,repr=False,compare=False)

    def __post_init__(self):
        for name in ('cutoff','alpha','dielectric'):
            _number(getattr(self,name),name,positive=True)
        _number(self.skin,'skin',nonnegative=True)
        _number(self.cutoff+self.skin,'cutoff plus skin',positive=True)
        mesh = tuple(self.mesh)
        if type(self.order) is not int or not 2 <= self.order <= 8:
            raise ValueError('PPPM order must be an integer from 2 through 8')
        if len(mesh) != 3 or any(isinstance(m,bool) or not isinstance(m,Integral) or m < max(4,self.order) for m in mesh):
            raise ValueError('PPPM mesh requires three integers at least max(4, order)')
        object.__setattr__(self,'mesh',tuple(map(int,mesh)))
        if type(self.neutralizing_background) is not bool:
            raise ValueError('neutralizing_background must be a boolean')
        if self.special_bonds is not None and not isinstance(self.special_bonds,SpecialBonds):
            raise ValueError('expected a SpecialBonds topology')
        if self.differentiation not in ('analytic','ik'):
            raise ValueError('PPPM differentiation must be analytic or ik')
        _validate_slab_factor(self.slab_factor)

    def _real(self,state,forces,tally):
        np = _numpy()
        if (any(state.cell.tilts) or getattr(state,'_sum_periodic_images',False)
                or getattr(state,'_slab',False)):
            return _ewald_real(state,self.cutoff,self.alpha,self.dielectric,forces,tally)
        from .array_md import _Bins
        _check_box(state,self.cutoff)
        positions = np.asarray(state.positions,dtype=float)
        box,charge = np.asarray(state.cell.lengths,dtype=float),np.asarray(state.charges,dtype=float)
        cached = self._real_cache
        rebuild = (cached is None or cached[0] != state.cell or cached[1] != state.ids or self.skin == 0)
        if not rebuild:
            moved = positions-cached[2]
            rebuild = np.any(np.einsum('ij,ij->i',moved,moved) > (.5*self.skin)**2)
        if rebuild:
            radius = self.cutoff+self.skin
            bins = _Bins(positions,box,radius)
            blocks = []
            for start in range(0,len(positions),1024):
                owners = np.arange(start,min(start+1024,len(positions)))
                row,partner = bins.neighbors(positions,owners,radius,half=True)
                blocks.append((owners[row],partner))
            cached = (state.cell,state.ids,positions,tuple(blocks))
            object.__setattr__(self,'_real_cache',cached)
        result,energy = np.zeros_like(positions,dtype=float),0.
        for first,second in cached[3]:
            delta = positions[first]-positions[second]
            delta -= box*np.rint(delta/box)
            squared = np.einsum('ij,ij->i',delta,delta)
            charges = charge[first]*charge[second]/self.dielectric
            keep = (squared < self.cutoff**2) & (charges != 0)
            first,second,delta,squared,charges = first[keep],second[keep],delta[keep],squared[keep],charges[keep]
            if np.any(squared == 0):
                raise ValueError('charged particles overlap')
            radius = np.sqrt(squared)
            # Form all arguments in NumPy, then call the exact library erfc
            # without a Python multiplication/generator for each pair.
            damped = np.fromiter(map(erfc,self.alpha*radius),float,count=len(radius))/radius
            energy += float(np.sum(charges*damped))
            scale = charges*(damped/radius+2*self.alpha/pi**.5*np.exp(-self.alpha**2*squared)/radius)/radius
            addition = delta*scale[:,None]
            np.add.at(result,first,addition)
            np.add.at(result,second,-addition)
            if tally is not None:
                moment = np.einsum('ni,nj->ij',delta,addition)
                for index,(i,j) in enumerate(_COMPONENTS):
                    tally[index] += float(moment[i,j])
        for i,row in enumerate(result):
            forces[i][:] = row
        return energy

    def _evaluate(self,state,tally):
        np = _numpy()
        state = _ewald_geometry(state,self.slab_factor)
        qsum = _ewald_state(state,self.neutralizing_background)
        forces = [[0.,0.,0.] for _ in state.ids]
        energy = self._real(state,forces,tally)
        cell = state.cell
        fractional = np.array([cell.fractional(p) for p in state.positions]) % 1.
        charge = np.asarray(state.charges)
        parts = [_weights(fractional[:,axis]*m,self.order,m) for axis,m in enumerate(self.mesh)]
        nodes,weights,derivative = (np.stack(values,axis=1) for values in zip(*parts))
        density = np.zeros(self.mesh)
        flat = density.reshape(-1)
        for part,indices,w,_ in _stencils(nodes,weights,derivative,self.mesh):
            values = charge[part,None,None,None]*w[:,0,:,None,None]*w[:,1,None,:,None]*w[:,2,None,None,:]
            np.add.at(flat,indices.ravel(),values.ravel())
        spectrum = np.fft.fftn(density)
        green,k,inverse = _spectrum(cell,self.mesh,self.order,self.alpha,self.dielectric)
        contribution = .5*green*(spectrum.real**2+spectrum.imag**2)
        energy += float(np.sum(contribution))
        if tally is not None:
            for index,(i,j) in enumerate(_COMPONENTS):
                strain = (1. if i == j else 0.)-2*k[i]*k[j]*(inverse+1/(4*self.alpha**2))
                tally[index] += float(np.sum(contribution*strain))
        potential = green*spectrum
        count = prod(self.mesh)
        if self.differentiation == 'analytic':
            grids = [(np.fft.ifftn(potential).real*count).reshape(-1)]
        else:
            grids = [(np.fft.ifftn(1j*value*potential).real*count).reshape(-1) for value in k]
        result = np.zeros((len(charge),3))
        for part,indices,w,d in _stencils(nodes,weights,derivative,self.mesh):
            if self.differentiation == 'analytic':
                sampled = grids[0][indices]
                for axis in range(3):
                    terms = [d[:,a] if a == axis else w[:,a] for a in range(3)]
                    value = sampled*terms[0][:,:,None,None]*terms[1][:,None,:,None]*terms[2][:,None,None,:]
                    result[part,axis] = -charge[part]*self.mesh[axis]*value.sum(axis=(1,2,3))
            else:
                shape = w[:,0,:,None,None]*w[:,1,None,:,None]*w[:,2,None,None,:]
                for axis in range(3):
                    result[part,axis] = -charge[part]*(grids[axis][indices]*shape).sum(axis=(1,2,3))
        if self.differentiation == 'analytic':
            reciprocal = np.array([cell.reciprocal(e) for e in ((1,0,0),(0,1,0),(0,0,1))])/(2*pi)
            result = result @ reciprocal
        result += np.asarray(forces)
        # Corrections add into ordinary lists just as in the direct solver.
        forces = result.tolist()
        energy = _ewald_finish(state,self.alpha,self.dielectric,qsum,self.special_bonds,energy,forces,tally)
        if self.slab_factor is not None:
            energy += _slab_correction(state,qsum,self.dielectric,forces,tally)
        return Evaluation(energy,tuple(map(tuple,forces)))

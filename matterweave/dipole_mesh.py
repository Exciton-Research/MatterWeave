"""FFT charge/dipole sums with conservative mesh forces and body torques."""

from dataclasses import dataclass,field
from math import pi,prod

from .dipole_ewald import DipoleEwald,_LOWER
from .electrostatics import _ewald_cell
from .mesh import PPPM,_numpy,_spectrum,_stencils,_weights
from .pressure import _COMPONENTS


@dataclass(frozen=True)
class DipolePPPM(DipoleEwald):
    """Permanent charges and body dipoles on a cardinal B-spline FFT mesh.

    Analytic differentiation gives forces and torques from the mesh energy.
    ik differentiation preserves total force to roundoff. Physical moments
    remain fixed under cell strain, including all nine work components.
    """

    kmax: int = field(default=7,init=False,repr=False,compare=False)
    mesh: tuple = (32,32,32)
    order: int = 6
    differentiation: str = 'analytic'

    def __post_init__(self):
        super().__post_init__()
        validated = PPPM(cutoff=self.cutoff,alpha=self.alpha,dielectric=self.dielectric,
                         mesh=self.mesh,order=self.order,differentiation=self.differentiation)
        object.__setattr__(self,'mesh',validated.mesh)

    def _reciprocal(self,state,moments,forces,torques,tally,lower):
        np = _numpy()
        cell = _ewald_cell(state)
        fractional = np.array([cell.fractional(p) for p in state.positions]) % 1.
        charges,moments = np.asarray(state.charges),np.asarray(moments)
        parts = [_weights(fractional[:,axis]*m,self.order,m) for axis,m in enumerate(self.mesh)]
        nodes,weights,derivative = (np.stack(values,axis=1) for values in zip(*parts))
        density = np.zeros((4,*self.mesh))
        flat = density.reshape(4,-1)
        sources = np.column_stack((charges,moments))
        for part,indices,w,_ in _stencils(nodes,weights,derivative,self.mesh):
            shape = w[:,0,:,None,None]*w[:,1,None,:,None]*w[:,2,None,None,:]
            for axis in range(4):
                values = sources[part,axis,None,None,None]*shape
                np.add.at(flat[axis],indices.ravel(),values.ravel())
        spectrum = np.fft.fftn(density,axes=(1,2,3))
        green,k,inverse = _spectrum(cell,self.mesh,self.order,self.alpha,self.dielectric)
        charge,polarization = spectrum[0],spectrum[1:]
        # Negative-exponent FFT conjugates the direct Ewald structure factor.
        dipolar = -1j*sum(v*p for v,p in zip(k,polarization))
        combined = charge+dipolar
        if self.include_charge_charge:
            contribution = .5*green*(combined.real**2+combined.imag**2)
        else:
            # Form mixed terms directly; subtracting two charge-square sums
            # loses precision when charges are large relative to the moments.
            contribution = .5*green*(dipolar.real**2+dipolar.imag**2+
                                      2*np.real(np.conj(charge)*dipolar))
        energy = float(np.sum(contribution))
        if tally is not None:
            response = [green*np.real(1j*np.conj(combined)*p) for p in polarization]
            for tensor,components in ((tally,_COMPONENTS),(lower,_LOWER)):
                for index,(a,b) in enumerate(components):
                    strain = (1. if a == b else 0.)-2*k[a]*k[b]*(inverse+1/(4*self.alpha**2))
                    tensor[index] += float(np.sum(contribution*strain-response[a]*k[b]))

        count = prod(self.mesh)
        potential = green*combined
        charge_potential = potential if self.include_charge_charge else green*dipolar

        def grid(values):
            return (np.fft.ifftn(values).real*count).reshape(-1)

        gradient = [grid(1j*v*potential) for v in k]
        if self.differentiation == 'analytic':
            charge_grid = grid(charge_potential)
        else:
            charge_gradient = gradient if self.include_charge_charge else [grid(1j*v*charge_potential) for v in k]
            hessian = {(a,b):grid(-k[a]*k[b]*potential) for a in range(3) for b in range(a,3)}
        addition,electric = np.zeros_like(moments),np.zeros_like(moments)
        for part,indices,w,d in _stencils(nodes,weights,derivative,self.mesh):
            shape = w[:,0,:,None,None]*w[:,1,None,:,None]*w[:,2,None,None,:]
            for axis in range(3):
                electric[part,axis] = -(gradient[axis][indices]*shape).sum(axis=(1,2,3))
            if self.differentiation == 'analytic':
                sampled = charges[part,None,None,None]*charge_grid[indices]
                for axis in range(3):
                    sampled += moments[part,axis,None,None,None]*gradient[axis][indices]
                for axis in range(3):
                    terms = [d[:,a] if a == axis else w[:,a] for a in range(3)]
                    value = sampled*terms[0][:,:,None,None]*terms[1][:,None,:,None]*terms[2][:,None,None,:]
                    addition[part,axis] = -self.mesh[axis]*value.sum(axis=(1,2,3))
            else:
                for axis in range(3):
                    sampled = charges[part,None,None,None]*charge_gradient[axis][indices]
                    for b in range(3):
                        sampled += moments[part,b,None,None,None]*hessian[min(axis,b),max(axis,b)][indices]
                    addition[part,axis] = -(sampled*shape).sum(axis=(1,2,3))
        if self.differentiation == 'analytic':
            reciprocal = np.array([cell.reciprocal(e) for e in ((1,0,0),(0,1,0),(0,0,1))])/(2*pi)
            addition = addition@reciprocal
        rotation = np.cross(moments,electric)
        for i in range(len(moments)):
            for axis in range(3):
                forces[i][axis] += float(addition[i,axis])
                torques[i][axis] += float(rotation[i,axis])
        return (energy,)

"""Gaussian-smoothed two-body entropy with explicit density neighborhoods."""

from dataclasses import dataclass
from math import exp,floor,fsum,isfinite,log,pi,sqrt

from .interactions import _number
from .structure import _edges,_group,_positive_integer


def _entropy_bin(amplitude,density_radius):
    """rho*r^2*(g*log(g)-g+1), in units with sigma=1."""
    if not amplitude or amplitude<1e-10*density_radius:return density_radius
    difference=(amplitude-density_radius)/density_radius
    if abs(difference)<.01:
        return density_radius*fsum((-1.)**n*difference**n/(n*(n-1)) for n in range(2,15))
    return amplitude*(log(amplitude)-log(density_radius))-amplitude+density_radius


@dataclass(frozen=True)
class PairEntropy:
    """Entropy in k_B units, raw site values and density/smoothing metadata."""
    ids: tuple
    values: tuple
    raw_values: tuple
    neighbor_counts: tuple
    density_counts: tuple
    scaled_densities: tuple
    radii: tuple
    sigma: float


def pair_entropy(state,sigma,cutoff,*,average_cutoff=None,local=False,density_cutoff=None,
                 density=None,ids=None,images=False,special_bonds=None,search='auto',
                 max_images=100000,max_pairs=1000000,max_bins=100000,max_terms=1000000):
    """Source-grid pair entropy, with a finite omitted origin sample.

    Gaussian width sigma is also the quadrature spacing; kernels affect
    bins floor(r/sigma)-3 through floor(r/sigma)+3. Values are averaged
    over average_cutoff neighbors, plus the center, when specified.
    local=True uses neighbor count inside explicit density_cutoff (default
    cutoff). Otherwise density defaults to the primary count/cell volume.
    Returned scaled densities are rho*sigma^3, preserving unit covariance.
    """
    _number(sigma,'entropy smoothing width',positive=True);_number(cutoff,'entropy cutoff',positive=True);sigma=float(sigma);cutoff=float(cutoff)
    if type(local) is not bool:raise ValueError('entropy local must be a boolean')
    if average_cutoff is not None:_number(average_cutoff,'entropy averaging cutoff',nonnegative=True)
    average=0. if average_cutoff is None else float(average_cutoff)
    if density_cutoff is not None:_number(density_cutoff,'entropy density cutoff',positive=True)
    if density is not None:_number(density,'entropy density',positive=True)
    if local and density is not None or not local and density_cutoff is not None:raise ValueError('entropy density settings must match the selected density mode')
    density_radius=cutoff if density_cutoff is None else float(density_cutoff)
    if local and density_radius<max(cutoff,average):raise ValueError('entropy density cutoff must contain smoothing and averaging neighborhoods')
    max_bins=_positive_integer(max_bins,'max_bins');max_terms=_positive_integer(max_terms,'max_terms');ratio=cutoff/sigma
    if not isfinite(ratio) or ratio>=max_bins:raise ValueError('entropy radial grid exceeds max_bins')
    bins=floor(ratio)+1;grid=tuple(k*sigma for k in range(bins));selected=_group(state,ids);needed=set(state.ids) if average_cutoff is not None else selected
    if bins*len(needed)>max_terms:raise ValueError('entropy radial integration exceeds max_terms')
    if density is not None:rho_sigma=(float(density)*sigma)*sigma*sigma
    elif not local:
        if state.cell is None:raise ValueError('global entropy density requires a cell or explicit density')
        rho_sigma=len(state.ids)
        for length in state.cell.lengths:rho_sigma*=sigma/length
    else:rho_sigma=0.
    if not local and needed and (not isfinite(rho_sigma) or rho_sigma<=0):raise ValueError('entropy scaled global density is not representable')
    radius=max(cutoff,average,density_radius if local else 0.);stars=[[] for _ in state.ids]
    for i,j,delta,r in _edges(state,radius,images,special_bonds,search,max_images,max_pairs):
        if state.ids[i] in needed:stars[i].append((j,r))
        if state.ids[j] in needed:stars[j].append((i,r))
    raw=[];counts=[];density_counts=[];densities=[];terms=bins*len(needed)
    for pid,star in zip(state.ids,stars):
        neighbors=[r for j,r in star if r<cutoff];count=sum(r<density_radius for j,r in star) if local else 0;relative=sigma/density_radius;rho=((count*(3/(4*pi))*relative)*relative)*relative if local else rho_sigma
        if pid not in needed:raw.append(0.);counts.append(0);density_counts.append(0);densities.append(0.);continue
        counts.append(len(neighbors));density_counts.append(count);densities.append(rho)
        if local and not count:raw.append(0.);continue
        if not isfinite(rho) or rho<=0:raise ValueError('entropy scaled local density is not representable')
        weights=[[] for _ in range(bins)]
        for r in neighbors:
            position=r/sigma;center=floor(position);start=max(1,center-3);stop=min(bins-1,center+3);terms+=max(0,stop-start+1)
            if terms>max_terms:raise ValueError('entropy Gaussian contributions exceed max_terms')
            for k in range(start,stop+1):weights[k].append(exp(-.5*(position-k)**2)/(4*pi*sqrt(2*pi)))
        integrand=[]
        for k in range(1,bins):
            q=(rho*k)*k
            if not isfinite(q):raise ValueError('entropy scaled radial density is not representable')
            integrand.append(_entropy_bin(fsum(weights[k]),q)*(.5 if k==bins-1 else 1.))
        entropy=-2*pi*fsum(integrand)
        if not isfinite(entropy):raise ValueError('pair entropy is not finite')
        raw.append(entropy)
    values=[]
    for pid,value,star in zip(state.ids,raw,stars):
        if pid not in selected:values.append(0.)
        elif average_cutoff is None:values.append(value)
        else:
            neighbors=[raw[j] for j,r in star if r<average];values.append(fsum((value,*neighbors))/(len(neighbors)+1))
    return PairEntropy(tuple(state.ids),tuple(values),tuple(raw),tuple(counts),tuple(density_counts),tuple(densities),grid,sigma)

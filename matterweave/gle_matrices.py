"""Bounded GLE matrix input and covariance-preserving OU coefficients."""

from fractions import Fraction
from itertools import islice
from math import ceil,isfinite,isqrt,ldexp,log2
from pathlib import Path

from .canonical_rescale import _decay
from .brownian import _sqrt_ratio
from .interactions import _number
from .structure import _positive_integer


def read_gle_matrix(path,*,max_dimension=16,max_bytes=65536):
    """Read a square ASCII matrix with whitespace and optional # comments."""
    limit=_positive_integer(max_dimension,'max_dimension');size=_positive_integer(max_bytes,'max_bytes')
    with Path(path).open(encoding='ascii') as stream:text=stream.read(size+1)
    if len(text)>size:raise ValueError('GLE matrix file exceeds max_bytes')
    words=[word for line in text.splitlines() for word in line.split('#',1)[0].split()];dimension=isqrt(len(words))
    if not 1<=dimension<=limit or dimension*dimension!=len(words):raise ValueError('GLE matrix requires a nonempty square within max_dimension')
    try:values=tuple(map(float,words))
    except ValueError as exc:raise ValueError('GLE matrix entries must be finite numbers') from exc
    if not all(map(isfinite,values)):raise ValueError('GLE matrix entries must be finite numbers')
    return tuple(tuple(values[i*dimension:(i+1)*dimension]) for i in range(dimension))


def arrays():
    try:import numpy as np
    except ImportError as exc:raise ValueError('GLE integration requires the arrays extra') from exc
    return np


def matrix(value,label,limit):
    try:
        raw=tuple(islice(iter(value),limit+1));n=len(raw)
        if not 1<=n<=limit:raise ValueError('matrix dimension')
        rows=[]
        for row in raw:
            row=tuple(islice(iter(row),n+1))
            if len(row)!=n:raise ValueError('square rows')
            for v in row:_number(v,'GLE '+label)
            rows.append(tuple(map(float,row)))
    except (TypeError,ValueError) as exc:raise ValueError('GLE '+label+' requires a finite square matrix within max_dimension: '+str(exc)) from exc
    return tuple(rows)


def psd_root(value,label):
    np=arrays();data=np.asarray(value,dtype=float);n=len(data);scale=float(np.max(abs(data))) if data.size else 0.
    if not scale:return np.zeros_like(data)
    normalized=data/scale
    if np.max(abs(normalized-normalized.T))>128*np.finfo(float).eps*max(1,n):raise ValueError('GLE '+label+' must be symmetric')
    eigen,vectors=np.linalg.eigh(.5*normalized+.5*normalized.T);tolerance=256*np.finfo(float).eps*max(1,n)
    if float(eigen[0]) < -tolerance:raise ValueError('GLE '+label+' must be positive semidefinite')
    result=(vectors*np.sqrt(np.maximum(eigen,0.)))@vectors.T;result*=float(_sqrt_ratio(Fraction(scale)))
    if not np.isfinite(result).all():raise ValueError('GLE '+label+' square root exceeds finite range')
    return result


def diffusion_check(drift,covariance):
    np=arrays();a=np.asarray(drift,dtype=float);c=np.asarray(covariance,dtype=float);psd_root(c,'covariance');scale_a=float(np.max(abs(a)));scale_c=float(np.max(abs(c)))
    if scale_a and scale_c:
        a=a/scale_a;c=c/scale_c;psd_root(a@c+c@a.T,'diffusion A*C+C*A.T')


def operators(drift,covariance,duration):
    """Return E=exp(-A*h) and a symmetric root of C-E*C*E.T.

    Integrate covariance by a scaled Lyapunov series and compose Gaussian
    steps instead of subtracting two almost identical covariance matrices.
    """
    np=arrays();a=np.asarray(drift,dtype=float);c=np.asarray(covariance,dtype=float);n=len(a);duration=Fraction(duration)
    if duration<=0:raise ValueError('GLE half-bath duration must be positive')
    if np.array_equal(a,np.diag(np.diag(a))) and np.array_equal(c,np.diag(np.diag(c))) and np.all(np.diag(a)>=0):
        evolution=np.zeros_like(a);noise=np.zeros_like(a)
        for i in range(n):
            carry,_unused=_decay(duration*Fraction(float(a[i,i])));evolution[i,i]=float(carry);noise[i,i]=float(_sqrt_ratio(Fraction(float(c[i,i]))*(1-carry*carry)))
        return evolution,noise
    try:h=np.asarray([[float(duration*Fraction(float(v))) for v in row] for row in a])
    except OverflowError as exc:raise ValueError('GLE scaled drift exceeds finite range') from exc
    if not np.isfinite(h).all():raise ValueError('GLE scaled drift exceeds finite range')
    if any(v and not scaled for row,scaled_row in zip(a,h) for v,scaled in zip(row,scaled_row)):raise ValueError('GLE scaled drift is below representable matrix precision')
    largest=float(np.max(abs(h)))
    if not largest:return np.eye(n),np.zeros_like(a)
    normalized=h/largest;log_norm=log2(largest)+log2(float(np.max(np.sum(abs(normalized),axis=0))));squarings=max(0,int(ceil(log_norm+1)));small=np.asarray([[ldexp(float(v),-squarings) for v in row] for row in h]);evolution=np.eye(n);term=np.eye(n)
    for k in range(1,65):
        term=-(small@term)/k;evolution=evolution+term
        if float(np.max(abs(term)))<=np.finfo(float).eps*max(1.,float(np.max(abs(evolution)))):break
    covariance_step=small@c+c@small.T;term=covariance_step.copy()
    for k in range(2,65):
        term=-(small@term+term@small.T)/k;covariance_step=covariance_step+term
        if not np.any(term) or float(np.max(abs(term)))<=np.finfo(float).eps*float(np.max(abs(covariance_step))):break
    with np.errstate(over='ignore',invalid='ignore'):
        for _ in range(squarings):
            covariance_step=covariance_step+evolution@covariance_step@evolution.T;evolution=evolution@evolution
            if not np.isfinite(evolution).all() or not np.isfinite(covariance_step).all():raise ValueError('GLE propagation coefficients exceed finite range')
    covariance_step=.5*covariance_step+.5*covariance_step.T
    residual=evolution@c@evolution.T+covariance_step-c
    if float(np.max(abs(residual)))>2e-12*max(1,n)*max(1.,float(np.max(abs(c)))):raise ValueError('GLE propagation cannot resolve the covariance accurately')
    return evolution,psd_root(covariance_step,'step noise covariance')

"""Immutable multistate reduced energies and self-consistent MBAR estimation."""

from dataclasses import dataclass,replace
from decimal import Decimal,localcontext
from fractions import Fraction
from itertools import islice
from numbers import Integral

from .core import State
from .free_energy import energy_perturbation,_finite
from .interactions import _number
from .structure import _positive_integer


def _bounded(values,limit,name):
    values=tuple(islice(iter(values),limit+1))
    if len(values)>limit:raise ValueError(name+' exceeds configured limit')
    return values


@dataclass(frozen=True)
class MultistateObservation:
    energies: tuple
    reduced_potentials: tuple
    temperature: float
    boltzmann: float
    reference: object


def multistate_energies(state,model_states,temperature,*,boltzmann=1.,
                        charges_by_state=None,reference=None,max_states=128):
    """Evaluate explicit models and optional charge rows at fixed coordinates.

    Default outputs are U_k/kT. A reference index outputs (U_k-U_ref)/kT,
    preserving small model differences beneath large common backgrounds.
    """
    if not isinstance(state,State):raise ValueError('multistate energies require a State')
    max_states=_positive_integer(max_states,'multistate max_states');models=_bounded(model_states,max_states,'multistate states');models=tuple(tuple(row) for row in models)
    if len(models)<2:raise ValueError('multistate energies require at least two states')
    if reference is not None and (type(reference) is not int or not 0<=reference<len(models)):raise ValueError('multistate reference must identify a state')
    charges=(None,)*len(models) if charges_by_state is None else _bounded(charges_by_state,max_states,'multistate charge rows')
    if len(charges)!=len(models):raise ValueError('multistate model and charge row counts must match')
    charges=tuple(state.charges if row is None else tuple(row) for row in charges)
    original=state if reference is None or charges[reference] is None else replace(state,charges=charges[reference]);first=() if reference is None else models[reference];observations=tuple(energy_perturbation(original,first,row,temperature,boltzmann=boltzmann,perturbed_charges=charge) for row,charge in zip(models,charges))
    return MultistateObservation(tuple(value.perturbed_energy for value in observations),tuple(-value.log_factor for value in observations),float(temperature),float(boltzmann),reference)


@dataclass(frozen=True)
class MultistateFreeEnergy:
    reduced_free_energies: tuple
    free_energies: tuple
    sample_counts: tuple
    reference: int
    iterations: int
    residual: float
    temperature: float
    boltzmann: float


def multistate_free_energy(reduced_potentials,sample_counts,*,temperature=1.,
                            boltzmann=1.,reference=0,tolerance=1e-10,
                            max_iterations=10000,max_states=128,
                            max_samples=1000000,max_values=1000000):
    """Solve the MBAR estimating equations for K rows and N pooled columns.

    Counts include zero-sample target states and must sum to N. No automatic
    decorrelation, uncertainty estimate, or equilibrium assumption is added.
    """
    for value,name in ((temperature,'multistate temperature'),(boltzmann,'Boltzmann constant'),(tolerance,'MBAR tolerance')):_number(value,name,positive=True)
    max_iterations=_positive_integer(max_iterations,'MBAR max_iterations');max_states=_positive_integer(max_states,'MBAR max_states');max_samples=_positive_integer(max_samples,'MBAR max_samples');max_values=_positive_integer(max_values,'MBAR max_values');rows=_bounded(reduced_potentials,max_states,'MBAR states');k=len(rows)
    if k<2:raise ValueError('MBAR requires at least two states')
    if type(reference) is not int or not 0<=reference<k:raise ValueError('MBAR reference must identify a state')
    counts=_bounded(sample_counts,max_states,'MBAR sample counts')
    if len(counts)!=k or any(isinstance(value,bool) or not isinstance(value,Integral) or value<0 for value in counts):raise ValueError('MBAR requires one nonnegative integer count per state')
    counts=tuple(map(int,counts));n=sum(counts)
    if not n or n>max_samples or k*n>max_values:raise ValueError('MBAR sample or value count exceeds configured limit, or is zero')
    rows=tuple(_bounded(row,n,'MBAR row samples') for row in rows)
    if any(len(row)!=n for row in rows):raise ValueError('MBAR rows must match the total sample count')
    for row in rows:
        for value in row:_number(value,'MBAR reduced potential')
    with localcontext() as ctx:
        ctx.prec=120
        largest=max(abs(Decimal(float(value))) for row in rows for value in row);magnitude=max(0,largest.adjusted()) if largest else 0;target=Decimal(float(tolerance));precision=max(120+magnitude,80+magnitude-target.adjusted())
    with localcontext() as ctx:
        ctx.prec=precision
        def decimal(value):return Decimal(value.numerator)/Decimal(value.denominator)
        def exponential(value):return value.exp() if value>=-10000 else Decimal(0)
        def log_sum(values):
            largest=max(values);return largest+sum((exponential(value-largest) for value in values),Decimal(0)).ln()
        def reduced():return tuple(tuple(decimal(Fraction(float(value))-Fraction(float(base))) for value,base in zip(row,rows[reference])) for row in rows)
        u=reduced();sampled=tuple(i for i,count in enumerate(counts) if count);anchor=sampled[0];logs={i:Decimal(counts[i]).ln() for i in sampled};kt=Fraction(float(temperature))*Fraction(float(boltzmann))
        def denominators(f):return tuple(log_sum(tuple(logs[i]+f[i]-u[i][j] for i in sampled)) for j in range(n))
        def update(f):
            den=denominators(f);values=tuple(-log_sum(tuple(-u[i][j]-den[j] for j in range(n))) for i in range(k));return tuple(value-values[anchor] for value in values)
        def result(f,iteration,residual):
            f=tuple(value-f[reference] for value in f)
            return MultistateFreeEnergy(tuple(_finite(value) for value in f),tuple(_finite(value*decimal(kt)) for value in f),counts,reference,iteration,_finite(residual),float(temperature),float(boltzmann))
        f=(Decimal(0),)*k
        if len(sampled)==1:return result(update(f),1,Decimal(0))
        if len(sampled)==2:
            # Sorting by the one-coordinate logit puts likely members inside
            # the count-sized block. Balance incoming probabilities against
            # outgoing complements in logs, never sum probabilities minus N.
            i=sampled[1];x=sorted(u[i][j]-u[anchor][j]+logs[anchor]-logs[i] for j in range(n));inside=x[:counts[i]];outside=x[counts[i]:];offset=(Decimal(counts[i])/Decimal(n-counts[i])).ln();low=x[0]+offset;high=x[-1]+offset
            def log_accept(value):return -value-(1+exponential(-value)).ln() if value>=0 else -(1+exponential(value)).ln()
            for iteration in range(1,max_iterations+1):
                middle=(low+high)/2;balance=log_sum(tuple(log_accept(value-middle) for value in outside))-log_sum(tuple(log_accept(middle-value) for value in inside))
                if not balance or high-low<=2*target:
                    f=list(f);f[i]=middle;return result(update(tuple(f)),iteration,Decimal(0) if not balance else (high-low)/2)
                if balance>0:high=middle
                else:low=middle
            raise ValueError('multistate free energy did not converge within max_iterations')
        def certificate(f):
            size=len(sampled);probabilities=[[] for _ in sampled];complements=[[] for _ in sampled];weights=[[Decimal(0)]*size for _ in sampled]
            for column in range(n):
                a=tuple(logs[i]+f[i]-u[i][column] for i in sampled);largest=max(a);w=tuple(exponential(value-largest) for value in a);total=sum(w,Decimal(0))
                for i in range(size):
                    probabilities[i].append(w[i]/total);complements[i].append(sum((value for j,value in enumerate(w) if j!=i),Decimal(0))/total)
                    for j in range(i):weights[i][j]+=w[i]*w[j]/(total*total)
            for i in range(size):
                for j in range(i):weights[j][i]=weights[i][j]
            # The Hessian is a graph Laplacian. A connection smaller than
            # available arithmetic resolution cannot certify relative offsets
            # between sampled components, even when fixed-point updates vanish.
            scale=max(magnitude,max((abs(value).adjusted() for value in f if value),default=0));threshold=Decimal(10)**(scale-ctx.prec+40)/target;seen={0};pending=[0]
            while pending:
                i=pending.pop()
                for j in range(size):
                    if j not in seen and weights[i][j]/min(counts[sampled[i]],counts[sampled[j]])>threshold:seen.add(j);pending.append(j)
            if len(seen)!=size:return None
            gradient=[]
            for i in range(1,size):
                order=sorted(range(n),key=probabilities[i].__getitem__,reverse=True);chosen=counts[sampled[i]];gradient.append(sum((probabilities[i][j] for j in order[chosen:]),Decimal(0))-sum((complements[i][j] for j in order[:chosen]),Decimal(0)))
            matrix=[[sum(weights[i],Decimal(0)) if i==j else -weights[i][j] for j in range(1,size)] for i in range(1,size)]
            for i in range(size-1):
                pivot=max(range(i,size-1),key=lambda j:abs(matrix[j][i]))
                if not matrix[pivot][i]:return None
                matrix[i],matrix[pivot]=matrix[pivot],matrix[i];gradient[i],gradient[pivot]=gradient[pivot],gradient[i]
                for j in range(i+1,size-1):
                    factor=matrix[j][i]/matrix[i][i]
                    for column in range(i+1,size-1):matrix[j][column]-=factor*matrix[i][column]
                    gradient[j]-=factor*gradient[i]
            correction=[Decimal(0)]*(size-1)
            for i in range(size-2,-1,-1):correction[i]=(gradient[i]-sum((matrix[i][j]*correction[j] for j in range(i+1,size-1)),Decimal(0)))/matrix[i][i]
            return correction
        for iteration in range(1,max_iterations+1):
            new=update(f);residual=max(abs(new[i]-f[i]) for i in sampled);f=new
            if residual<=target or iteration%8==0:
                correction=certificate(f)
                if correction is None:
                    if ctx.prec>=max(2048,precision):raise ValueError('MBAR sampled-state overlap cannot be resolved reliably within the precision limit')
                    ctx.prec=min(max(2048,precision),2*ctx.prec);u=reduced();logs={i:Decimal(counts[i]).ln() for i in sampled};continue
                residual=max(map(abs,correction))
                if residual<=target:return result(update(f),iteration,residual)
                damping=min(Decimal(1),Decimal(10)/residual);f=list(f)
                for i,step in zip(sampled[1:],correction):f[i]-=damping*step
                f=tuple(f)
    raise ValueError('multistate free energy did not converge within max_iterations')

"""Deterministic constrained minimization of nonlinear atomic charge energies."""

from math import fsum,isfinite,sqrt

from .qeq import ChargeSolution


def _dot(a,b):
    return fsum(x*y for x,y in zip(a,b))


def _cholesky(matrix):
    n=len(matrix)
    lower=[[0.]*n for _ in range(n)]
    threshold=2e-11*max(abs(matrix[i][i]) for i in range(n))
    for i in range(n):
        for j in range(i+1):
            v=matrix[i][j]-fsum(lower[i][k]*lower[j][k] for k in range(j))
            if i==j:
                if not isfinite(v) or v<=threshold:
                    raise ValueError('nonlinear charge stationary point is not a stable minimum')
                lower[i][j]=sqrt(v)
            else:
                lower[i][j]=v/lower[j][j]
    return lower


def _solve(lower,rhs):
    n=len(rhs);y=[0.]*n;x=[0.]*n
    for i in range(n):y[i]=(rhs[i]-fsum(lower[i][j]*y[j] for j in range(i)))/lower[i][i]
    for i in reversed(range(n)):x[i]=(y[i]-fsum(lower[j][i]*x[j] for j in range(i+1,n)))/lower[i][i]
    return x


def minimize_charges(callback,initial,indices,total_charge,tolerance,max_iterations):
    """Minimize an analytic energy/gradient with a fixed selected charge sum.

    Selected charges start uniformly, independently of previous solver state.
    Other initial charges remain fixed. BFGS uses analytic charge gradients;
    local Newton refinement and curvature checks difference those gradients,
    never the Cartesian force. No optional array package is required.
    """
    charges=list(initial);indices=tuple(indices)
    if not indices:
        if total_charge:
            raise ValueError('a nonzero total charge requires selected charge sites')
        return ChargeSolution(tuple(charges),0,0.,0.)
    count=len(indices);last=indices[-1];dimension=count-1
    z=[total_charge/count]*dimension

    def measure(values):
        q=list(charges)
        for i,v in zip(indices[:-1],values):q[i]=v
        q[last]=total_charge-fsum(values)
        q[last]+=total_charge-fsum(q[i] for i in indices)
        energy,gradient=callback(tuple(q))
        if len(gradient)!=len(q) or not isfinite(energy) or not all(map(isfinite,gradient)):
            raise ValueError('nonlinear charge energy or gradient exceeds the finite range')
        selected=[gradient[i] for i in indices]
        mean=fsum(selected)/count
        return energy,[v-selected[-1] for v in selected[:-1]],max(abs(v-mean) for v in selected),mean,q

    def curvature(values):
        columns=[]
        for j,x in enumerate(values):
            h=1e-5*max(1.,abs(x))
            plus,minus=list(values),list(values)
            plus[j]+=h;minus[j]-=h
            gp,gm=measure(plus)[1],measure(minus)[1]
            columns.append([(a-b)/(2*h) for a,b in zip(gp,gm)])
        return [[.5*(columns[j][i]+columns[i][j]) for j in range(dimension)] for i in range(dimension)]

    current=measure(z)
    inverse=[[float(i==j) for j in range(dimension)] for i in range(dimension)]
    for iteration in range(max_iterations+1):
        energy,gradient,residual,mean,q=current
        if residual<=tolerance:
            if dimension:_cholesky(curvature(z))
            return ChargeSolution(tuple(q),iteration,residual,mean)
        if iteration==max_iterations:break
        direction=[-_dot(row,gradient) for row in inverse]
        if residual<1e-5:
            try:direction=[-x for x in _solve(_cholesky(curvature(z)),gradient)]
            except ValueError:pass
        if not all(map(isfinite,direction)) or _dot(direction,gradient)>=0:
            direction=[-x for x in gradient]
            inverse=[[float(i==j) for j in range(dimension)] for i in range(dimension)]
        largest=max(max(map(abs,direction)),abs(fsum(direction)))
        if largest>.5:direction=[x*(.5/largest) for x in direction]
        slope=_dot(gradient,direction)
        scale=1.;accepted=None
        # A constrained energy may nearly cancel while its chemical
        # potential and individual charge contributions remain large.
        charge_work=(abs(mean)+residual)*fsum(abs(q[i]) for i in indices)
        allowance=64*2.220446049250313e-16*max(1e-300,abs(energy),abs(slope),charge_work)
        for _ in range(60):
            candidate=[x+scale*d for x,d in zip(z,direction)]
            if candidate==z:break
            try:trial=measure(candidate)
            except (ArithmeticError,ValueError):trial=None
            if trial is not None and (trial[0]<=energy+1e-4*scale*slope or
                (trial[0]<=energy+allowance and trial[2]<residual)):
                accepted=candidate,trial
                break
            scale*=.5
        if accepted is None:
            raise ValueError('nonlinear charge minimization could not reduce its residual '+format(residual,'.5g')+
                ' after '+str(iteration)+' iterations')
        candidate,trial=accepted
        step=[a-b for a,b in zip(candidate,z)]
        change=[a-b for a,b in zip(trial[1],gradient)]
        product=_dot(step,change)
        if product>1e-14*sqrt(_dot(step,step)*_dot(change,change)) and product>0:
            hy=[_dot(row,change) for row in inverse]
            factor=(1+_dot(change,hy)/product)/product
            inverse=[[inverse[i][j]+factor*step[i]*step[j]-(hy[i]*step[j]+step[i]*hy[j])/product
                      for j in range(dimension)] for i in range(dimension)]
        z,current=candidate,trial
    raise ValueError('nonlinear charge minimization did not converge; residual '+format(current[2],'.5g'))

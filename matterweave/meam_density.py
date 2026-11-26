"""Screened MEAM angular densities and their analytic energy gradients."""

from math import exp, log, sqrt

from .meam_reference import _COORDINATION,cutoff,gamma_function,shape


class _Node:
    """Local scalar differentiation, limited to one atom's density moments."""

    __slots__ = ('value','parents','gradient','tape')

    def __init__(self,value,tape,parents=()):
        self.value,self.parents,self.gradient,self.tape = value,parents,0.,tape
        tape.append(self)

    def unary(self,value,derivative):
        return _Node(value,self.tape,((self,derivative),))

    def __add__(self,other):
        if isinstance(other,_Node):
            return _Node(self.value+other.value,self.tape,((self,1.),(other,1.)))
        return self.unary(self.value+other,1.)

    __radd__ = __add__

    def __neg__(self):
        return self.unary(-self.value,-1.)

    def __sub__(self,other):
        return self+-other

    def __rsub__(self,other):
        return -self+other

    def __mul__(self,other):
        if isinstance(other,_Node):
            return _Node(self.value*other.value,self.tape,((self,other.value),(other,self.value)))
        return self.unary(self.value*other,other)

    __rmul__ = __mul__

    def __truediv__(self,other):
        if isinstance(other,_Node):
            return _Node(self.value/other.value,self.tape,
                         ((self,1./other.value),(other,-self.value/(other.value*other.value))))
        return self*(1./other)


def _g(node,ibar,smooth):
    gamma = node.value
    value = gamma_function(gamma,ibar,smooth)
    if ibar in (0,4) and gamma < -smooth/(smooth+1.):
        derivative = -smooth*value/(2.*gamma)
    elif ibar in (0,4,-5):
        if value == 0.:
            raise ValueError('MEAM angular density has a singular derivative at gamma = -1')
        derivative = 1./(2.*abs(value))
    elif ibar == 1:
        derivative = value/2.
    else:
        derivative = value*(2.-value)/2.
    return node.unary(value,derivative)


def embedding_gradient(parameters,element,values):
    p,a = parameters,element
    if values[0] == 0.:
        return 0.,[0.]*len(values)
    tape = []
    x = [_Node(v,tape) for v in values]
    def invariants(x):
        return [sum(v*v for v in x[2:5]),
        sum(w*v*v for w,v in zip((1,2,2,1,2,1),x[5:11]))-x[1]*x[1]/3.,
        sum(w*v*v for w,v in zip((1,3,3,3,6,3,1,3,3,1),x[11:21]))-.6*sum(v*v for v in x[21:24])]
    angular = invariants(x)
    if p.multistate:
        minus = invariants([x[0]]+x[24:47])
        angular = [v-w for v,w in zip(angular,minus)]
        t = x[47:50]
    elif p.flags['ialloy'] == 2:
        t = [_Node(v,tape) for v in p.t[a]]
    elif p.flags['ialloy'] == 1:
        t = [x[24+k]/x[27+k] if abs(x[27+k].value) >= 1e-20 else _Node(0.,tape) for k in range(3)]
    else:
        t = [v/x[0] for v in x[24:27]]
    gamma = (sum(angular) if p.multistate else sum(v*w for v,w in zip(t,angular)))/(x[0]*x[0])
    rho = x[0]*_g(gamma,p.ibar[a],p.flags['gsmooth_factor'])
    z = _COORDINATION[p.p('lattce',a,a)]
    if p.flags['mixture_ref_t']:
        background = p.rho0[a]*z
        if p.ibar[a] > 0:
            reference = sum(v*w for v,w in zip(t,shape(p.p('lattce',a,a),p.p('theta',a,a))))/(z*z)
            background = background*_g(reference,p.ibar[a],p.flags['gsmooth_factor'])
    elif p.flags['bkgd_dyn']:
        background = p.rho0[a]*z
    else:
        background = p.reference[a]
    rho = rho/background
    amplitude = p.amplitude[a]*p.p('Ec',a,a)
    if rho.value > 0.:
        result = amplitude*rho*rho.unary(log(rho.value),1./rho.value)
    elif p.flags['emb_lin_neg']:
        result = -amplitude*rho
    else:
        return 0.,[0.]*len(values)
    result.gradient = 1.
    for node in reversed(tape):
        for parent,derivative in node.parents:
            parent.gradient += node.gradient*derivative
    return result.value,[node.gradient for node in x]


_SECOND = tuple((a,b) for a in range(3) for b in range(a,3))
_THIRD = tuple((a,b,c) for a in range(3) for b in range(a,3) for c in range(b,3))


def features(parameters,element):
    p,a = parameters,element
    result = [(0,(),1.),(2,(),1.)]
    result += [(1,(axis,),1.) for axis in range(3)]
    result += [(2,axes,1.) for axes in _SECOND]
    result += [(3,axes,1.) for axes in _THIRD]
    result += [(3,(axis,),1.) for axis in range(3)]
    if p.multistate:
        angular = result[1:]
        result = [(k,axes,scale*(p.t[a][k-1] if k else 1.)) for k,axes,scale in result]
        result += [(k+3,axes,scale*p.t_m[a][k-1]) for k,axes,scale in angular]
        result += [(0,(),t) for t in p.t[a]]
        return tuple(result)
    result += [(0,(),t if p.flags['ialloy'] != 2 else 0.) for t in p.t[a]]
    result += [(0,(),t*t if p.flags['ialloy'] == 1 else 0.) for t in p.t[a]]
    if p.flags['ialloy'] == 1:
        result = [(k,axes,scale*(p.t[a][k-1] if k else 1.)) for k,axes,scale in result]
    return tuple(result)


def contribution(parameters,element,vector,r,terms):
    p,a = parameters,element
    u = tuple(x/r for x in vector)
    radial = p.radial(r,a)
    values,gradients = [],[]
    for k,axes,scale in terms:
        monomial = 1.
        for axis in axes:
            monomial *= u[axis]
        partial = [0.,0.,0.]
        for index,axis in enumerate(axes):
            derivative = 1.
            for other,component in enumerate(axes):
                if index != other:
                    derivative *= u[component]
            partial[axis] += derivative
        projected = sum(x*y for x,y in zip(u,partial))
        value = radial[k]*scale*monomial
        gradients.append(tuple(radial[k]*scale*((partial[c]-u[c]*projected)/r
                              -p.decay(a,k)*monomial*u[c]) for c in range(3)))
        values.append(value)
    return values,gradients


def screening(parameters,a,b,i,j,vector,squared,neighbors,types):
    """Return S and gradients on center-to-neighbor vectors, including screeners."""
    p = parameters
    r = sqrt(squared)
    fc,dfc = cutoff((p.flags['rc']-r)/p.flags['delr'])
    if fc == 0.:
        return 0.,()
    product = 1.
    direct = [0.,0.,0.]
    triples = []
    bound = p.bounds[a][b]*squared
    for k,v,rik2 in neighbors[i]:
        if k == j or rik2 > bound:
            continue
        w = tuple(x-y for x,y in zip(v,vector))
        rjk2 = sum(x*x for x in w)
        if rjk2 > bound:
            continue
        x,y = rik2/squared,rjk2/squared
        h = 1.-(x-y)**2
        if h <= 0.:
            continue
        c = 1.+2.*(x+y-1.)/h
        low,high = p.cmin[a][b][types[k]],p.cmax[a][b][types[k]]
        s,ds = cutoff((c-low)/(high-low))
        if s == 0.:
            return 0.,()
        if ds == 0.:
            continue
        product *= s
        dx = 2./h+4.*(x+y-1.)*(x-y)/(h*h)
        dy = 2./h-4.*(x+y-1.)*(x-y)/(h*h)
        ga,gb,gd = -(x*dx+y*dy)/squared,dx/squared,dy/squared
        ratio = ds/(s*(high-low))
        for axis in range(3):
            direct[axis] += ratio*(2.*ga*vector[axis]-2.*gd*w[axis])
        other = tuple(ratio*(2.*gb*v[axis]+2.*gd*w[axis]) for axis in range(3))
        triples.append((k,v,other))
    value = product*fc
    direct = tuple(value*direct[c]-product*dfc/p.flags['delr']*vector[c]/r for c in range(3))
    gradients = [(j,vector,direct)]
    gradients += [(k,v,tuple(value*x for x in gradient)) for k,v,gradient in triples]
    return value,gradients

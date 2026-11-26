"""Conventional MEAM reference structures and Rose-derived pair tables."""

from math import cos, exp, isfinite, log, pi, sin, sqrt


_COORDINATION = dict(fcc=12,bcc=8,hcp=12,dia=4,dia3=4,dim=1,b1=6,
                     sc=6,c11=10,l12=12,b2=8,ch4=4,lin=2,zig=2,tri=2)
_GLOBAL = dict(rc=4.,delr=.1,gsmooth_factor=99.,augt1=1,ialloy=0,
               mixture_ref_t=0,erose_form=0,emb_lin_neg=0,bkgd_dyn=0)
_PAIR = dict(Ec=0.,alpha=0.,delta=0.,re=0.,lattce='fcc',attrac=0.,
             repuls=0.,nn2=0,zbl=1,theta=180.)


def cutoff(x):
    if x <= 0.:
        return 0.,0.
    if x >= 1.:
        return 1.,0.
    a = 1.-x
    b = 1.-a**4
    return b*b,8.*b*a**3


def shape(lattice,theta=180.):
    if lattice in ('fcc','bcc','b1','b2','sc'):
        return (0.,0.,0.)
    if lattice == 'hcp':
        return (0.,0.,1./3.)
    if lattice in ('dia','dia3','ch4'):
        return (0.,0.,32./9.)
    if lattice == 'dim':
        return (1.,2./3.,.4)
    if lattice == 'lin':
        return (0.,8./3.,0.)
    if lattice in ('zig','tri'):
        s,c = sin(theta*pi/360.),cos(theta*pi/360.)
        first = 4*c*c
        return first,4*(c**4+s**4-1./3.),4*c*c*(3*s**4+c**4)-.6*first
    raise ValueError('MEAM element reference lattice has no defined shape factors')


def gamma_function(gamma,ibar,smooth):
    if ibar in (0,4):
        switch = -smooth/(smooth+1.)
        if gamma < switch:
            return sqrt((switch/gamma)**smooth/(smooth+1.))
        return sqrt(1.+gamma)
    if ibar == 1:
        return exp(gamma/2.)
    if ibar == 3:
        # This form also has a finite limit for very negative gamma.
        if gamma < 0.:
            e = exp(gamma)
            return 2.*e/(1.+e)
        return 2./(1.+exp(-gamma))
    if ibar == -5:
        return sqrt(1.+gamma) if gamma >= -1. else -sqrt(-1.-gamma)
    raise ValueError('MEAM supports ibar -5, 0, 1, 3 and 4')


class _PairTable:
    def __init__(self,values,spacing):
        self.values,self.spacing = tuple(values),spacing
        v = self.values
        slopes = [v[1]-v[0],.5*(v[2]-v[0])]
        slopes += [(v[i-2]-v[i+2]+8.*(v[i+1]-v[i-1]))/12. for i in range(2,len(v)-2)]
        slopes += [.5*(v[-1]-v[-3]),0.]
        self.slopes = tuple(slopes)

    def at(self,r):
        x = r/self.spacing
        i = min(int(x),len(self.values)-2)
        t = x-i
        lo,hi = self.values[i:i+2]
        a,b = self.slopes[i:i+2]
        c = 3.*(hi-lo)-2.*a-b
        d = a+b-2.*(hi-lo)
        return lo+t*(a+t*(c+t*d)),(a+t*(2.*c+3.*t*d))/self.spacing


class _Parameters:
    multistate = False

    def __init__(self,library,records):
        self.library = library
        self.n = n = len(library)
        self.flags = dict(_GLOBAL)
        if self.multistate:
            self.flags['ialloy'] = 1
        self.pairs = {name:[[value for _ in range(n)] for _ in range(n)] for name,value in _PAIR.items()}
        self.cmin = [[[2. for _ in range(n)] for _ in range(n)] for _ in range(n)]
        self.cmax = [[[2.8 for _ in range(n)] for _ in range(n)] for _ in range(n)]
        self.rho0 = [row[17] for row in library]
        self.beta = [row[6:10] for row in library]
        self.t = [list(row[14:17]) for row in library]
        self.ibar = [int(row[18]) for row in library]
        self.amplitude = [row[12] for row in library]
        for i,row in enumerate(library):
            lattice = row[1]
            if lattice in ('b1','b2','c11','l12'):
                raise ValueError('binary MEAM reference lattices belong in pair parameters, not element library entries')
            factor = dict(fcc=1./sqrt(2.),bcc=sqrt(3.)/2.,dia=sqrt(3.)/4.,dia3=sqrt(3.)/4.).get(lattice,1.)
            for name,value in (('lattce',lattice),('Ec',row[11]),('alpha',row[5]),('re',row[10]*factor)):
                self.pairs[name][i][i] = value
        for name,indices,value in records:
            if name in _GLOBAL:
                self.flags[name] = value
            elif name == 'rho0':
                self.rho0[indices[0]-1] = value
            elif name in ('Cmin','Cmax'):
                i,j,k = (v-1 for v in indices)
                (self.cmin if name == 'Cmin' else self.cmax)[i][j][k] = value
            else:
                i,j = (v-1 for v in indices)
                if name in ('nn2','zbl','theta'):
                    i,j = min(i,j),max(i,j)
                self.pairs[name][i][j] = value
        f = self.flags
        if self.multistate and f['ialloy'] != 1:
            raise ValueError('MS-MEAM requires ialloy = 1 for consistent energy and force density weights')
        if f['rc'] <= 0. or not 0. < f['delr'] <= f['rc'] or f['gsmooth_factor'] <= 0.:
            raise ValueError('MEAM requires positive rc and gsmooth_factor, and 0 < delr <= rc')
        for name,allowed in (('ialloy',(0,1,2)),('erose_form',(0,1,2)),('augt1',(0,1)),
                             ('mixture_ref_t',(0,1)),('emb_lin_neg',(0,1)),('bkgd_dyn',(0,1))):
            if f[name] not in allowed:
                raise ValueError('invalid MEAM '+name+' flag')
        for t in self.t:
            t[0] += f['augt1']*.6*t[2]
        for a in range(n):
            for b in range(a,n):
                if a != b:
                    lattice = self.p('lattce',a,b)
                    if abs(self.p('Ec',a,b)) < 1e-20:
                        ea,eb = self.p('Ec',a,a),self.p('Ec',b,b)
                        ec = (3.*ea+eb)/4. if lattice == 'l12' else (ea+eb)/2.
                        if lattice == 'c11':
                            ec = (2.*ea+eb)/3. if self.p('lattce',a,a) == 'dia' else (ea+2.*eb)/3.
                        self.pairs['Ec'][a][b] = ec-self.p('delta',a,b)
                    for name in ('alpha','re'):
                        if abs(self.p(name,a,b)) < 1e-20:
                            self.pairs[name][a][b] = (self.p(name,a,a)+self.p(name,b,b))/2.
                for name in ('Ec','alpha','re','lattce','nn2','theta'):
                    self.pairs[name][b][a] = self.pairs[name][a][b]
                for k in range(n):
                    self.cmin[b][a][k] = self.cmin[a][b][k]
                    self.cmax[b][a][k] = self.cmax[a][b][k]
                if self.p('re',a,b) <= 0. or self.p('alpha',a,b) <= 0. or self.p('Ec',a,b) <= 0.:
                    raise ValueError('MEAM reference distances, cohesive energies and alpha must be positive')
                if self.p('nn2',a,b) not in (0,1) or self.p('zbl',a,b) not in (0,1):
                    raise ValueError('MEAM nn2 and zbl must be 0 or 1')
                if not 0. < self.p('theta',a,b) <= 180.:
                    raise ValueError('MEAM reference theta must satisfy 0 < theta <= 180 degrees')
                if self.p('lattce',a,b) == 'c11' and self.p('nn2',a,b):
                    raise ValueError('MEAM c11 reference does not define a second-neighbor correction')
        if any(r <= 0. for r in self.rho0):
            raise ValueError('MEAM density scales must be positive')
        self.bounds = [[2.8**2/(4.*1.8) for _ in range(n)] for _ in range(n)]
        for a in range(n):
            for b in range(n):
                for k in range(n):
                    lo,hi = self.cmin[a][b][k],self.cmax[a][b][k]
                    if hi <= lo or hi <= 0.:
                        raise ValueError('MEAM screening requires Cmax > Cmin and Cmax > 0')
                    # Along the screening ellipse rik^2/rij^2 is
                    # t^2+C*t*(1-t), 0 <= t <= 1. Its maximum is 1
                    # when C <= 2, avoiding the removable bound singularity
                    # at C = 1 present in the conventional implementation.
                    bound = hi*hi/(4.*(hi-1.)) if hi > 2. else 1.
                    self.bounds[a][b] = max(self.bounds[a][b],bound)
        self.reference = []
        for a in range(n):
            z = _COORDINATION[self.p('lattce',a,a)]
            density = self.rho0[a]*z
            if self.p('nn2',a,a):
                z2,ratio,s = self.second(a,a,a,a,a)
                density += self.rho0[a]*z2*s*exp(-self.beta[a][0]*(ratio-1.))
            weights = shape(self.p('lattce',a,a),self.p('theta',a,a))
            gamma = sum(t*w for t,w in zip(self.t[a],weights))/(z*z)
            g = self.g(gamma,a) if self.ibar[a] > 0 else 1.
            background = density*g
            if background <= 0. or not isfinite(background):
                raise ValueError('MEAM reference background density must be finite and positive')
            self.reference.append(background)
        spacing = 1.1*f['rc']/1000.
        self.tables = {(a,b):_PairTable([self.table_value(i*spacing,a,b) for i in range(1000)],spacing)
                       for a in range(n) for b in range(a,n)}
        if any(not isfinite(v) for table in self.tables.values() for v in table.values):
            raise ValueError('MEAM pair tables exceed the finite range')

    def p(self,name,a,b):
        return self.pairs[name][a][b]

    def g(self,gamma,a):
        return gamma_function(gamma,self.ibar[a],self.flags['gsmooth_factor'])

    def s(self,c,a,b,k):
        return cutoff((c-self.cmin[a][b][k])/(self.cmax[a][b][k]-self.cmin[a][b][k]))[0]

    def second(self,a,b,i,j,k,theta=None):
        lattice = self.p('lattce',a,b)
        if lattice in ('dim','ch4','lin'):
            return 0,1.,0.
        if lattice in ('fcc','hcp','l12'):
            z,ratio,number = 6,sqrt(2.),4
        elif lattice in ('bcc','b2'):
            z,ratio,number = 6,2./sqrt(3.),4
        elif lattice in ('b1','sc'):
            z,ratio,number = 12,sqrt(2.),2
        elif lattice in ('dia','dia3'):
            z,ratio,number = 12,sqrt((8. if lattice == 'dia' else 11.)/3.),(1 if lattice == 'dia' else 4)
        elif lattice in ('tri','zig'):
            angle = self.p('theta',a,b) if theta is None else theta
            z,ratio,number = (1 if lattice == 'tri' else 2),2.*sin(angle*pi/360.),(2 if lattice == 'tri' else 1)
        else:
            raise ValueError('MEAM reference does not define second neighbors')
        c = 1. if lattice == 'dia3' else 4./ratio**2-1.
        return z,ratio,self.s(c,i,j,k)**number

    def radial(self,r,a):
        scaled = r/self.p('re',a,a)-1.
        return [self.rho0[a]*exp(-beta*scaled) for beta in self.beta[a]]

    def decay(self,a,k):
        return self.beta[a][k]/self.p('re',a,a)

    def reference_radial(self,r,a):
        return self.radial(r,a)

    def background(self,a,t):
        z = _COORDINATION[self.p('lattce',a,a)]
        if self.flags['mixture_ref_t']:
            gamma = sum(x*y for x,y in zip(t,shape(self.p('lattce',a,a),self.p('theta',a,a))))/(z*z)
            return self.rho0[a]*z*(self.g(gamma,a) if self.ibar[a] > 0 else 1.)
        return self.rho0[a]*z if self.flags['bkgd_dyn'] else self.reference[a]

    def embedding(self,rho,a):
        scale = self.amplitude[a]*self.p('Ec',a,a)
        if rho > 0.:
            return scale*rho*log(rho)
        return -scale*rho if self.flags['emb_lin_neg'] else 0.

    def rose(self,r,a,b):
        if r <= 0.:
            return 0.
        x = r/self.p('re',a,b)
        scaled = self.p('alpha',a,b)*(x-1.)
        attrac,repuls = self.p('attrac',a,b),self.p('repuls',a,b)
        cubic = attrac if scaled >= 0. else repuls
        form = self.flags['erose_form']
        if form == 1:
            cubic = -attrac+repuls/r
        elif form == 0:
            cubic /= x
        return -self.p('Ec',a,b)*(1.+scaled+cubic*scaled**3)*exp(-scaled)

    def density_moments(self,a,b,ra,rb,*,weighted=False):
        lattice = self.p('lattce',a,b)
        z = _COORDINATION[lattice]
        if lattice == 'c11':
            first,second = ra[:],rb[:]
        elif lattice == 'l12':
            first,second = [8*ra[0]+4*rb[0],0.,0.,0.],[12*ra[0],0.,0.,0.]
            if self.flags['ialloy'] == 1 and not weighted:
                value = 8./3.*(ra[2]*self.t[a][1]-rb[2]*self.t[b][1])**2
                denom = 8*ra[0]*self.t[a][1]**2+4*rb[0]*self.t[b][1]**2
                first[2] = value*first[0]/denom if denom > 0. else value
            else:
                first[2] = 8./3.*(ra[2]-rb[2])**2
        else:
            sa = shape(lattice,self.p('theta',a,b))
            sb = shape('dim') if lattice == 'ch4' else sa
            if lattice == 'tri':
                sa = shape('dim')
            first = [rb[0]*(1 if lattice == 'tri' else z)]+[s*rho*rho for s,rho in zip(sa,rb[1:])]
            second = [ra[0]*(1 if lattice == 'ch4' else z)]+[s*rho*rho for s,rho in zip(sb,ra[1:])]
        return first,second

    def densities(self,r,a,b):
        ra,rb = self.reference_radial(r,a),self.reference_radial(r,b)
        first,second = self.density_moments(a,b,ra,rb,weighted=self.multistate)
        lattice = self.p('lattce',a,b)
        if self.p('nn2',a,b):
            z2,ratio,s = self.second(a,b,a,a,b)
            if lattice == 'l12':
                sa = self.s(1.,a,a,a)**2*self.s(1.,a,a,b)**2
                sb = self.s(1.,b,b,a)**4
                first[0] += 6*sa*self.radial(r*ratio,a)[0]
                second[0] += 6*sb*self.radial(r*ratio,b)[0]
            else:
                first[0] += z2*s*self.radial(r*ratio,a)[0]
                _,_,s = self.second(a,b,b,b,a)
                second[0] += z2*s*self.radial(r*ratio,b)[0]
        return first,second,ra,rb

    def reference_gamma(self,density,t):
        return sum(x*y for x,y in zip(t,density[1:]))/density[0]**2 if density[0] >= 1e-14 else 0.

    def raw_pair(self,r,a,b):
        if abs(r) < 1e-20:
            return 0.
        first,second,ra,rb = self.densities(r,a,b)
        if first[0] <= 1e-14 and second[0] <= 1e-14:
            return 0.
        lattice = self.p('lattce',a,b)
        z = _COORDINATION[lattice]
        ta,tb = self.t[b],self.t[a]
        if self.flags['ialloy'] == 2:
            ta,tb = self.t[a],self.t[b]
        elif lattice == 'l12':
            denom = 8*ra[0]+4*rb[0]
            ta = [(8*ra[0]*x+4*rb[0]*y)/denom if denom > 0. else (2*x+y)/3.
                  for x,y in zip(self.t[a],self.t[b])]
        elif lattice == 'c11':
            ta = tb = [(x*first[0]+y*second[0])/(first[0]+second[0]) for x,y in zip(self.t[a],self.t[b])]
        if lattice == 'c11':
            if self.p('lattce',a,a) == 'dia':
                rhoa = sqrt((z/2.*(second[0]+first[0]))**2+ta[0]*(second[1]-first[1])**2
                            +ta[1]/6.*(second[2]+first[2])**2+121./40.*ta[2]*(second[3]-first[3])**2)
                rhob = sqrt((z*first[0])**2+2./3.*ta[1]*first[2]**2)
            else:
                rhob = sqrt((z/2.*(first[0]+second[0]))**2+tb[0]*(first[1]-second[1])**2
                            +tb[1]/6.*(first[2]+second[2])**2+121./40.*tb[2]*(first[3]-second[3])**2)
                rhoa = sqrt((z*second[0])**2+2./3.*tb[1]*second[2]**2)
        else:
            ga = self.reference_gamma(first,ta)
            gb = self.reference_gamma(second,tb)
            rhoa = first[0]*self.g(ga,a)/self.background(a,ta)
            rhob = second[0]*self.g(gb,b)/self.background(b,tb)
        fa,fb,eu = self.embedding(rhoa,a),self.embedding(rhob,b),self.rose(r,a,b)
        if lattice == 'c11':
            if self.p('lattce',a,a) == 'dia':
                return (3*eu-fb-2*fa-5*self.raw_pair(r,a,a))/z
            return (3*eu-fa-2*fb-5*self.raw_pair(r,b,b))/z
        if lattice == 'l12':
            z2,ratio,s = self.second(a,a,a,a,a,theta=self.p('theta',a,b))
            aa = self.raw_pair(r,a,a)+self.series(r,a,a,z2,ratio,s)
            return eu/3.-fa/4.-fb/12.-aa
        if lattice == 'ch4':
            return (5*eu-fa-4*fb)/4.
        value = (3*eu-2*fa-fb) if lattice == 'tri' else (2*eu-fa-fb)
        if lattice in ('zig','tri') and a != b:
            distance = 2.*sin(self.p('theta',a,b)*pi/360.)*r
            value -= 2./z*self.s(1.,a,a,b)*self.raw_pair(distance,a,a)
            if lattice == 'zig':
                value -= 2./z*self.s(1.,b,b,a)*self.raw_pair(distance,b,b)
        return value/z

    def series(self,r,a,b,z2,ratio,s):
        if s <= 0. or z2 == 0:
            return 0.
        factor = -z2*s/_COORDINATION[self.p('lattce',a,b)]
        value = 0.
        for n in range(1,11):
            term = factor**n*self.raw_pair(r*ratio**n,a,b)
            if abs(term) < 1e-20:
                break
            value += term
        return value

    def table_value(self,r,a,b):
        value = self.raw_pair(r,a,b)
        if self.p('nn2',a,b):
            z2,ratio,s = self.second(a,b,a,a,b)
            lattice = self.p('lattce',a,b)
            if lattice in ('b1','b2','l12','dia'):
                ra = r*ratio
                za,aa,sa = self.second(a,a,a,a,a)
                zb,ab,sb = self.second(b,b,b,b,b)
                phia = self.raw_pair(ra,a,a)+self.series(ra,a,a,za,aa,sa)
                phib = self.raw_pair(ra,b,b)+self.series(ra,b,b,zb,ab,sb)
                if lattice == 'l12':
                    value -= .75*self.s(1.,a,a,a)**2*self.s(1.,a,a,b)**2*phia+.25*self.s(1.,b,b,a)**4*phib
                else:
                    z = _COORDINATION[lattice]
                    _,_,sb = self.second(a,b,b,b,a)
                    value -= z2/(2.*z)*(s*phia+sb*phib)
            else:
                value += self.series(r,a,b,z2,ratio,s)
        if self.p('zbl',a,b):
            scaled = self.p('alpha',a,b)*(r/self.p('re',a,b)-1.)
            if scaled < -1.:
                za,zb = self.library[a][3],self.library[b][3]
                length = .4685/(za**.23+zb**.23)
                zbl = sum(c*exp(-d*r/length) for c,d in zip((.028171,.28022,.50986,.18175),(.20162,.40290,.94229,3.1998)))
                if r > 0.:
                    zbl *= 14.3997*za*zb/r
                fraction = cutoff((scaled+3.)/2.)[0]
                value = fraction*value+(1.-fraction)*zbl
        return value

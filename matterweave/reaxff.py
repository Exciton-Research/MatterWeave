"""Native ReaxFF with variational shielded charges and analytic reactive forces."""

from dataclasses import dataclass,replace
from math import fsum,isfinite,sqrt

from .core import Evaluation,particle_type
from .differentiation import reverse,value
from .neighbors import neighbor_pairs
from .potentials import _VirialPotential
from .pressure import _add_outer
from .qeq import ChargeEquilibration,ChargeSolution
from .reaxff_energy import COULOMB,POLARIZATION,Environment,taper
from .reaxff_parameters import Parameters,number,read_force_field,read_control_file
from .acks2 import ACKS2System
from .overlap_qeq import QTPIE,RelativeQEq,OverlapElectronegativity,read_gaussian_exponents


def _numeric_rows(rows):
    return tuple(tuple(number(x) for x in row) for row in rows)


@dataclass(frozen=True)
class ReaxFF(_VirialPotential):
    """Full reactive energy using a supplied ReaxFF force field.

    The force-field energy unit is kcal/mol and length is Angstrom. The
    optional energy_scale multiplies every energy, force and virial. Charges
    minimize this complete electrostatic energy at fixed total charge.
    """

    parameters: tuple
    atom_parameters: tuple
    bond_parameters: tuple
    off_diagonal: tuple
    angle_parameters: tuple
    torsion_parameters: tuple
    hydrogen_bond_parameters: tuple = ()
    type_elements: tuple = ()
    bond_cutoff: float = 5.
    hbond_cutoff: float = 7.5
    angle_cutoff: float = .001
    angle_product_cutoff: float = .00001
    bond_graph_cutoff: float = .3
    total_charge: float = 0.
    tolerance: float = 1e-11
    max_iterations: int = 500
    equilibrate_charges: bool = True
    enobonds: bool = True
    lgvdw: bool = False
    energy_scale: float = 1.
    charge_method: str = 'qeq'
    gaussian_exponents: tuple = ()
    field: tuple = (0.,0.,0.)
    field_scale: float = 1.

    equilibrates_charges = True
    uses_charges = True

    def __post_init__(self):
        if self.charge_method not in ('qeq','acks2','qtpie','qeq_relative'):
            raise ValueError('ReaxFF charge_method must be qeq, acks2, qtpie or qeq_relative')
        for flag in ('equilibrate_charges','enobonds','lgvdw'):
            if type(getattr(self,flag)) is not bool:
                raise ValueError('ReaxFF '+flag+' must be true or false')
        normalized = dict(parameters=tuple(number(x) for x in self.parameters))
        normalized['atom_parameters'] = tuple((row[0].upper(),)+tuple(number(x) for x in row[1:])
            if row and isinstance(row[0],str) else () for row in self.atom_parameters)
        for key in ('bond_parameters','off_diagonal','angle_parameters','torsion_parameters','hydrogen_bond_parameters'):
            normalized[key] = _numeric_rows(getattr(self,key))
        p = Parameters(normalized['parameters'],normalized['atom_parameters'],normalized['bond_parameters'],
            normalized['off_diagonal'],normalized['angle_parameters'],normalized['torsion_parameters'],
            normalized['hydrogen_bond_parameters'],self.lgvdw)
        for key in ('bond_cutoff','hbond_cutoff','angle_cutoff','angle_product_cutoff','bond_graph_cutoff','total_charge','tolerance','energy_scale'):
            normalized[key] = x = number(getattr(self,key))
            if key != 'total_charge' and (x < 0. or (key not in ('hbond_cutoff','bond_graph_cutoff') and x == 0.)):
                raise ValueError('ReaxFF '+key+' must be positive'+(' or zero' if key == 'hbond_cutoff' else ''))
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError('ReaxFF max_iterations must be a positive integer')
        mapping = tuple(self.type_elements) or tuple(enumerate(p.elements,1))
        labels,canonical = {},[]
        for label,element in mapping:
            label = particle_type(label)
            if element == 'NULL':
                element = None
            if isinstance(element,str):
                element = element.upper()
            if label in labels or (element is not None and element not in p.elements):
                raise ValueError('ReaxFF types must map distinctly to force-field elements or NULL')
            labels[label] = p.elements.index(element) if element is not None else None
            canonical.append((label,element))
        if not any(a is not None for a in labels.values()):
            raise ValueError('ReaxFF requires an included force-field element mapping')
        normalized.update(type_elements=tuple(canonical),elements=p.elements,masses=tuple(a['mass'] for a in p.atoms),
                          _parameters=p,_labels=labels,cutoff=p.g[12])
        for key,x in normalized.items():
            object.__setattr__(self,key,x)
        if self.charge_method == 'acks2':
            if self.total_charge != 0.:
                raise ValueError('ReaxFF ACKS2 requires neutral kinetic components and total_charge zero')
            if p.g[34] < 0. or any(not 0. <= p.atoms[a]['bcut_acks2'] <= self.cutoff for a in labels.values() if a is not None):
                raise ValueError('ReaxFF ACKS2 requires nonnegative softness and kinetic cutoffs within the nonbonded cutoff')
        for key in ('bond_cutoff','hbond_cutoff','angle_cutoff','angle_product_cutoff','enobonds','lgvdw','energy_scale'):
            setattr(p,key,getattr(self,key))
        coefficients = tuple((label,p.atoms[a]['chi'],p.atoms[a]['eta'],p.atoms[a]['gamma'])
                             for label,a in labels.items() if a is not None)
        solver = ChargeEquilibration(coefficients,cutoff=self.cutoff,method='shielded',coupling=COULOMB/POLARIZATION,
            total_charge=self.total_charge,tolerance=self.tolerance,max_iterations=self.max_iterations)
        object.__setattr__(self,'_solver',solver)
        if self.charge_method in ('qtpie','qeq_relative'):
            exponents = tuple(self.gaussian_exponents)
            for label,exponent in exponents:
                particle_type(label)
            lookup = dict(exponents)
            included = {label for label,a in labels.items() if a is not None}
            if len(lookup) != len(exponents) or set(lookup) != included:
                raise ValueError('ReaxFF Gaussian exponents must name every included type exactly once')
            cls = QTPIE if self.charge_method == 'qtpie' else RelativeQEq
            overlap = cls(tuple(row+(lookup[row[0]],) for row in coefficients),cutoff=self.cutoff,
                coupling=COULOMB/POLARIZATION,total_charge=self.total_charge,tolerance=self.tolerance,
                max_iterations=self.max_iterations,field=self.field,field_scale=self.field_scale)
            object.__setattr__(self,'gaussian_exponents',tuple((row[0],row[4]) for row in overlap.coefficients))
            object.__setattr__(self,'field',overlap.field)
            object.__setattr__(self,'field_scale',overlap.field_scale)
            object.__setattr__(self,'_overlap_model',overlap)
        else:
            from .core import vector
            if self.gaussian_exponents or any(vector(self.field)) or self.field_scale != 1.:
                raise ValueError('ReaxFF Gaussian exponents and relative-field options require qtpie or qeq_relative')
            object.__setattr__(self,'field',(0.,0.,0.))
            object.__setattr__(self,'gaussian_exponents',())

    @classmethod
    def from_file(cls,path,*,type_elements=(),lgvdw=False,control_file=None,gaussian_file=None,**options):
        rows = read_force_field(path,lgvdw)
        controls = read_control_file(control_file) if control_file is not None else {}
        controls.update(options)
        if gaussian_file is not None:
            if 'gaussian_exponents' in controls:
                raise ValueError('choose Gaussian exponent records or a Gaussian file')
            controls['gaussian_exponents'] = read_gaussian_exponents(gaussian_file)
        return cls(*rows,type_elements=type_elements,lgvdw=lgvdw,**controls)

    def _types(self,state):
        try:
            return [self._labels[t] for t in state.types]
        except KeyError as exc:
            raise ValueError('particle type has no ReaxFF element mapping') from exc

    def validate_companions(self,potentials):
        if any(p is not self and getattr(p,'uses_charges',False) for p in potentials):
            raise ValueError('ReaxFF includes its complete charge energy; remove additional charge-dependent models')

    def solve(self,state):
        labels = self._types(state)
        indices = [i for i,a in enumerate(labels) if a is not None]
        if not self.equilibrate_charges or not indices:
            return ChargeSolution(tuple(state.charges),0,0.,0.)
        if self.charge_method == 'acks2':
            return self._acks_system(state).solve(self.tolerance,self.max_iterations)
        p = self._parameters
        rows = [(p.atoms[a]['chi'],p.atoms[a]['eta'],p.atoms[a]['gamma']) if a is not None else (0.,1.,1.) for a in labels]
        overlap = self._overlap(state)
        if overlap is not None:
            rows = [(chi,)+row[1:] for chi,row in zip(overlap.effective,rows)]
        pairs = []
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            if labels[i] is None or labels[j] is None:
                continue
            r = sqrt(squared)
            gamma = p.pairs[labels[i]][labels[j]]['gamma']
            shield = (r**3+gamma)**(1./3.)
            coefficient = COULOMB/POLARIZATION*taper(p,r)[0]/shield
            pairs.append((i,j,delta,coefficient,0.))
        return self._solver._solve(state,rows,indices,pairs)

    def _acks_system(self,state):
        p = self._parameters
        rows = [tuple(p.atoms[a][key] for key in ('chi','eta','gamma','bcut_acks2')) if a is not None else None
                for a in self._types(state)]
        return ACKS2System(state,rows,p.g[34],self.cutoff,p.g[11],COULOMB/POLARIZATION)

    def _overlap(self,state):
        model = getattr(self,'_overlap_model',None)
        if model is None:
            return None
        lookup = {row[0]:row[1:] for row in model.coefficients}
        # NULL types neither contribute overlaps nor receive response energy.
        self._types(state)
        return OverlapElectronegativity(state,[lookup.get(t) for t in state.types],model.overlap_cutoff,
                                       model.relative,model.field,model.field_scale)

    def effective_electronegativities(self,state):
        overlap = self._overlap(state)
        if overlap is not None:
            return overlap.effective
        return tuple(self._parameters.atoms[a]['chi'] if a is not None else 0. for a in self._types(state))

    def _effective_potentials(self,state):
        if self.charge_method == 'acks2':
            return self._acks_system(state).auxiliary(state.charges,self.tolerance,self.max_iterations)
        return None

    def equilibrate(self,state):
        return self.solve(state).charges

    def _charge_functional(self,state,charges):
        if self.charge_method=='acks2':
            raise ValueError('this charge functional requires qeq, qtpie or qeq_relative response')
        if len(charges)!=len(state.ids):raise ValueError('ReaxFF charges must match the particle count')
        charges=tuple(number(q) for q in charges)
        labels=self._types(state);p=self._parameters
        effective=self.effective_electronegativities(state)
        gradient=[0.]*len(charges);terms=[]
        for i,a in enumerate(labels):
            if a is None:continue
            chi,eta=effective[i],p.atoms[a]['eta'];q=charges[i]
            terms.append(POLARIZATION*(chi*q+.5*eta*q*q))
            gradient[i]=POLARIZATION*(chi+eta*q)
        for i,j,delta,squared in neighbor_pairs(state,self.cutoff):
            if labels[i] is None or labels[j] is None:continue
            r=sqrt(squared);gamma=p.pairs[labels[i]][labels[j]]['gamma']
            coupling=COULOMB*taper(p,r)[0]/(r**3+gamma)**(1./3.)
            terms.append(coupling*charges[i]*charges[j])
            gradient[i]+=coupling*charges[j];gradient[j]+=coupling*charges[i]
        return self.energy_scale*fsum(terms),tuple(self.energy_scale*x for x in gradient)

    def charge_gradient(self,state,charges=None):
        """Derivative of the complete scaled QEq/QTPIE/relative charge energy."""
        return self._charge_functional(state,state.charges if charges is None else charges)[1]

    def evaluate_equilibrated(self,state,*,virial=False):
        tally = [0.]*6 if virial else None
        result = self._evaluate(state,tally)
        return replace(result,virial=tuple(tally)) if virial else result

    def evaluate(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)))

    def evaluate_with_virial(self,state):
        return self.evaluate_equilibrated(replace(state,charges=self.equilibrate(state)),virial=True)

    def energy_components(self,state):
        state = replace(state,charges=self.equilibrate(state))
        environment = Environment(state,self._types(state),self._parameters,self._effective_potentials(state))
        try:
            environment.energy()
            components = dict(environment.components)
            overlap = self._overlap(state)
            if overlap is not None:
                components['overlap_electronegativity'] = overlap.contribution(state.charges,
                    correction=True,energy_scale=POLARIZATION*self.energy_scale).energy
            return components
        finally:
            environment.tape.clear()

    def bond_orders(self,state,*,cutoff=None):
        threshold = self.bond_graph_cutoff if cutoff is None else number(cutoff)
        if threshold < 0.:
            raise ValueError('ReaxFF bond reporting cutoff must be nonnegative')
        environment = Environment(state,self._types(state),self._parameters)
        try:
            return tuple((state.ids[i],state.ids[j])+tuple(value(x) for x in orders)
                for (i,j),orders in environment.bonds.items() if i < j and value(orders[0]) >= threshold)
        finally:
            environment.tape.clear()

    def _evaluate(self,state,tally):
        environment = Environment(state,self._types(state),self._parameters,self._effective_potentials(state))
        try:
            energy = environment.energy()
            reverse(energy)
            forces = [[0.,0.,0.] for _ in state.ids]
            for i,j,delta,vector in environment.leaves:
                force = tuple(-x.gradient for x in vector)
                for axis in range(3):
                    forces[i][axis] += force[axis]
                    forces[j][axis] -= force[axis]
                if tally is not None:
                    _add_outer(tally,delta,force)
            total = value(energy)
            lower = None
            overlap = self._overlap(state)
            if overlap is not None:
                result = overlap.contribution(state.charges,correction=True,virial=tally is not None,
                                              energy_scale=POLARIZATION*self.energy_scale)
                total = fsum((total,result.energy))
                forces = [[a+b for a,b in zip(first,second)] for first,second in zip(forces,result.forces)]
                if tally is not None:
                    lower = tuple(a+b for a,b in zip(tally[3:],result.virial_lower))
                    tally[:] = [a+b for a,b in zip(tally,result.virial)]
            if not isfinite(total) or not all(isfinite(x) for row in forces for x in row):
                raise ValueError('ReaxFF energy or force exceeds the finite range')
            return Evaluation(total,tuple(map(tuple,forces)),charges=state.charges,virial_lower=lower)
        finally:
            # Nodes retain their tape. Break that reference cycle after the
            # force has been consumed instead of retaining whole dense graphs
            # until a later cyclic-garbage-collection pass.
            environment.tape.clear()

"""Restricted mathematical expressions and analytic first derivatives.

Python syntax trees are inspected as data; no input code is executed.
Only scalar numbers, named values, arithmetic and listed functions exist.
"""

import ast
import math


_UNARY = ('sqrt','exp','log','sin','cos','sec','csc','tan','cot','asin','acos','atan',
          'sinh','cosh','tanh','erf','erfc','abs','delta','step','floor','ceil','expm1','log1p')
_ARITY = dict.fromkeys(_UNARY,1)
_ARITY.update(min=2,max=2,select=3)
_PAIR_ARITY = dict(zbl=3)
_BINARY = {ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'div',ast.Pow:'pow'}


def _power(a,b,active_a,active_b):
    x,dx = a
    y,dy = b
    if x == 0. and not active_a and y > 0.:
        return 0.,0.
    if not active_b:
        value = math.pow(x,y)
        derivative = 0. if not active_a or y == 0. else y*math.pow(x,y-1.)*dx
        return value,derivative
    if x <= 0.:
        raise ValueError('a variable expression exponent requires a positive base')
    value = math.pow(x,y)
    return value,value*(dy*math.log(x)+y*dx/x)


def _function(op,args,active):
    x,dx = args[0]
    if op == 'zbl':
        zi,dzi=args[0];zj,dzj=args[1];r,dr=args[2]
        if zi<=0. or zj<=0. or r<=0.:
            raise ValueError('zbl requires positive nuclear charges and distance')
        if dzi or dzj:
            raise ValueError('zbl nuclear charges must be independent of pair distance')
        inverse=(zi**.23+zj**.23)/.46850
        terms=tuple(c*math.exp(-d*inverse*r) for c,d in
            ((.02817,.20162),(.28022,.40290),(.50986,.94229),(.18175,3.19980)))
        value=zi*zj/r*sum(reversed(terms))
        if not active:return value,0.
        slope=sum(-d*t for d,t in zip((.20162,.40290,.94229,3.19980),terms))
        return value,zi*zj/r*(inverse*slope-sum(terms)/r)*dr
    if op == 'min':
        return args[0] if x < args[1][0] else args[1]
    if op == 'max':
        return args[0] if x >= args[1][0] else args[1]
    if op == 'select':
        return args[1] if x != 0. else args[2]
    if op == 'abs':
        return abs(x),dx if x >= 0. else -dx
    if op == 'step':
        return float(x >= 0.),0.
    if op == 'delta':
        return float(x == 0.),0.
    if op in ('floor','ceil'):
        return float(getattr(math,op)(x)),0.
    if op in ('sec','csc','cot'):
        denominator = math.cos(x) if op == 'sec' else math.sin(x)
        if op == 'cot':
            return math.cos(x)/denominator,0. if not active else -dx/(denominator*denominator)
        value = 1./denominator
        slope = value*math.tan(x) if op == 'sec' else -value*math.cos(x)/denominator
        return value,0. if not active else slope*dx
    value = getattr(math,op)(x)
    if not active:
        return value,0.
    if op == 'sqrt':
        slope = .5/value
    elif op == 'exp':
        slope = value
    elif op == 'expm1':
        slope = math.exp(x)
    elif op == 'log':
        slope = 1./x
    elif op == 'log1p':
        slope = 1./(1.+x)
    elif op == 'sin':
        slope = math.cos(x)
    elif op == 'cos':
        slope = -math.sin(x)
    elif op == 'tan':
        slope = 1.+value*value
    elif op == 'asin':
        slope = 1./math.sqrt((1.-x)*(1.+x))
    elif op == 'acos':
        slope = -1./math.sqrt((1.-x)*(1.+x))
    elif op == 'atan':
        slope = 1./(1.+x*x)
    elif op == 'sinh':
        slope = math.cosh(x)
    elif op == 'cosh':
        slope = math.sinh(x)
    elif op == 'tanh':
        slope = (1.-value)*(1.+value)
    else:
        slope = 2./math.sqrt(math.pi)*math.exp(-x*x)*(1. if op == 'erf' else -1.)
    return value,slope*dx


class RadialExpression:
    """Compile an acyclic scalar formula into a fixed arithmetic sequence."""

    def __init__(self,expression,parameters=(),*,coordinate='r',inputs=(),pair_functions=False):
        if not isinstance(expression,str) or not expression.strip() or not expression.isascii():
            raise ValueError('expression must be a nonempty ASCII mathematical formula')
        if len(expression) > 32768:
            raise ValueError('expression exceeds 32768 characters')
        constants = dict(pi=math.pi,e=math.e);arity=dict(_ARITY)
        if pair_functions:arity.update(_PAIR_ARITY)
        if not isinstance(coordinate,str) or not coordinate.isidentifier() or coordinate in arity or coordinate in constants or coordinate == 'rc':
            raise ValueError('invalid expression coordinate name')
        reserved = set(constants)|{coordinate,'rc'}|set(arity)
        inputs=tuple(inputs)
        if (any(not isinstance(name,str) or not name.isidentifier() or not name.isascii() or name in reserved for name in inputs)
                or len(set(inputs))!=len(inputs)):
            raise ValueError('expression inputs require distinct valid names')
        reserved.update(inputs)
        normalized = []
        for row in parameters:
            if len(row) != 2:
                raise ValueError('expression parameters require name/value pairs')
            name,value = row
            if (not isinstance(name,str) or not name.isidentifier() or not name.isascii()
                    or name in reserved or name in constants or type(value) not in (int,float) or not math.isfinite(value)):
                raise ValueError('expression parameters need distinct names and finite numeric values')
            constants[name] = float(value)
            normalized.append((name,float(value)))
        self.parameters = tuple(normalized)
        parts = expression.split(';')
        if any(not part.strip() for part in parts):
            raise ValueError('expression definitions must not be empty')
        definitions = {}
        def parse(text):
            try:
                return ast.parse(text.strip().replace('^','**'),mode='eval').body
            except (SyntaxError,RecursionError) as exc:
                raise ValueError('invalid mathematical expression') from exc
        for part in parts[1:]:
            if part.count('=') != 1:
                raise ValueError('expression definitions require name=formula')
            name,text = (v.strip() for v in part.split('=',1))
            if not name.isidentifier() or name in reserved or name in constants or name in definitions:
                raise ValueError('invalid or repeated expression definition '+name)
            definitions[name] = parse(text)
        instructions,defined,visiting = [],{},set()
        def append(op,args):
            instructions.append((op,args))
            if len(instructions) > 8192:
                raise ValueError('expression exceeds 8192 operations')
            return len(instructions)-1
        def compile_node(node):
            if isinstance(node,ast.Constant) and type(node.value) in (int,float):
                try:
                    value = float(node.value)
                except OverflowError as exc:
                    raise ValueError('expression constants must be finite') from exc
                if not math.isfinite(value):
                    raise ValueError('expression constants must be finite')
                return append('constant',value)
            if isinstance(node,ast.Name):
                name = node.id
                if name in defined:
                    return defined[name]
                if name in (coordinate,'rc'):
                    result = append('r' if name == coordinate else 'rc',None)
                elif name in inputs:
                    result = append('input',name)
                elif name in constants:
                    result = append('constant',constants[name])
                elif name in definitions and name not in visiting:
                    visiting.add(name)
                    result = compile_node(definitions[name])
                    visiting.remove(name)
                else:
                    raise ValueError('unknown or cyclic expression value '+name)
                defined[name] = result
                return result
            if isinstance(node,ast.BinOp) and type(node.op) in _BINARY:
                return append(_BINARY[type(node.op)],(compile_node(node.left),compile_node(node.right)))
            if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
                return append('positive' if isinstance(node.op,ast.UAdd) else 'negative',(compile_node(node.operand),))
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in arity:
                if node.keywords or len(node.args) != arity[node.func.id]:
                    raise ValueError('wrong number of arguments for expression function '+node.func.id)
                return append(node.func.id,tuple(compile_node(a) for a in node.args))
            raise ValueError('expression permits only numbers, arithmetic, names and listed functions')
        try:
            self.result = compile_node(parse(parts[0]))
            used_count = len(instructions)
            # Validate even unused definitions, so mistakes are not hidden.
            for name in definitions:
                compile_node(ast.Name(id=name))
        except RecursionError as exc:
            raise ValueError('expression is nested too deeply') from exc
        self.instructions = tuple(instructions[:used_count])

    def at(self,r,cutoff,*,differentiate=True,variables=None):
        values,activity = [],[]
        try:
            for op,indices in self.instructions:
                if op == 'constant':
                    result = indices,0.
                    active = False
                elif op == 'r':
                    result = r,1. if differentiate else 0.
                    active = differentiate
                elif op == 'rc':
                    result = cutoff,0.
                    active = False
                elif op == 'input':
                    if variables is None or indices not in variables:raise ValueError('missing expression input '+indices)
                    result = float(variables[indices]),0.
                    active = False
                else:
                    args = [values[i] for i in indices]
                    flags = [activity[i] for i in indices]
                    active = any(flags) and op not in ('step','delta','floor','ceil')
                    a,da = args[0]
                    if op in ('positive','negative'):
                        result = args[0] if op == 'positive' else (-a,-da)
                    elif op in ('add','sub','mul','div','pow'):
                        b,db = args[1]
                        if op == 'add':
                            result = a+b,da+db
                        elif op == 'sub':
                            result = a-b,da-db
                        elif op == 'mul':
                            result = a*b,da*b+a*db
                        elif op == 'div':
                            result = a/b,(da-(a/b)*db)/b
                        else:
                            result = _power(args[0],args[1],*flags)
                    else:
                        result = _function(op,args,active)
                if not all(math.isfinite(v) for v in result):
                    raise ValueError('expression value or derivative exceeds the finite range')
                values.append(result)
                activity.append(active)
        except (ArithmeticError,ValueError,KeyError,TypeError) as exc:
            raise ValueError('cannot evaluate mathematical expression: '+str(exc)) from exc
        return values[self.result]

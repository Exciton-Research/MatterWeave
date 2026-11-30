"""Unit quaternions (w,x,y,z), body-to-space rotations and rigid-rotor drift."""

from math import cos,hypot,isfinite,sin


def quaternion(values):
    values = tuple(values)
    if len(values) != 4 or any(isinstance(v,bool) or not isfinite(v) for v in values):
        raise ValueError('orientation requires four finite quaternion components')
    length = hypot(*values)
    if length == 0 or not isfinite(length):
        raise ValueError('orientation quaternion must have a finite nonzero norm')
    # Preserve completed snapshots exactly on restart. Rotor drift explicitly
    # normalizes its output; validation tolerates only floating-point roundoff.
    return tuple(float(v) for v in values) if abs(length-1.) <= 1e-14 else tuple(v/length for v in values)


def multiply(a,b):
    w,x,y,z = a
    v,i,j,k = b
    return (w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v)


def matrix(q):
    w,x,y,z = q
    return ((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)),
            (2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)),
            (2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)))


def to_body(q,v):
    rotation = matrix(q)
    return tuple(sum(rotation[j][i]*v[j] for j in range(3)) for i in range(3))


def to_space(q,v):
    return tuple(sum(row[j]*v[j] for j in range(3)) for row in matrix(q))


def angular_velocity(q,momentum,inertia):
    if not any(inertia):
        if any(momentum):
            raise ValueError('point particles cannot carry spin angular momentum')
        return (0.,0.,0.)
    return to_space(q,tuple(l/i for l,i in zip(to_body(q,momentum),inertia)))


def drift(q,momentum,inertia,dt):
    """Symmetric principal-axis Hamiltonian splitting; space momentum is fixed.

    Each subflow is an exact rotation about one body principal axis. This is
    the no-squish/DLM rigid-rotor splitting, expressed using space momentum.
    """
    if not any(inertia):
        if any(momentum):
            raise ValueError('point particles cannot carry spin angular momentum')
        return q
    for axis,fraction in ((2,.5),(1,.5),(0,1.),(1,.5),(2,.5)):
        angle = fraction*dt*to_body(q,momentum)[axis]/inertia[axis]
        turn = [cos(angle/2),0.,0.,0.]
        turn[axis+1] = sin(angle/2)
        q = multiply(q,turn)
    norm = hypot(*q)
    return tuple(v/norm for v in q)

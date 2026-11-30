"""Apply an explicit Cundall correction after evaluating chosen base terms."""

from dataclasses import asdict
import json

from matterweave import State,UniformField,IntrinsicTorque,CundallDamping,evaluate


state=State((0,),(2.,),((1.,1.,1.),),((1.,-2.,0.),),radii=(.5,),angular_velocities=((2.,0.,-1.),))
base=evaluate(state,(UniformField(force=(4.,3.,-2.)),IntrinsicTorque((1.,-2.,-3.))))
result=CundallDamping(.5,.25).apply(state,base.forces,base.torques)
print(json.dumps(asdict(result),indent=2))

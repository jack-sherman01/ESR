"""Actual part-pose arrival for opt-in native Nut release control."""
import numpy as np


def ready(position,goal,rotation,desired_rotation,*,xy_tolerance,height_tolerance,angle_tolerance):
    position=np.asarray(position,dtype=float);goal=np.asarray(goal,dtype=float)
    rotation=np.asarray(rotation,dtype=float);desired_rotation=np.asarray(desired_rotation,dtype=float)
    if (position.shape!=(3,) or goal.shape!=(3,) or rotation.shape!=(3,3) or desired_rotation.shape!=(3,3)
            or not all(np.isfinite(x).all() for x in (position,goal,rotation,desired_rotation))
            or not all(np.isfinite(x) and x>0. for x in (xy_tolerance,height_tolerance,angle_tolerance))):
        raise ValueError('Invalid actual Nut arrival inputs')
    error=position-goal;cosine=float(np.clip((np.trace(desired_rotation.T@rotation)-1.)/2.,-1.,1.))
    return bool(np.linalg.norm(error[:2])<xy_tolerance and abs(error[2])<height_tolerance and cosine>np.cos(angle_tolerance))

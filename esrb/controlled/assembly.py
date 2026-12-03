"""Opt-in production controller with bounded descent before physical seating."""
from esrb.agent.assembly_policy import AssemblyPolicy
import numpy as np
from esrb.tasks.robots.panda import joint_target,yaw_rotation


def receiver_relative_target(previous,target,receiver_velocity,step,dt):
    """Bound correction in a translating receiver frame, retaining its motion."""
    previous=np.asarray(previous);target=np.asarray(target)
    following=previous+np.asarray(receiver_velocity)*dt
    error=target-following;length=np.linalg.norm(error)
    return following+error*min(1.,step/length) if length else following


class ControlledAssemblyPolicy(AssemblyPolicy):
    def __init__(self):
        super().__init__()
        self.contact_speed_m=.0005
        self.lift_speed_m=.001
        self.receiver_feedforward=0.
        self._lift_part=None
        self._lift_rotation=None

    def act(self,observation):
        i=observation.info
        if i['phase'] in ('approach','descend','close'):
            self._lift_part=None;self._lift_rotation=None
        if i['phase']=='lift':
            # Lift vertically clear of the rack before rotating a freshly
            # acquired friction grasp toward the destination. Feedback that
            # immediately chased object tilt could pull the narrow stem out
            # of an otherwise stable bilateral grasp.
            if self._lift_part!=i['active_part']:
                self._lift_part=i['active_part'];self._lift_rotation=np.array(i['grip_rotation'])
            previous=np.array(i['target_grip_position'])
            target=np.r_[i['lift_xy'],.36];delta=target-previous;length=np.linalg.norm(delta)
            speed=min(self.max_speed,self.lift_speed_m)
            if length>speed:target=previous+speed*delta/length
            return joint_target(i,target,self._lift_rotation,self.transport_closure)
        if i['phase']=='lower' and self.receiver_feedforward and not self.fixture_lag_s:
            target=receiver_relative_target(i['target_grip_position'],i['place_grip'],
                np.asarray(i['part_velocities']['base'])*self.receiver_feedforward,
                min(self.max_speed,self.contact_speed_m),.02)
            closure=0. if self.seat_wait_steps<25 and i['seat_ticks']>=self.seat_wait_steps else self.transport_closure
            rotation=yaw_rotation(self.transport_yaw_bias)@np.asarray(i['place_rotation'])
            return joint_target(i,target,rotation,closure)
        speed=self.max_speed
        if observation.info['phase'] in ('descend','lower'):
            self.max_speed=min(speed,self.contact_speed_m)
        try:return super().act(observation)
        finally:self.max_speed=speed

    def state_dict(self):
        return super().state_dict() | dict(contact_speed_m=self.contact_speed_m,lift_speed_m=self.lift_speed_m,
            receiver_feedforward=self.receiver_feedforward)

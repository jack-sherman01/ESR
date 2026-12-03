"""Controlled conveyor policy with faster free transit and unchanged seating."""
from esrb.tasks.extensions.moving import MovingTransportPolicy
from esrb.tasks.robots.panda import joint_target,yaw_rotation
import numpy as np


class ControlledTransportPolicy(MovingTransportPolicy):
    def __init__(self):
        super().__init__()
        self.transit_speed_m=.0042
        self.release_center_tolerance_m=.002
        self.release_center_gain=1.
        self._released_part=None
        self.lower_alignment_tolerance_m=.002
        self._aligned_part=None
        self._lift_part=None;self._lift_xy=None;self._lift_rotation=None
        self.cap_supported_closure=.025
        self.cap_pickup_clearance_m=.012
        self.cap_pickup_speed_m=.002
        self._cap_support_height=None

    def release_ready(self,info):
        metric=info['metrics'][info['active_part']]
        return (np.linalg.norm(metric['position_error_m'])<self.release_center_tolerance_m
                and metric['relative_speed_ms']<.005 and metric['relative_spin_rads']<.05)

    def act(self,observation):
        i=observation.info
        if i['active_part']!='cap':self._cap_support_height=None
        if i['active_part']=='cap' and i['phase']=='close' and self._cap_support_height is None:
            self._cap_support_height=float(i['part_poses']['cap'][2])
        cap_supported=(i['active_part']=='cap' and self._cap_support_height is not None
            and float(i['part_poses']['cap'][2])<=self._cap_support_height+self.cap_pickup_clearance_m)
        if i['phase'] in ('approach','descend','close'):
            self._released_part=None;self._aligned_part=None
            self._lift_part=None
        if i['phase']=='lower' and self._aligned_part!=i['active_part']:
            metric=i['metrics'][i['active_part']]
            aligned=(np.linalg.norm(metric['position_error_m'][:2])<self.lower_alignment_tolerance_m
                and abs(metric['yaw_error_rad'])<.03 and metric['tilt_rad']<.03)
            if aligned:self._aligned_part=i['active_part']
            else:
                # Align while carried above the fixture. Centering a supported
                # part against floor friction consumed the following pick's
                # original moving-belt window in the retained variant1 failure.
                previous=np.array(i['target_grip_position']);target=np.array(i['place_grip']);target[2]=.36
                delta=target-previous;length=np.linalg.norm(delta)
                if length>self.max_speed:target=previous+delta*self.max_speed/length
                return joint_target(i,target,yaw_rotation(self.transport_yaw_bias)@np.array(i['place_rotation']),self.transport_closure)
        if i['phase']=='release' and self.release_ready(i):self._released_part=i['active_part']
        if i['phase']=='release' and self._released_part!=i['active_part']:
            # The native stage admits a seated pose at its task tolerance.
            # Keep the real fingers closed while centering and unloading, so
            # residual supported motion does not carry the part over that edge.
            # Task acceptance, timing, contact rules and the stage are unchanged.
            previous=np.array(i['target_grip_position']);target=np.array(i['place_grip'])
            actual=np.asarray(i['grip_position'])
            target[:2]=actual[:2]+self.release_center_gain*(target[:2]-actual[:2])
            delta=target-previous;length=np.linalg.norm(delta)
            if length>self.max_speed:target=previous+delta*self.max_speed/length
            return joint_target(i,target,yaw_rotation(self.transport_yaw_bias)@np.array(i['place_rotation']),self.transport_closure)
        speed=self.max_speed
        if observation.info['phase'] in ('approach','lift','transfer','retreat','verify_object','verify'):
            self.max_speed=self.transit_speed_m
        try:
            command=super().act(observation)
            if i['phase']=='lift':
                if cap_supported:self.max_speed=min(self.max_speed,self.cap_pickup_speed_m)
                if self._lift_part!=i['active_part']:
                    self._lift_part=i['active_part']
                    self._lift_xy=np.asarray(i['grip_position'])[:2].copy()
                    self._lift_rotation=np.asarray(i['grip_rotation']).copy()
                # Clear the pickup surface before rotating the carried part.
                # ProductionPolicy already updated its target history above;
                # only this bounded physical lift command is replaced.
                previous=np.asarray(i['target_grip_position']);target=np.r_[self._lift_xy,.36]
                delta=target-previous;length=np.linalg.norm(delta)
                if length>self.max_speed:target=previous+delta*self.max_speed/length
                closure=min(self.transport_closure,self.cap_supported_closure) if cap_supported else self.transport_closure
                return joint_target(i,target,self._lift_rotation,closure)
            if i['phase']=='close' and cap_supported:
                # The small cap is still on the belt. Full native closing
                # produced a retained real downward friction load at that
                # interface. Keep a bounded opening target until actual lift
                # clears the support; native grasp waits remain unchanged.
                command[-1]=min(command[-1],self.cap_supported_closure)
            return command
        finally:self.max_speed=speed

    def state_dict(self):
        return super().state_dict() | dict(transit_speed_m=self.transit_speed_m,
            release_center_tolerance_m=self.release_center_tolerance_m,
            release_center_gain=self.release_center_gain,
            lower_alignment_tolerance_m=self.lower_alignment_tolerance_m,
            cap_supported_closure=self.cap_supported_closure,
            cap_pickup_clearance_m=self.cap_pickup_clearance_m,
            cap_pickup_speed_m=self.cap_pickup_speed_m)

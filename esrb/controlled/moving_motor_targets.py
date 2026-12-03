"""Opt-in bounded native position-target interpolation, without state writes."""
import numpy as np
import mujoco


class MovingMotorTargets:
    def __init__(self,model,robot,control_dt_s=.02,*,velocity_bias=False):
        self.model=model;self.robot=robot;self.dt=float(control_dt_s)
        self.ids=np.arange(7);self.private=mujoco.MjData(model);self.reference=None
        if (len(robot.joints)!=7 or not np.array_equal(model.actuator_trnid[self.ids,0],robot.joints)
                or not np.all(model.actuator_ctrllimited[self.ids])):
            raise ValueError('unresolved native bounded Panda position motors')
        gains=model.actuator_gainprm[self.ids,0]
        if np.any(gains<=0) or not np.allclose(model.actuator_biasprm[self.ids,1],-gains):
            raise ValueError('interpolation requires original native position servos')
        self.velocity_bias=bool(velocity_bias)
        self.damping_ratio=-model.actuator_biasprm[self.ids,2]/gains
        if np.any(self.damping_ratio<0) or not np.isfinite(self.damping_ratio).all():
            raise ValueError('invalid native position servo damping')
        self.limits=model.actuator_ctrlrange[self.ids].copy();self.count=0;self.maximum=0.

    def begin(self,data,joint_target,receiver_twist,receiver_origin):
        target=np.asarray(joint_target,dtype=float);twist=np.asarray(receiver_twist,dtype=float)
        if target.shape!=(7,) or twist.shape!=(6,) or not np.isfinite(np.r_[target,twist]).all():
            raise ValueError('nonfinite moving reference')
        target=np.clip(target,self.limits[:,0],self.limits[:,1])
        m=self.model;p=self.private;p.qpos[:]=data.qpos;p.qpos[self.robot.q]=target
        p.mocap_pos[:]=data.mocap_pos;p.mocap_quat[:]=data.mocap_quat
        mujoco.mj_kinematics(m,p);mujoco.mj_comPos(m,p)
        linear=twist[3:]+np.cross(twist[:3],p.site_xpos[self.robot.site]-receiver_origin)
        jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv))
        mujoco.mj_jacSite(m,p,jp,jr,self.robot.site)
        jac=np.vstack((jp[:,self.robot.v],.25*jr[:,self.robot.v]))
        velocity=np.clip(jac.T@np.linalg.solve(jac@jac.T+1e-6*np.eye(6),np.r_[linear,.25*twist[:3]]),-.2,.2)
        self.reference=dict(time_s=float(data.time),joint_target_rad=np.clip(target,self.limits[:,0],self.limits[:,1]).tolist(),
                            joint_velocity_rads=velocity.tolist(),maximum_duration_s=self.dt)
        if self.velocity_bias:
            self.reference['native_velocity_target_bias_rad']=np.clip(self.damping_ratio*velocity,-.005,.005).tolist()
        return dict(self.reference)

    def apply(self,data):
        if self.reference is None:return
        elapsed=float(data.time)-self.reference['time_s']
        if elapsed < -1e-9 or elapsed>self.dt+1e-9:raise ValueError('stale moving motor reference')
        target=np.asarray(self.reference['joint_target_rad'])+elapsed*np.asarray(self.reference['joint_velocity_rads'])
        if self.velocity_bias:target+=np.asarray(self.reference['native_velocity_target_bias_rad'])
        data.ctrl[self.ids]=np.clip(target,self.limits[:,0],self.limits[:,1])
        self.count+=1;self.maximum=max(self.maximum,float(np.max(abs(np.asarray(self.reference['joint_velocity_rads'])))))

    def receipt(self):
        return dict(schema='moving-native-position-interpolation/2' if self.velocity_bias else 'moving-native-position-interpolation/1',active_physics_steps=self.count,
                    maximum_joint_reference_speed_rads=self.maximum,control_dt_s=self.dt,
                    native_damping_to_stiffness_ratio_s=self.damping_ratio.tolist(),velocity_target_bias_enabled=self.velocity_bias,
                    maximum_velocity_target_bias_rad=.005 if self.velocity_bias else 0.,
                    original_control_ranges=self.limits.tolist(),
                    scope='Native position actuator targets only, linearly interpolated from measured receiver twist. Original50Hzsupervisor/2msphysics, gravity, force limits, joint/workpiece states unchanged. All actual targets recorded as raw start_ctrl; no generalized force.')


def apply_release_scale(action,actual_arm,scale):
    """Preserve the existing ScaledPolicy contract after replacing an arm goal."""
    result=np.array(action,dtype=float,copy=True);actual=np.asarray(actual_arm,dtype=float)
    if result.shape!=(8,) or actual.shape!=(7,) or not np.isfinite(np.r_[result,actual,scale]).all():
        raise ValueError('Invalid native release action scaling')
    result[:7]=actual+float(scale)*(result[:7]-actual)
    return result


class MeasuredReleasePose:
    """Retain an observed wrist/receiver relationship while the fingers open.

    This returns Cartesian goals only. The caller uses the original bounded
    differential IK and native motors; no simulator state or model is written.
    """
    def __init__(self,model,robot):
        self.model=model;self.robot=robot;self.active=None;self.history=[]

    def target(self,data,stage,reference_body,step,previous_target,maximum_step):
        previous=np.asarray(previous_target,dtype=float)
        if previous.shape!=(3,) or not np.isfinite(previous).all() or not np.isfinite(maximum_step) or maximum_step<=0:
            raise ValueError('Invalid measured-release target bound')
        if self.active is not None and self.active['stage']!=stage:
            self.end(step,float(data.time),'release stage changed')
        rotation=data.xmat[reference_body].reshape(3,3)
        if self.active is None:
            position=data.site_xpos[self.robot.site].copy()
            wrist_rotation=data.site_xmat[self.robot.site].reshape(3,3).copy()
            self.active=dict(identifier=len(self.history),stage=stage,step=int(step),time_s=float(data.time),
                reference_body=int(reference_body),captured_tcp_world_m=position.tolist(),
                captured_tcp_rotation=wrist_rotation.tolist(),
                captured_receiver_position_m=data.xpos[reference_body].tolist(),
                captured_receiver_rotation=rotation.tolist(),
                relative_tcp_position_m=(rotation.T@(position-data.xpos[reference_body])).tolist(),
                relative_tcp_rotation=(rotation.T@wrist_rotation).tolist(),
                captured_arm_qpos_rad=data.qpos[self.robot.q].tolist(),stop_control_exclusive=None)
            self.history.append(self.active)
        if self.active['reference_body']!=reference_body:
            raise ValueError('Measured-release receiver changed inside one stage')
        desired=data.xpos[reference_body]+rotation@np.asarray(self.active['relative_tcp_position_m'])
        wanted_rotation=rotation@np.asarray(self.active['relative_tcp_rotation'])
        delta=desired-previous;distance=float(np.linalg.norm(delta))
        command=previous+delta*min(1.,maximum_step/distance) if distance else previous.copy()
        return command,wanted_rotation,dict(reference_id=self.active['identifier'],desired_position_m=desired.tolist(),
            commanded_position_m=command.tolist(),commanded_rotation=wanted_rotation.tolist(),
            previous_target_position_m=previous.tolist(),maximum_translation_m=float(maximum_step))

    def end(self,step,time_s,reason):
        if self.active is not None:
            self.active.update(stop_control_exclusive=int(step),stop_time_s=float(time_s),stop_reason=reason)
            self.active=None

    def receipt(self):
        return dict(schema='measured-receiver-relative-release-pose/1',references=self.history,
            scope='Observed wrist pose relative to the actual moving receiver, retained during release. '
                  'Original Cartesian increment cap, bounded native IK/motors, grip commands and waits unchanged. '
                  'No workpiece/joint/model state writes, extra forces, physics timestep changes or safety inference.')


class MovingReleaseMotorTargets:
    """Use existing bounded native motor tracking only for measured release.

    The supervisory action, its scale and the finger command are retained.
    This is an opt-in physical controller hypothesis, not a safety assertion.
    """
    def __init__(self,model,robot,control_dt_s=.02):
        self.motors=MovingMotorTargets(model,robot,control_dt_s,velocity_bias=True)
        self.controls=0

    def begin(self,data,stage,joint_target,receiver_twist,receiver_origin,pose_reference):
        self.motors.reference=None
        if pose_reference is None:
            return None
        if stage.rsplit(':',1)[-1]!='release':
            raise ValueError('Measured release motor reference outside release stage')
        reference=self.motors.begin(data,joint_target,receiver_twist,receiver_origin)
        self.controls+=1
        return reference

    def apply(self,data):
        self.motors.apply(data)

    def receipt(self):
        return dict(self.motors.receipt(),measured_release_controls=self.controls,
                    activation='Measured release pose reference only; all other stages inactive. '
                               'Existing native motor limits, velocity/bias bounds and finger commands retained.')


def combined_native_position_receipt(jam_receipt,release_receipt):
    """Report total recorded variable-target frames without changing control.

    Existing measurement validators compare this total with actual raw frames.
    Missing or incompatible component metadata is an error, never a zero count.
    The separate release receipt remains available for independent validation.
    """
    if release_receipt is None:
        return jam_receipt
    receipts=[r for r in (jam_receipt,release_receipt) if r is not None]
    profile=('schema','control_dt_s','native_damping_to_stiffness_ratio_s',
             'velocity_target_bias_enabled','maximum_velocity_target_bias_rad','original_control_ranges')
    for receipt in receipts:
        if receipt.get('schema')!='moving-native-position-interpolation/2':
            raise ValueError('Unsupported native interpolation component schema')
        if any(k not in receipt for k in profile):
            raise ValueError('Incomplete native interpolation component profile')
        if any(receipt.get(k)!=release_receipt.get(k) for k in profile):
            raise ValueError('Incompatible native interpolation receipts')
        count=receipt.get('active_physics_steps')
        if type(count) is not int or count<0:
            raise ValueError('Invalid or missing actual native interpolation frame count')
        if not np.isfinite(receipt.get('maximum_joint_reference_speed_rads',float('nan'))):
            raise ValueError('Missing actual native reference speed')
    counts=dict(jam=jam_receipt['active_physics_steps'] if jam_receipt is not None else 0,
                release=release_receipt['active_physics_steps'])
    combined=dict(release_receipt)
    combined.update(active_physics_steps=sum(counts.values()),native_position_reference_aggregate=True,
        component_active_physics_steps=counts,
        maximum_joint_reference_speed_rads=max(r['maximum_joint_reference_speed_rads'] for r in receipts),
        activation='Aggregate of disjoint jam and measured-release native references. '
                   'Actual per-frame targets and separate component counters require independent verification.')
    return combined

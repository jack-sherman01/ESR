"""Explicit bounded robot gravity feedforward for controlled jam fixtures."""
import numpy as np
import mujoco


class RobotGravityFeedforward:
    """Supplement position motors, bounding their combined physical torque."""
    def __init__(self,model,robot):
        self.model=model;self.scratch=mujoco.MjData(model)
        self.q=np.asarray(robot.q,dtype=int);self.v=np.asarray(robot.v,dtype=int)
        self.actuators=np.arange(7,dtype=int);self.limits=model.actuator_forcerange[self.actuators].copy()
        if not (np.all(model.actuator_forcelimited[self.actuators]) and
                np.all(model.actuator_gaintype[self.actuators]==mujoco.mjtGain.mjGAIN_FIXED) and
                np.all(model.actuator_biastype[self.actuators]==mujoco.mjtBias.mjBIAS_AFFINE) and
                np.all(model.actuator_gear[self.actuators,0]==1.) and
                np.all(model.actuator_trnid[self.actuators,0]==np.asarray(robot.joints))):
            raise ValueError('Unsupported robot motor transmission for bounded gravity feedforward')
        self.gravity=np.zeros(model.nv);self.steps=0;self.clipped_steps=0;self.maximum_total=0.;self.maximum_compensation=0.

    def compute(self,state):
        m=self.model;s=self.scratch;s.qpos[:]=state.qpos;s.qvel[:]=0.;s.qacc[:]=0.
        s.mocap_pos[:]=state.mocap_pos;s.mocap_quat[:]=state.mocap_quat
        mujoco.mj_kinematics(m,s);mujoco.mj_comPos(m,s);mujoco.mj_comVel(m,s);mujoco.mj_rne(m,s,0,self.gravity)
        # Native body_gravcomp is already an applied generalized force. Add
        # only the residual gravity; otherwise a compensated robot receives
        # the same load twice even though the motor-plus-supplement is bounded.
        mujoco.mj_passive(m,s)
        ids=self.actuators
        motor=(m.actuator_gainprm[ids,0]*state.ctrl[ids]+m.actuator_biasprm[ids,0]+
               m.actuator_biasprm[ids,1]*state.qpos[self.q]+m.actuator_biasprm[ids,2]*state.qvel[self.v])
        motor=np.clip(motor,self.limits[:,0],self.limits[:,1])
        desired=self.gravity[self.v]-s.qfrc_gravcomp[self.v]
        total=np.clip(motor+desired,self.limits[:,0],self.limits[:,1]);compensation=total-motor
        return compensation,dict(predicted_position_motor_torque_nm=motor,
            gravity_torque_nm=self.gravity[self.v].copy(),native_gravity_compensation_nm=s.qfrc_gravcomp[self.v].copy(),
            residual_gravity_torque_nm=desired.copy(),combined_torque_nm=total)

    def apply(self,state):
        compensation,values=self.compute(state);state.qfrc_applied[self.v]=compensation
        self.steps+=1;self.clipped_steps+=int(np.any(abs(compensation-values['residual_gravity_torque_nm'])>1e-9))
        self.maximum_total=max(self.maximum_total,float(np.max(abs(values['combined_torque_nm']))))
        self.maximum_compensation=max(self.maximum_compensation,float(np.max(abs(compensation))))

    def receipt(self):
        return dict(schema='bounded-robot-gravity-feedforward/2',active_physics_steps=self.steps,
            clipped_physics_steps=self.clipped_steps,maximum_combined_joint_torque_nm=self.maximum_total,
            maximum_supplementary_joint_torque_nm=self.maximum_compensation,robot_dof_indices=self.v.tolist(),
            original_motor_torque_limits_nm=self.limits.tolist(),
            scope='Residual robot gravity after subtracting original native body gravity compensation. Explicit supplementary robot generalized torque plus native position motor torque is bounded by original motor limits. No workpiece wrench, joint/model/limit edits. Raw start_qfrc_applied records every command.')

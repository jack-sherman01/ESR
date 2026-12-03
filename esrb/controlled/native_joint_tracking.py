"""Bounded native torque tracking with explicitly declared static payload shares."""
import mujoco
import numpy as np


class NativeJointTracking:
    """Drive native torque motors without modifying states, models or limits."""
    def __init__(self, model, robot, *, kp=150., kd=30.):
        self.model=model
        self.q=np.asarray(robot._ref_joint_pos_indexes,dtype=int)
        self.v=np.asarray(robot._ref_joint_vel_indexes,dtype=int)
        self.actuators=np.asarray(robot._ref_joint_actuator_indexes,dtype=int)
        ids=self.actuators
        if not (len(ids)==len(self.q)==len(self.v)==7 and kp>0 and kd>0
                and np.all(model.actuator_ctrllimited[ids])
                and np.all(model.actuator_gaintype[ids]==mujoco.mjtGain.mjGAIN_FIXED)
                and np.all(model.actuator_gainprm[ids,0]==1.)
                and np.all(model.actuator_biastype[ids]==mujoco.mjtBias.mjBIAS_NONE)
                and np.all(model.actuator_gear[ids,0]==1.)
                and np.array_equal(model.jnt_qposadr[model.actuator_trnid[ids,0]],self.q)
                and np.array_equal(model.jnt_dofadr[model.actuator_trnid[ids,0]],self.v)):
            raise ValueError('Unsupported native torque motor binding')
        self.limits=model.actuator_ctrlrange[ids].copy()
        self.kp=float(kp);self.kd=float(kd);self.target=None;self.velocity_target=np.zeros(7)
        self.scratch=mujoco.MjData(model);self.gravity=np.zeros(model.nv)
        self.steps=0;self.clipped_steps=0;self.maximum_error=0.;self.maximum_torque=0.
        self.payload=None;self.payload_scale=0.;self.payload_steps=0

    def bind_payload(self, body, site):
        """Declare a free payload, without attaching it or changing its dynamics."""
        m=self.model;body=int(body);site=int(site)
        if not 0<body<m.nbody or not 0<=site<m.nsite:raise ValueError('Invalid payload binding')
        joint=int(m.body_jntadr[body])
        if joint<0 or m.jnt_type[joint]!=mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('Payload must remain a native free body')
        bodies=[]
        for candidate in range(body,m.nbody):
            ancestor=candidate
            while ancestor and ancestor!=body:ancestor=int(m.body_parentid[ancestor])
            if ancestor==body:bodies.append(candidate)
        self.payload=dict(body=body,site=site,bodies=np.asarray(bodies,dtype=int))

    def payload_torque(self, state):
        """Static load estimate through the actual wrist Jacobian, motor torque only."""
        if not np.isfinite(self.payload_scale) or not 0.<=self.payload_scale<=1.:
            raise ValueError('Invalid declared payload share')
        if self.payload is None or self.payload_scale==0.:return np.zeros(7)
        m=self.model;s=self.scratch;binding=self.payload
        jp=np.zeros((3,m.nv));jr=jp.copy();site=binding['site'];bodies=binding['bodies']
        mujoco.mj_jacSite(m,s,jp,jr,site)
        forces=-m.body_mass[bodies,None]*m.opt.gravity[None,:]*(1.-m.body_gravcomp[bodies,None])
        force=forces.sum(axis=0);moment=np.cross(s.xipos[bodies]-s.site_xpos[site],forces).sum(axis=0)
        return self.payload_scale*(jp[:,self.v].T@force+jr[:,self.v].T@moment)

    def command(self, state):
        if self.target is None:return None
        if np.shape(self.target)!=(7,) or not np.isfinite(self.target).all():
            raise ValueError('Invalid native joint target')
        if np.shape(self.velocity_target)!=(7,) or not np.isfinite(self.velocity_target).all():
            raise ValueError('Invalid native joint velocity target')
        m=self.model;s=self.scratch
        s.qpos[:]=state.qpos;s.qvel[:]=0.;s.qacc[:]=0.
        s.mocap_pos[:]=state.mocap_pos;s.mocap_quat[:]=state.mocap_quat
        mujoco.mj_kinematics(m,s);mujoco.mj_comPos(m,s);mujoco.mj_comVel(m,s)
        mujoco.mj_rne(m,s,0,self.gravity);mujoco.mj_passive(m,s)
        error=np.asarray(self.target)-state.qpos[self.q]
        torque=self.kp*error+self.kd*(self.velocity_target-state.qvel[self.v])+self.gravity[self.v]-s.qfrc_gravcomp[self.v]+self.payload_torque(state)
        return np.clip(torque,self.limits[:,0],self.limits[:,1]),error,torque

    def apply(self, state):
        value=self.command(state)
        if value is None:return
        bounded,error,unclipped=value
        state.ctrl[self.actuators]=bounded
        self.steps+=1;self.clipped_steps+=int(np.any(abs(bounded-unclipped)>1e-12))
        self.payload_steps+=int(self.payload is not None and self.payload_scale>0.)
        self.maximum_error=max(self.maximum_error,float(np.max(abs(error))))
        self.maximum_torque=max(self.maximum_torque,float(np.max(abs(bounded))))

    def receipt(self):
        return dict(schema='native-bounded-payload-joint-tracking/2' if self.payload is not None else 'native-bounded-unloaded-joint-tracking/1',active_physics_steps=self.steps,
            payload_physics_steps=self.payload_steps,payload_body=self.payload['body'] if self.payload is not None else None,
            payload_site=self.payload['site'] if self.payload is not None else None,
            payload_bodies=self.payload['bodies'].tolist() if self.payload is not None else [],
            clipped_physics_steps=self.clipped_steps,kp_nm_per_rad=self.kp,kd_nms_per_rad=self.kd,
            maximum_joint_target_error_rad=self.maximum_error,maximum_absolute_torque_nm=self.maximum_torque,
            actuator_indices=self.actuators.tolist(),original_torque_limits_nm=self.limits.tolist(),
            scope='Actual native torque motors only; original control ranges, joint states and model unchanged. '
                  'Original native gravity compensation is subtracted before residual feedforward. '
                  'When explicitly bound, static payload weight and its wrist moment enter native motor torque before clipping; no attachment constraint is added. '
                  'No generalized applied force or workpiece wrench. Every actual torque is in raw start_ctrl.')

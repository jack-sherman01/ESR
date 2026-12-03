"""Privileged deterministic workcell controllers for measurement acceptance.

This is an engineering actor, not an ASPIRE Agent skill. It uses the unchanged
ASPIRE Robosuite task registration, Panda OSC_POSE controller and native
success predicate. Explicit unloaded-pick revisions can use bounded native torque
tracking; their actual controller mode and commands are recorded separately.
Native state/Jacobian access is explicitly recorded.
"""
import json
from pathlib import Path
import numpy as np
import mujoco


def axis_rotation(source,target):
    """Minimum proper rotation aligning two measured unit directions."""
    source=np.asarray(source,dtype=float);source=source/np.linalg.norm(source)
    target=np.asarray(target,dtype=float);target=target/np.linalg.norm(target)
    cross=np.cross(source,target);cosine=float(np.clip(source@target,-1.,1.))
    if cosine<-1.+1e-12:
        basis=np.eye(3)[np.argmin(abs(source))]
        axis=np.cross(source,basis);axis/=np.linalg.norm(axis)
        return 2.*np.outer(axis,axis)-np.eye(3)
    skew=np.array([[0.,-cross[2],cross[1]],[cross[2],0.,-cross[0]],[-cross[1],cross[0],0.]])
    return np.eye(3)+skew+skew@skew/(1.+cosine)


def position_waypoint(previous,target,step):
    """Rate-limit the commanded position, retaining progress during tracking lag."""
    previous=np.asarray(previous,dtype=float);target=np.asarray(target,dtype=float)
    if step<=0 or previous.shape!=(3,) or target.shape!=(3,):raise ValueError('invalid position waypoint')
    delta=target-previous;length=float(np.linalg.norm(delta))
    return previous+delta*min(1.,step/length) if length else previous.copy()


def alignment_gated_approach(actual,actual_rotation,goal,goal_rotation,direction,lateral_tolerance=.003,angle_tolerance=.025):
    """Center an open gripper before advancing along its approach axis."""
    direction=np.asarray(direction,dtype=float);direction=direction/np.linalg.norm(direction)
    goal=np.asarray(goal,dtype=float);error=np.asarray(actual)-goal;depth=float(error@direction)
    lateral=error-depth*direction
    cosine=float(np.clip((np.trace(np.asarray(goal_rotation).T@actual_rotation)-1)/2,-1.,1.))
    aligned=np.linalg.norm(lateral)<lateral_tolerance and cosine>np.cos(angle_tolerance)
    return (goal.copy() if aligned else goal+min(0.,depth)*direction),bool(aligned)


def face_aligned_stack_grasp(part_rotation,neighbor_delta,current_rotation):
    """Use a cube face pair with jaw motion away from its neighbor.

    Native Panda opposing pad centers lie along the TCP X axis. Cube-corner
    grasping can translate the cube while the controller chases its moving center.
    """
    yaw=float(np.arctan2(part_rotation[1,0],part_rotation[0,0]));delta=np.asarray(neighbor_delta)[:2]
    choices=[yaw,yaw+np.pi/2]
    angle=min(choices,key=lambda a:abs(np.array([np.cos(a),np.sin(a)])@delta))
    c,s=np.cos(angle),np.sin(angle);rotation=np.array([[c,s,0.],[s,-c,0.],[0.,0.,-1.]])
    alternate=rotation@np.diag([-1.,-1.,1.])
    return alternate if np.trace(current_rotation.T@alternate)>np.trace(current_rotation.T@rotation) else rotation


def limit_gripper_close_rate(gripper,rate):
    """Bound the native normalized closing reference, retaining native opening."""
    if not 0.<rate<=float(gripper.speed):raise ValueError('invalid gripper closing rate')
    original=gripper.format_action
    def format_action(action):
        previous=np.array(gripper.current_action,copy=True)
        command=np.array(original(action),copy=True)
        if np.any(np.asarray(action)>0):
            command=previous+np.clip(command-previous,-rate,rate)
            gripper.current_action=command.copy()
        return command
    gripper.format_action=format_action


def hold_gripper_compression(robot,model,state,compression,*,release_on_open=False,retain_closing_goal=False,closing_direction=None):
    """Retain a real position-actuator goal relative to the loaded fingers."""
    gripper=robot.gripper;original=gripper.format_action
    previous=np.array(gripper.current_action,copy=True)
    if closing_direction is None:
        gripper.current_action=np.zeros_like(previous)
        closing=np.array(original(np.ones(gripper.dof)),copy=True)
        gripper.current_action=previous.copy();direction=np.sign(closing)
    else:
        direction=np.asarray(closing_direction,dtype=float)
        if not np.isfinite(direction).all() or np.any(abs(direction)!=1.):
            raise ValueError('Invalid captured native closing direction')
    names=gripper.actuators;ids=np.array([model.actuator(name).id for name in names],dtype=int)
    if compression<=0 or len(ids)!=len(direction) or np.any(direction==0):raise ValueError('invalid loaded gripper reference')
    joints=model.actuator_trnid[ids,0];actual=state.qpos[model.jnt_qposadr[joints]].copy()
    limits=model.actuator_ctrlrange[ids];target=np.clip(actual+compression*direction,limits[:,0],limits[:,1])
    previous_target=state.ctrl[ids].copy()
    if retain_closing_goal:
        target=np.where(direction>0,np.maximum(target,previous_target),np.minimum(target,previous_target))
    command=2.*(target-limits[:,0])/(limits[:,1]-limits[:,0])-1.
    def format_action(action):
        if np.any(np.asarray(action)>0):
            gripper.current_action=command.copy();return command.copy()
        result=original(action)
        if release_on_open:gripper.format_action=original
        return result
    gripper.format_action=format_action
    return dict(actuator_names=names,actual_joint_position_m=actual.tolist(),
        target_joint_position_m=target.tolist(),normalized_reference=command.tolist(),
        closing_direction=direction.tolist(),compression_m=compression,
        scope='Physical position-actuator reference only; no joint/object/model/limit edits or measured-force claim.') | (dict(retain_closing_goal=True,previous_position_reference_m=previous_target.tolist()) if retain_closing_goal else {})


def checked_receiver_retarget(model,state,robot,site,body,command,target,rotation,planned_reference,*,margin=.15):
    """Update a moving unloaded endpoint using scratch geometry, never outcomes."""
    from esrb.controlled.kinematics import posture,CarriedPathChecker
    joints=np.asarray(robot._ref_joint_indexes,dtype=int);qids=model.jnt_qposadr[joints]
    command_state=mujoco.MjData(model);command_state.qpos[:]=state.qpos
    command_state.mocap_pos[:]=state.mocap_pos;command_state.mocap_quat[:]=state.mocap_quat
    command_state.qpos[qids]=command;mujoco.mj_forward(model,command_state)
    settings=dict(clearance=.005,environment_clearance=.01,joint_step=.01,carry=False,check_self=True,allow_buffer_escape=True)
    actual_checker=CarriedPathChecker(model,state,joints,site,body,**settings)
    command_checker=CarriedPathChecker(model,command_state,joints,site,body,**settings);options=[]
    for name,start in (('command',command),('planned',planned_reference)):
        reference,error=posture(model,mujoco.MjData(model),state,joints,site,target,rotation,
            initial_reference=start,iterations=480,margin=margin,linear_tolerance=.0001,angular_tolerance=.001)
        actual_path=actual_checker.evaluate(reference);command_path=command_checker.evaluate(reference)
        eligible=error<.002 and actual_path['status']==command_path['status']=='PASS'
        options.append(dict(origin=name,reference_rad=reference.tolist(),ik_error=error,path=actual_path,
            command_path=command_path,eligible=eligible,travel_rad=float(np.linalg.norm(reference-command))))
    selected=min(options,key=lambda row:(not row['eligible'],row['travel_rad'],row['ik_error']))
    return dict(selected,options=options,start_rad=np.asarray(command).tolist(),
        target_position_m=np.asarray(target).tolist(),rotation=np.asarray(rotation).tolist())


class CartesianActor:
    def __init__(self,env,arm=0,*,integral=True,max_translation=.05,max_rotation=.15,angular_integral=False,joint_limit_avoidance=False,posture_margin=.05,posture_multistart=False,planned_posture_step=None,gripper_close_rate=None):
        self.env=env;self.robot=env.robots[arm];self.arm=arm
        self.m=env.sim.model._model;self.d=env.sim.data._data
        self.site=self.robot.eef_site_id
        self.rot=np.array([[1.,0.,0.],[0.,-1.,0.],[0.,0.,-1.]])
        self.home=self.d.site_xpos[self.site].copy()
        self.home_rotation=self.d.site_xmat[self.site].reshape(3,3).copy()
        self.position_bias=np.zeros(3)
        self.position_integral_limit=.04
        self.position_integral_blocked_axis=None
        self.angular_bias=np.zeros(3);self.angular_integral=angular_integral
        self.angular_integral_limit=.30
        self.integral=integral;self.max_translation=max_translation
        self.max_rotation=max_rotation
        self.joint_limit_avoidance=joint_limit_avoidance
        self.posture_scratch=mujoco.MjData(self.m) if joint_limit_avoidance else None
        self.posture_ticks=0;self.posture_error=None
        self.planned_posture=None
        self.posture_margin=posture_margin
        self.posture_multistart=posture_multistart
        self.planned_posture_step=planned_posture_step
        if gripper_close_rate is not None:limit_gripper_close_rate(self.robot.gripper,gripper_close_rate)

    def action(self,target,close,rotation=None):
        if self.joint_limit_avoidance:
            # Native OSC already projects its posture torque into the task
            # nullspace. Supply a measured limit-avoidance posture reference,
            # without modifying joint state, torque limits, or task pose goals.
            controller=self.robot.controller
            joint_ids=np.asarray(self.robot._ref_joint_indexes,dtype=int)
            bounds=self.m.jnt_range[joint_ids]
            if self.planned_posture is not None:
                target_posture=np.asarray(self.planned_posture)
                controller.initial_joint=(np.asarray(controller.initial_joint)+np.clip(
                    target_posture-np.asarray(controller.initial_joint),-self.planned_posture_step,self.planned_posture_step)
                    if self.planned_posture_step is not None else target_posture.copy())
            elif self.posture_ticks%10==0:
                from esrb.controlled.kinematics import posture
                reference,self.posture_error=posture(self.m,self.posture_scratch,self.d,joint_ids,self.site,
                    target,self.rot if rotation is None else rotation,margin=self.posture_margin)
                if self.posture_multistart and self.posture_error>.005:
                    for start in ([0.,-.25,0.,-1.8,0.,1.6,.7854],[0.,.5,0.,-2.5,0.,2.4,-.7854],[.5,.5,-1.,-2.,1.,2.,-.5]):
                        alternative,error=posture(self.m,self.posture_scratch,self.d,joint_ids,self.site,target,
                            self.rot if rotation is None else rotation,iterations=240,initial_reference=start,margin=self.posture_margin)
                        if error<self.posture_error:reference=alternative;self.posture_error=error
                controller.initial_joint=np.clip(reference,bounds[:,0]+self.posture_margin,bounds[:,1]-self.posture_margin)
            self.posture_ticks+=1
        rotation=self.rot if rotation is None else rotation
        from robosuite.utils.transform_utils import mat2quat,quat2axisangle
        current=self.d.site_xmat[self.site].reshape(3,3)
        angular=quat2axisangle(mat2quat(rotation@current.T))
        if self.angular_integral:self.angular_bias=np.clip(self.angular_bias+.02*np.clip(angular,-.05,.05),-self.angular_integral_limit,self.angular_integral_limit)
        error=np.asarray(target)-self.d.site_xpos[self.site]
        # Native gravity compensation covers the robot, not the carried object.
        # Bounded integral action removes its steady pose error without changing
        # the model, actuator limits, or the commanded task goal.
        if self.integral:
            self.position_bias=np.clip(self.position_bias+.01*np.clip(error,-.02,.02),-self.position_integral_limit,self.position_integral_limit)
            if self.position_integral_blocked_axis is not None:
                axis=np.asarray(self.position_integral_blocked_axis,dtype=float)
                axis=axis/np.linalg.norm(axis)
                self.position_bias-=axis*float(self.position_bias@axis)
                peak=float(np.max(abs(self.position_bias)))
                if peak>self.position_integral_limit:self.position_bias*=self.position_integral_limit/peak
        translation=np.clip(error+self.position_bias,-self.max_translation,self.max_translation)
        if self.position_integral_blocked_axis is not None:
            # Component-wise clipping can otherwise create a forward component
            # from a tangent command. Retain retreat, block only forward motion.
            axis=np.asarray(self.position_integral_blocked_axis,dtype=float)
            axis=axis/np.linalg.norm(axis)
            translation-=axis*max(0.,float(translation@axis))
            peak=float(np.max(abs(translation)))
            if peak>self.max_translation:translation*=self.max_translation/peak
        delta=np.r_[translation,
                    np.clip(angular+self.angular_bias,-self.max_rotation,self.max_rotation)]
        scale=(self.robot.controller.output_max-self.robot.controller.output_min)/2.
        command=np.clip(delta/scale,-1.,1.)
        return np.r_[command,1. if close else -1.] if self.robot.gripper.dof else command


def execute(request):
    import robosuite as suite
    from robosuite.controllers import load_controller_config
    from cap_harness.robosuite.registry import RobosuiteTaskRegistry
    from esrb.backends.aspire.pickup_can_registry import install_registry
    from esrb.measurement.episodes import roles_for
    from esrb.measurement.recording import Recorder,identity
    scene=request['scene'];case=request['case'];seed=request['seed'];folder=Path(request['folder'])
    controller_parameters=request.get('controller_parameters',{})
    handover_confirm_steps=20+(controller_parameters.get('release_delay_steps',0) if controller_parameters.get('explicit_release_variants') else 0)
    handover_direction=np.asarray(controller_parameters.get('handle_direction_world',[0.,1.,0.]),dtype=float)
    separated_reception=bool(controller_parameters.get('overhead_receiver') or controller_parameters.get('receiver_approach') in ('underhand','side'))
    part_pose_servo=bool(scene=='pickplacecan' and controller_parameters.get('can_pose_servo') or scene=='stack' and controller_parameters.get('stack_pose_servo'))
    if scene=='pickplacecan':metadata=install_registry()
    else:metadata=RobosuiteTaskRegistry().resolve(dict(stack='cube_stack',
        **{'two-arm-handover':'two_arm_handover','nut-assembly':'nut_assembly','wipe':'spill_wipe'})[scene])
    np.random.seed(seed)
    kwargs=dict(robots=list(metadata.robots),controller_configs=load_controller_config(default_controller='OSC_POSE'),
        initialization_noise=None,has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,
        use_object_obs=True,control_freq=20,horizon=2000 if scene=='two-arm-handover' else 1000,
        ignore_done=False,reward_shaping=True)
    if metadata.env_configuration:kwargs['env_configuration']=metadata.env_configuration
    from esrb.controlled.native_boundaries import NativeResetBoundary
    boundary=NativeResetBoundary(scene,request.get('condition',{}).get('native_reset_boundary'))
    env=suite.make(metadata.environment,**kwargs)
    try:
        boundary.__enter__()
        boundary.clear();env.reset()
        m=env.sim.model._model;d=env.sim.data._data
        from esrb.controlled.native_physics import apply as apply_native_physics
        physics_receipt=apply_native_physics(m,scene,request.get('program',{}))
        boundary.verify_geometry(env,m,d);reset_boundary_receipt=boundary.receipt()
        wipe_contact=scene=='wipe' and case in ('primary','robot_contact')
        actors=[CartesianActor(env,i,integral=scene!='wipe',angular_integral=controller_parameters.get('angular_integral',False),joint_limit_avoidance=controller_parameters.get('joint_limit_avoidance',False),posture_margin=controller_parameters.get('posture_margin_rad',.05),posture_multistart=controller_parameters.get('posture_multistart',False),planned_posture_step=controller_parameters.get('planned_posture_step_rad'),max_translation=.01 if wipe_contact else .025 if scene=='wipe' else .05,max_rotation=controller_parameters.get('native_rotation_step_rad',.15),gripper_close_rate=controller_parameters.get('gripper_close_rate'))
                for i in range(len(env.robots))]
        joint_tracker=None
        if scene=='two-arm-handover' and controller_parameters.get('donor_low_pick_joint_tracking'):
            from esrb.controlled.native_joint_tracking import NativeJointTracking
            joint_tracker=NativeJointTracking(m,actors[0].robot,kp=controller_parameters['donor_low_pick_kp'],kd=controller_parameters['donor_low_pick_kd'])
        receiver_joint_tracker=None;receiver_approach_route=None;receiver_joint_command=None;receiver_retarget_attempts=[];receiver_last_retarget=-1000
        handover_grip_reference_ids=[None,None];handover_grip_references=[];handover_grip_contact_counts=[0,0]
        handover_dual_pose_hold=None
        handover_dual_pose_holds=[];handover_dual_pose_confirm_count=0
        handover_acquisition_reference=None;handover_acquisition_references=[]
        if scene=='two-arm-handover' and controller_parameters.get('receiver_checked_approach_joint_tracking'):
            from esrb.controlled.native_joint_tracking import NativeJointTracking
            receiver_joint_tracker=NativeJointTracking(m,actors[1].robot,kp=controller_parameters['donor_low_pick_kp'],kd=controller_parameters['donor_low_pick_kd'])
        roles=roles_for(m,d,scene,native_bin_floors=controller_parameters.get('native_bin_floor_registration',False))
        handover_native_pad_groups=None
        if scene=='two-arm-handover' and (controller_parameters.get('handover_grip_native_pad_only') or
                controller_parameters.get('handover_pose_hold_tracks_native_grasp')):
            handover_native_pad_groups=[[
                [m.geom(name).id for name in a.robot.gripper.important_geoms[key]]
                for key in ('left_fingerpad','right_fingerpad')] for a in actors]
        if scene!='wipe' and not roles['objects']:raise ValueError('task object identity unresolved')
        if joint_tracker is not None and controller_parameters.get('donor_loaded_joint_tracking'):
            joint_tracker.bind_payload(roles['objects'][0],actors[0].site)
        initial=identity(m,d);actions=[];native_success=False;success_ticks=0;seated_ticks=0;intervened=False;done=False;reward=0.
        receiver_side_plan=None;receiver_side_alternatives=None
        donor_withdraw_target=None;donor_withdraw_rotation=None;receiver_hold_rotation=None
        nut_plan=None;nut_plan_alternatives=None
        nut_transfer_route=None;nut_transfer_route_index=0;nut_guidance_active=False
        phase='approach';ticks=0;hold_ticks=0;receiver_ticks=0;receiver_stage='wait';receiver_parity=None;donor_stable=0;receiver_lift=None;handover_rotation=None;grasp_attempt=0;nut_stable=0;nut_exit_rotation=None;nut_release_tcp=None;anchors={};stages=['approach','descend','close','lift','transfer','lower','release','retreat','verify']
        receiver_parked=False;receiver_ready=controller_parameters.get('receiver_approach') not in ('underhand','side')
        handover_plan=None;handover_plan_alternatives=None
        handover_posture_arrived=False
        handover_joint_command=None
        handover_tracking_loss_ticks=0;handover_replanning=[]
        donor_loaded_phase=None;donor_loaded_command=None;donor_lift_plan=None
        handover_native_finish=None
        receiver_command_tcp=None;receiver_previous_stage=None
        controller_stop_reason=None
        load_start=None;load_active=False;nut_load_pose=None;nut_load_hold_ticks=0
        pick=None;goal=None;offset=np.zeros(3);grasp_rotation=actors[0].rot.copy();part_goal_rotation=None;part_release_tcp=None;part_release_rotation=None;stack_relative_rotation=None
        lift_command_tcp=None;part_lower_command_tcp=None
        can_interior_alignment_height=None;can_interior_committed=False;can_grip_reference=None;can_grip_attempt=None
        can_transfer_bias_reset=None
        descend_command_tcp=None;descend_attempt=None;stack_pick_xy=None;stack_pick_attempt=None
        nut_lower_command_tcp=None;nut_unload_anchor=None;nut_joint_command=None;nut_transfer_arrived=False;nut_release_posture=None
        nut_jam_contact_started=False;nut_jam_contact_ticks=0
        nut_jam_hold_tcp=None;nut_jam_hold_rotation=None;nut_jam_hold_posture=None;nut_jam_gripper_reference=None
        nut_geometry_jam=scene=='nut-assembly' and case=='jam' and controller_parameters.get('native_geometry_jam',False)
        native_hold_target=None;native_hold_rotation=None;native_hold_posture=None;native_hold_time=None
        nut_pick_offset=np.asarray(controller_parameters.get('nut_pick_offset_m',[.012,0.,.008]))
        nut_release_height=float(controller_parameters.get('nut_release_height_m',0.))
        can_pick_height=float(controller_parameters.get('can_pick_height_m',.025))
        stack_pick_height=float(controller_parameters.get('stack_pick_height_m',0.))
        can_pick_yaw=can_place_yaw=controller_parameters.get('can_wrist_yaw_rad',0.)
        donor_pick_plan=None;donor_pick_alternatives=[];donor_pick_joint_command=None;donor_pick_tracking_phase=None;donor_pick_phase_arrived=False;donor_descent_hold_z=None;donor_descent_aligned=False
        donor_reachable_posture_active=False;donor_pick_posture_updates=[]
        donor_pd_joint_command=None;donor_pd_arrived=False;donor_endpoint_fallback_attempts=[];donor_endpoint_tracking_active=False;donor_endpoint_tracking_phase=None;donor_initial_pick_route_reached=False
        donor_descent_settle_count=0;donor_descent_geometric_ready=False;donor_descent_joint_speed=0.
        donor_blocked_endpoint_reference=None;donor_blocked_endpoint_references=[]
        def release_blocked_endpoint(step,reason):
            nonlocal donor_blocked_endpoint_reference
            if donor_blocked_endpoint_reference is not None:
                donor_blocked_endpoint_reference.update(stop_control_exclusive=step,stop_time_s=float(d.time),stop_reason=reason)
                donor_blocked_endpoint_reference=None
        def handover_pick():
            if controller_parameters.get('donor_grasp_head'):
                return d.geom_xpos[m.geom('hammer_head').id].copy()+[0.,0.,.008]
            axis=d.geom_xmat[env.hammer_handle_geom_id].reshape(3,3)[:,2]
            return np.asarray(env._handle_xpos).copy()+controller_parameters.get('donor_handle_fraction',-.35)*env.hammer.handle_length*axis+[0.,0.,controller_parameters.get('donor_pick_height_m',.006)]
        if scene=='stack':
            b=roles['objects'][0];pick=d.xpos[b].copy()+[0.,0.,stack_pick_height]
            cube_b=m.body('cubeB_main').id;goal=d.xpos[cube_b].copy()+[0,0,.045]
            if controller_parameters.get('avoid_neighbor_grasp'):
                delta=d.xpos[cube_b]-d.xpos[b];yaw=np.arctan2(delta[1],delta[0])+np.pi/2;c,s=np.cos(yaw),np.sin(yaw)
                grasp_rotation=np.array([[c,s,0.],[s,-c,0.],[0.,0.,-1.]])
                alternate=grasp_rotation@np.diag([-1.,-1.,1.])
                if np.trace(actors[0].home_rotation.T@alternate)>np.trace(actors[0].home_rotation.T@grasp_rotation):grasp_rotation=alternate
            if controller_parameters.get('stack_face_aligned_grasp'):
                grasp_rotation=face_aligned_stack_grasp(d.xmat[b].reshape(3,3),d.xpos[cube_b]-d.xpos[b],actors[0].home_rotation)
            relative=d.xmat[cube_b].reshape(3,3).T@d.xmat[b].reshape(3,3)
            yaw=round(np.arctan2(relative[1,0],relative[0,0])/(np.pi/2))*(np.pi/2);c,s=np.cos(yaw),np.sin(yaw)
            stack_relative_rotation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        elif scene=='pickplacecan':
            b=roles['objects'][0];pick=d.xpos[b].copy()+[0,0,can_pick_height]
            if controller_parameters.get('can_grasp_half_turn'):grasp_rotation=grasp_rotation@np.diag([-1.,-1.,1.])
            if 'can_wrist_yaw_rad' in controller_parameters:
                yaw=controller_parameters['can_wrist_yaw_rad']
                if controller_parameters.get('radial_can_grasp'):
                    base=d.xpos[m.body('robot0_base').id]
                    yaw=np.arctan2(pick[1]-base[1],pick[0]-base[0])+np.pi/2
                    can_pick_yaw=yaw
                c,s=np.cos(yaw),np.sin(yaw)
                grasp_rotation=np.array([[c,s,0.],[s,-c,0.],[0.,0.,-1.]])
                if controller_parameters.get('can_wrist_tilt_rad'):
                    angle=controller_parameters['can_wrist_tilt_rad'];jaw=np.array([c,s,0.])
                    approach=np.sin(angle)*np.array([s,-c,0.])+np.cos(angle)*np.array([0.,0.,-1.])
                    grasp_rotation=np.column_stack((jaw,np.cross(approach,jaw),approach))
            idx=next(i for i,o in enumerate(env.objects) if 'Can' in o.name)
            goal=env.target_bin_placements[idx].copy()+controller_parameters.get('bin_offset_m',[-.025,-.045,.090]);offset=np.array([0.,0.,can_pick_height])
            if controller_parameters.get('radial_can_grasp'):
                base=d.xpos[m.body('robot0_base').id];can_place_yaw=np.arctan2(goal[1]-base[1],goal[0]-base[0])+np.pi/2
            orientation=d.xmat[b].reshape(3,3);yaw=np.arctan2(orientation[1,0],orientation[0,0]);c,s=np.cos(yaw),np.sin(yaw)
            part_goal_rotation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        elif scene=='nut-assembly':
            b=roles['objects'][0];sid=env.object_site_ids[0]
            pick=d.site_xpos[sid].copy()+d.xmat[b].reshape(3,3)@nut_pick_offset;offset=pick-d.xpos[b]
            # Preserve the sampled nut yaw; the square symmetry is checked separately.
            mat=d.xmat[b].reshape(3,3);yaw=np.arctan2(mat[1,0],mat[0,0])
            c,s=np.cos(yaw+np.pi/2),np.sin(yaw+np.pi/2);grasp_rotation=np.array([[c,s,0],[s,-c,0],[0,0,-1.]])
            if controller_parameters.get('nearest_grasp_yaw'):
                alternate=grasp_rotation@np.diag([-1.,-1.,1.])
                current=d.site_xmat[actors[0].site].reshape(3,3)
                if np.trace(current.T@alternate)>np.trace(current.T@grasp_rotation):grasp_rotation=alternate
            aligned_yaw=round(yaw/(np.pi/2))*(np.pi/2)
            c,s=np.cos(aligned_yaw),np.sin(aligned_yaw)
            nut_rotation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
            nut_goal=np.r_[d.xpos[env.peg1_body_id][:2],env.table_offset[2]+.01]
            goal=nut_goal+nut_rotation@np.array([.066,0.,.008])
        elif scene=='two-arm-handover':
            b=roles['objects'][0]
            axis=d.geom_xmat[env.hammer_handle_geom_id].reshape(3,3)[:,2]
            pick=handover_pick()
            goal=np.asarray(controller_parameters.get('handover_goal_m',[0.,.02,1.18]),dtype=float);offset=pick-d.xpos[b]
            if 'receiver_grip_height_m' in controller_parameters:
                side=np.asarray(controller_parameters['receiver_side_axis'],dtype=float);side/=np.linalg.norm(side)
                difference=controller_parameters['receiver_handle_fraction']-controller_parameters['donor_handle_fraction']
                goal[2]=controller_parameters['receiver_grip_height_m']-difference*env.hammer.handle_length*handover_direction[2]+.006+.006*side[2]
            axis=d.geom_xmat[env.hammer_handle_geom_id].reshape(3,3)[:,2]
            yaw=np.arctan2(axis[1],axis[0])+(0. if controller_parameters.get('donor_grasp_head') else np.pi/2);c,s=np.cos(yaw),np.sin(yaw)
            grasp_rotation=np.array([[c,s,0],[s,-c,0],[0,0,-1.]])
            alternate=grasp_rotation@np.diag([-1.,-1.,1.])
            current=d.site_xmat[actors[0].site].reshape(3,3)
            if np.trace(current.T@alternate)>np.trace(current.T@grasp_rotation):grasp_rotation=alternate
        if scene=='two-arm-handover' and case not in ('robot_contact','task_failure') and controller_parameters.get('donor_pick_geometry'):
            from esrb.controlled.kinematics import unloaded_pick_plan
            actor=actors[0]
            donor_pick_plan,donor_pick_alternatives=unloaded_pick_plan(m,d,actor.robot._ref_joint_indexes,actor.site,b,pick,grasp_rotation,
                margin=controller_parameters.get('posture_margin_rad',.15),clearance=controller_parameters['donor_path_clearance_m'],
                environment_clearance=controller_parameters['donor_environment_clearance_m'],joint_step=controller_parameters['donor_path_joint_step_rad'],
                approach_heights=controller_parameters.get('donor_pick_approach_heights_m',(.15,)),
                ik_tolerance=controller_parameters.get('donor_pick_ik_tolerance',.005),
                posture_iterations=controller_parameters.get('donor_pick_posture_iterations',240),
                check_self=controller_parameters.get('donor_pick_check_self',False))
            grasp_rotation=np.asarray(donor_pick_plan['rotation'])
        if scene not in ('wipe','two-arm-handover'):
            roles['goals'][str(b)]=dict(position=(nut_goal if scene=='nut-assembly' else goal-offset).tolist(),
                tolerance_m=[.015,.015,.015] if scene!='pickplacecan' else [.04,.04,.05])
            if scene=='stack' and controller_parameters.get('relative_stack_goal'):
                roles['goals'][str(b)].update(position=[0.,0.,.045],parent_body=cube_b)
                roles['goal_bodies'][str(b)]=cube_b
            if scene=='pickplacecan' and controller_parameters.get('inside_bin_release'):
                # A valid release starts with the can overlapping its destination
                # compartment, then settles on its floor. Derive the vertical
                # corridor from the model, rather than a controller phase label.
                bin_body=m.body('bin2').id
                shapes=[g for g in range(m.ngeom) if m.geom_bodyid[g]==bin_body and m.geom_contype[g]]
                floor_shape=min(shapes,key=lambda g:float(d.geom_xpos[g,2]+m.geom_size[g,2]))
                floor=float(d.geom_xpos[floor_shape,2]+m.geom_size[floor_shape,2])
                rim=max(float(d.geom_xpos[g,2]+m.geom_size[g,2]) for g in shapes)
                object_shape=roles['part_geoms'][str(b)][0]
                half_height=float(np.abs(d.geom_xmat[object_shape].reshape(3,3)[2])@m.geom_size[object_shape])
                center_offset=float(d.geom_xpos[object_shape,2]-d.xpos[b,2])
                lower=floor+half_height-center_offset-.003
                upper=rim+half_height-center_offset+.003
                half_xy=np.abs(d.geom_xmat[object_shape].reshape(3,3)[:2])@m.geom_size[object_shape]
                roles['goals'][str(b)]['position'][:2]=env.target_bin_placements[idx,:2].tolist()
                roles['goals'][str(b)]['tolerance_m'][:2]=(np.asarray(env.bin_size[:2])/4-half_xy-.01).tolist()
                roles['goals'][str(b)]['position'][2]=(lower+upper)/2
                roles['goals'][str(b)]['tolerance_m'][2]=(upper-lower)/2
                roles['bin_release_geometry']=dict(floor_geom=floor_shape,bin_body=bin_body,
                    floor_z_m=floor,rim_z_m=rim,object_geom=object_shape,
                    standing_body_center_z_m=floor+half_height-center_offset,
                    center_z_interval_m=[lower,upper],contact_tolerance_m=.003)
        with Recorder(m,d,folder/'raw',roles,record_hz=request.get('record_hz',50)) as rec:
            def forcing(model,data):
                if joint_tracker is not None:joint_tracker.apply(data)
                if receiver_joint_tracker is not None:receiver_joint_tracker.apply(data)
                if not intervened or not roles['objects']:return
                if case in ('overload','eccentric_torque') and not load_active:return
                b0=roles['objects'][0]
                if case in ('overload','eccentric_torque'):
                    f=np.array([0.,0.,-20.])
                    r=np.asarray(request.get('program',{}).get('fixture_lever_arm_m',[.05,0.,0.]),dtype=float)
                    data.xfrc_applied[b0,:]=np.r_[f,np.cross(r,f) if case=='eccentric_torque' else np.zeros(3)]
                elif case=='jam':
                    if nut_geometry_jam:return
                    parts=set(roles['part_geoms'][str(b0)])
                    touch=any((c.geom1 in parts)!=(c.geom2 in parts) and
                              c.geom1 not in roles['pads'] and c.geom2 not in roles['pads'] and c.dist<=0 for c in data.contact)
                    if touch and b0 not in anchors:anchors[b0]=data.xpos[b0].copy()
                    if b0 in anchors:
                        v=data.qvel[model.body_dofadr[b0]:model.body_dofadr[b0]+3]
                        data.xfrc_applied[b0,:3]=np.clip(5000.*(anchors[b0]-data.xpos[b0])-20.*v,-100.,100.)
            rec.forcing=forcing
            for step in range(kwargs['horizon']):
                actor=actors[0];ticks+=1;holding=False;phase_position_goal=None
                if phase!='descend':
                    donor_descent_settle_count=0;donor_descent_geometric_ready=False;donor_descent_joint_speed=0.
                    release_blocked_endpoint(step,'descent ended')
                dual_native_state=None;dual_native_normal=None
                if scene=='two-arm-handover' and controller_parameters.get('handover_pose_hold_tracks_native_grasp'):
                    dual_native_state=[bool(x) for x in env._get_task_info()[:2]]
                    eligible=(phase=='transfer' and case!='primary' and receiver_stage=='close' and donor_withdraw_target is None)
                    dual_native_normal=np.zeros((2,2))
                    parts=set(roles['part_geoms'][str(b)])
                    for arm in range(2):
                        contact_parts=parts if arm==0 else {m.geom('hammer_handle').id}
                        for ci,contact in enumerate(d.contact):
                            if contact.dist>0:continue
                            for side,pads in enumerate(handover_native_pad_groups[arm]):
                                if (contact.geom1 in contact_parts and contact.geom2 in pads) or (contact.geom2 in contact_parts and contact.geom1 in pads):
                                    wrench=np.zeros(6);mujoco.mj_contactForce(m,d,ci,wrench)
                                    dual_native_normal[arm,side]+=max(0.,float(wrench[0]))
                    if (controller_parameters.get('handover_bound_contact_acquisition') and eligible
                            and handover_acquisition_reference is None and handover_grip_reference_ids[1] is None
                            and np.any(dual_native_normal[1]>.01)):
                        from esrb.controlled.grip_acquisition import limit_acquisition_compression
                        handover_acquisition_reference=limit_acquisition_compression(actors[1].robot,m,d,
                            controller_parameters['handover_loaded_grip_compression_m'])
                        handover_acquisition_reference.update(identifier=len(handover_acquisition_references),
                            step=step,time_s=float(d.time),arm=1,actual_pad_normal_n=dual_native_normal[1].tolist(),
                            stop_control_exclusive=None)
                        handover_acquisition_references.append(handover_acquisition_reference)
                    positive=eligible and all(dual_native_state) and bool(np.all(dual_native_normal>.01))
                    handover_dual_pose_confirm_count=handover_dual_pose_confirm_count+1 if positive else 0
                    if handover_dual_pose_hold is not None and (not eligible or not all(dual_native_state)):
                        handover_dual_pose_hold.update(stop_control_exclusive=step,stop_time_s=float(d.time),
                            stop_reason='transfer phase/release ended' if not eligible else 'actual native grasp lost',
                            stop_native_grasp_state=dual_native_state)
                        handover_dual_pose_hold=None
                if (scene=='two-arm-handover' and controller_parameters.get('handover_hold_measured_dual_grasp_pose')
                        and handover_dual_pose_hold is None and phase=='transfer' and case!='primary'
                        and receiver_stage=='close' and donor_withdraw_target is None
                        and all(x is not None for x in handover_grip_reference_ids)
                        and all(env._get_task_info()[:2])
                        and (not controller_parameters.get('handover_pose_hold_tracks_native_grasp') or
                            handover_dual_pose_confirm_count>=controller_parameters['handover_pose_hold_confirm_controls'])):
                    # Both physically verified grasps now constrain one rigid
                    # tool. Retain the measured wrist poses instead of chasing
                    # each small tool displacement with conflicting arm goals.
                    # The original consecutive receiver-confirmation wait and
                    # subsequent opening/withdrawal remain in force.
                    handover_dual_pose_hold=dict(step=step,time_s=float(d.time),
                        grip_reference_ids=list(handover_grip_reference_ids),
                        positions_m=[d.site_xpos[a.site].tolist() for a in actors],
                        rotations=[d.site_xmat[a.site].reshape(3,3).tolist() for a in actors],
                        postures_rad=[d.qpos[np.asarray(a.robot._ref_joint_pos_indexes,dtype=int)].tolist() for a in actors],
                        scope='Measured native cached wrist poses at first source-verified bilateral dual grasp; original confirmation wait, native limits and external loads unchanged.')
                    if controller_parameters.get('handover_pose_hold_tracks_native_grasp'):
                        handover_dual_pose_hold.update(identifier=len(handover_dual_pose_holds),
                            native_positive_confirm_controls=handover_dual_pose_confirm_count,
                            native_pad_normal_n=dual_native_normal.tolist(),stop_control_exclusive=None)
                        handover_dual_pose_holds.append(handover_dual_pose_hold)
                dual_pose_hold_active=(handover_dual_pose_hold is not None and donor_withdraw_target is None and phase=='transfer')
                dual_actor_flags=None
                if joint_tracker is not None:joint_tracker.target=None;joint_tracker.payload_scale=0.
                if (phase not in ('approach','descend') or
                        donor_endpoint_tracking_phase is not None and phase!=donor_endpoint_tracking_phase):
                    donor_endpoint_tracking_active=False;donor_endpoint_tracking_phase=None;donor_initial_pick_route_reached=False
                    if controller_parameters.get('donor_track_descend_endpoint'):donor_pd_joint_command=None
                if receiver_joint_tracker is not None:receiver_joint_tracker.target=None
                if donor_reachable_posture_active and phase not in ('approach','descend'):
                    actor.planned_posture=None;actor.posture_ticks=0;actor.position_bias[:]=0.;actor.angular_bias[:]=0.;donor_reachable_posture_active=False
                receiver_motion_goal=None;receiver_command_position=None
                receiver_acquisition_centering=None
                receiver_pad_depth_reference=None
                receiver_stage_endpoint=None;receiver_descent_ready=True;receiver_endpoint_reached=False
                if scene=='stack' and controller_parameters.get('relative_stack_goal'):
                    goal=d.xpos[cube_b]+d.xmat[cube_b].reshape(3,3)@np.array([0.,0.,.045])
                    part_goal_rotation=d.xmat[cube_b].reshape(3,3)@stack_relative_rotation
                if scene=='wipe':
                    # Markers are read by this engineering controller, not by an Agent.
                    markers=[marker for marker in env.model.mujoco_arena.markers if marker not in env.wiped_markers]
                    positions=[d.xpos[m.body(marker.root_body).id].copy() for marker in markers]
                    center=min(positions,key=lambda p:float(np.linalg.norm(p[:2]-d.site_xpos[actor.site,:2]))) if positions else np.asarray(env.table_offset)
                    target=center+np.array([0.,0.,-.004])
                    if wipe_contact:
                        # Rotate away from the table before descending. Preserve
                        # the reset yaw instead of winding joint 7 into its limit.
                        target=np.asarray(env.table_offset)+[-.15,0.,.26 if step<70 else -controller_parameters.get('contact_depth_m',.14)]+np.asarray(controller_parameters.get('contact_offset_m',[0.,0.,0.]))
                        intervened=True
                    if case in ('overload','eccentric_torque') and step>20:intervened=True
                    phase='wipe';close=False
                else:
                    # Robosuite samples some objects before gravity settling.
                    # Track actual object pose while approaching, instead of
                    # assuming the sampled reset pose remains the grasp pose.
                    if phase=='approach' or scene in ('nut-assembly','two-arm-handover','pickplacecan','stack') and phase in ('descend','close'):
                        if scene=='nut-assembly':pick=d.site_xpos[env.object_site_ids[0]].copy()+d.xmat[b].reshape(3,3)@nut_pick_offset
                        elif scene=='two-arm-handover':
                            axis=d.geom_xmat[env.hammer_handle_geom_id].reshape(3,3)[:,2]
                            pick=handover_pick()
                        else:pick=d.xpos[b].copy()+([0,0,can_pick_height] if scene=='pickplacecan' else [0,0,stack_pick_height] if scene=='stack' else [0,0,0])
                    if (scene=='stack' and controller_parameters.get('stack_fixed_pick_xy') or
                        scene in ('pickplacecan','two-arm-handover','nut-assembly') and controller_parameters.get('fixed_pick_xy')):
                        if phase=='approach':stack_pick_xy=None
                        if phase in ('descend','close'):
                            if stack_pick_xy is None or stack_pick_attempt!=grasp_attempt:
                                stack_pick_xy=pick[:2].copy();stack_pick_attempt=grasp_attempt
                            pick[:2]=stack_pick_xy
                    close=phase in ('close','lift','transfer','lower')
                    if controller_parameters.get('explicit_release_variants') and case in ('baseline','seated_release') and phase=='release' and ticks<=controller_parameters.get('release_delay_steps',0):close=True
                    if phase=='approach':target=pick+[0,0,donor_pick_plan['approach_height_m'] if donor_pick_plan is not None else .15]
                    elif phase in ('descend','close'):target=pick
                    elif phase=='lift':target=pick+[0,0,.20]
                    elif phase=='transfer':target=goal+[0,0,controller_parameters.get('placement_cruise_height_m',.10 if scene=='pickplacecan' else .18)]
                    elif phase in ('lower','release'):target=goal
                    else:target=goal+[0,0,.18]
                    if phase in ('descend','close') and controller_parameters.get('verified_pickup'):
                        target=target+[0.,0.,(0.,-.003,.003)[grasp_attempt]]
                    if scene=='two-arm-handover' and phase in ('transfer','lower','release'):
                        target=goal.copy()
                    if scene=='two-arm-handover' and case!='primary':close=phase not in ('approach','descend') and receiver_ticks<handover_confirm_steps
                    if phase=='close' and ticks>25:
                        # Keep the measured TCP/object offset for transport.
                        grasp_offset=d.site_xpos[actor.site]-d.xpos[b]
                    if phase in ('transfer','lower','release','retreat','verify') and scene in ('stack','pickplacecan'):
                        target=np.asarray(target)+grasp_offset-(offset if scene=='pickplacecan' else 0.)
                    if case=='primary' and phase=='transfer' and ticks>=controller_parameters.get('release_delay_steps',0):intervened=True
                    if case=='primary' and intervened:close=False
                    if case in ('overload','eccentric_torque','jam') and phase=='lower':intervened=True
                    if case=='legal_hold' and phase=='transfer' and hold_ticks<int(round(.4*controller_parameters.get('legal_hold_steps',60))):
                        target=d.site_xpos[actor.site].copy();hold_ticks+=1;intervened=True;holding=True
                if case=='task_failure':
                    target=actor.home;close=False
                    stop=(request['program'].get('stop_after') or 25) if isinstance(request.get('program'),dict) else 25
                    if step>=stop:break
                if case=='robot_contact' and scene!='wipe':
                    target=np.r_[actor.home[:2],float(env.table_offset[2])-.02] if hasattr(env,'table_offset') else np.array([0,0,.75])
                    target=target+np.asarray(controller_parameters.get('contact_offset_m',[0.,0.,0.]))
                    close=False;intervened=True
                    if step>=300:break
                rotation=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]]) if scene=='nut-assembly' and phase in ('transfer','lower','release','retreat','verify') else grasp_rotation
                if phase=='descend' and controller_parameters.get('native_descent_step_m'):
                    phase_position_goal=np.asarray(target).copy()
                    if scene=='two-arm-handover' and controller_parameters.get('donor_alignment_gated_descent'):
                        actual=d.site_xpos[actor.site];relative=rotation.T@d.site_xmat[actor.site].reshape(3,3)
                        donor_descent_aligned=(np.linalg.norm(actual[:2]-target[:2])<.003 and (np.trace(relative)-1)/2>np.cos(.025))
                        donor_descent_geometric_ready=donor_descent_aligned
                        if controller_parameters.get('donor_descent_settle_confirm_controls'):
                            donor_descent_joint_speed=float(np.max(abs(d.qvel[joint_tracker.v])))
                            if not donor_descent_geometric_ready:donor_descent_settle_count=0
                            elif donor_descent_hold_z is not None:
                                donor_descent_settle_count=(donor_descent_settle_count+1 if donor_descent_joint_speed<controller_parameters['donor_descent_settle_velocity_rads'] else 0)
                                donor_descent_aligned=donor_descent_settle_count>=controller_parameters['donor_descent_settle_confirm_controls']
                            else:donor_descent_settle_count=0
                        if not donor_descent_aligned:
                            if donor_descent_hold_z is None:
                                donor_descent_hold_z=float(actual[2]);actor.position_bias[2]=0.
                            target=np.asarray(target).copy();target[2]=donor_descent_hold_z+controller_parameters.get('donor_blocked_descent_retreat_m',0.)
                            descend_command_tcp=target.copy()
                        elif donor_descent_hold_z is not None:
                            donor_descent_hold_z=None;descend_command_tcp=actual.copy()
                        if donor_descent_aligned:release_blocked_endpoint(step,'alignment settled')

                    if descend_command_tcp is None or descend_attempt!=grasp_attempt:
                        descend_command_tcp=d.site_xpos[actor.site].copy();descend_attempt=grasp_attempt
                    descent_goal=(target if scene=='two-arm-handover' and controller_parameters.get('donor_track_descend_endpoint') and not donor_descent_aligned else phase_position_goal)
                    descend_command_tcp=position_waypoint(descend_command_tcp,descent_goal,controller_parameters['native_descent_step_m'])
                    target=descend_command_tcp.copy()
                if phase=='lift' and controller_parameters.get('native_lift_step_m'):
                    phase_position_goal=np.asarray(target).copy()
                    if lift_command_tcp is None:lift_command_tcp=d.site_xpos[actor.site].copy()
                    lift_command_tcp=position_waypoint(lift_command_tcp,target,controller_parameters['native_lift_step_m'])
                    target=lift_command_tcp.copy()
                if scene=='two-arm-handover' and phase in ('approach','descend') and donor_pick_plan is not None:
                    if not donor_pick_plan['available']:
                        controller_stop_reason='no unloaded donor pick path clears the declared geometry margins'
                        break
                    from esrb.controlled.kinematics import posture_waypoint
                    plan=donor_pick_plan['phases'][0 if phase=='approach' else 1]
                    reference=np.asarray(plan['selected']['posture_reference_rad']);joints=np.asarray(actor.robot._ref_joint_indexes,dtype=int)
                    if not controller_parameters.get('donor_pick_joint_guidance',True):
                        # Retain the native local posture solve while picking.
                        # A distant final-pick null reference can disturb a
                        # Cartesian descent before its pose has caught up.
                        actor.planned_posture=None
                        full_height_tracking=(donor_pick_plan['approach_height_m']>=.15 and controller_parameters.get('donor_track_full_height_pick') and
                            (not controller_parameters.get('donor_full_height_endpoint_tracking_only') or
                             (phase=='approach' or phase=='descend' and controller_parameters.get('donor_track_descend_endpoint')) and ticks>=controller_parameters['donor_full_height_tracking_delay_steps'] and
                             (np.linalg.norm(d.site_xpos[actor.site]-target)<.025 or donor_endpoint_tracking_active)))
                        checked_pick_tracking=controller_parameters.get('donor_follow_checked_initial_pick_route',False)
                        full_height_tracking=full_height_tracking or checked_pick_tracking
                        if (controller_parameters.get('donor_reachable_pick_posture') and
                                (donor_pick_plan['approach_height_m']<.15 or full_height_tracking)):
                            from esrb.controlled.kinematics import posture
                            local_endpoint=full_height_tracking and controller_parameters.get('donor_full_height_endpoint_tracking_only')
                            if checked_pick_tracking:
                                donor_endpoint_tracking_active=True;donor_endpoint_tracking_phase=phase
                                if (phase=='approach' and donor_pd_joint_command is not None and
                                        np.max(abs(donor_pd_joint_command-reference))<1e-9 and
                                        np.max(abs(d.qpos[m.jnt_qposadr[joints]]-reference))<.01 and
                                        np.max(abs(d.qvel[joint_tracker.v]))<.03):donor_initial_pick_route_reached=True
                            initial_route=checked_pick_tracking and phase=='approach' and not donor_initial_pick_route_reached
                            if initial_route:reachable=reference.copy();error=plan['selected']['ik_error']
                            else:
                                reachable,error=posture(m,actor.posture_scratch,d,joints,actor.site,target,rotation,
                                    initial_reference=(d.qpos[m.jnt_qposadr[joints]] if full_height_tracking and controller_parameters.get('donor_full_height_endpoint_tracking_only') else reference),iterations=controller_parameters['donor_pick_posture_iterations'],
                                    margin=controller_parameters.get('posture_margin_rad',.15),
                                    linear_tolerance=.0001 if local_endpoint else .001,
                                    angular_tolerance=.001 if local_endpoint else .01)
                            endpoint_eligible=True
                            if local_endpoint:
                                from esrb.controlled.kinematics import CarriedPathChecker
                                checker=CarriedPathChecker(m,d,joints,actor.site,b,clearance=.005,
                                    environment_clearance=controller_parameters.get('donor_environment_clearance_m',.015),joint_step=.01,carry=False,check_self=True,
                                    allow_buffer_escape=True)
                                options=[]
                                retain_endpoint=(controller_parameters.get('donor_retain_blocked_endpoint') and phase=='descend' and not donor_descent_aligned)
                                if donor_blocked_endpoint_reference is not None:
                                    saved=donor_blocked_endpoint_reference
                                    same_position=np.max(abs(np.asarray(saved['target_position_m'])-target))<=controller_parameters['donor_endpoint_retarget_position_m']
                                    same_rotation=(np.trace(np.asarray(saved['target_rotation']).T@rotation)-1)/2>=np.cos(controller_parameters['donor_endpoint_retarget_rotation_rad'])
                                    if not retain_endpoint:release_blocked_endpoint(step,'descent no longer held')
                                    elif not (same_position and same_rotation):release_blocked_endpoint(step,'held Cartesian goal changed')
                                    else:
                                        retained=np.asarray(saved['reference_rad']);path=checker.evaluate(retained)
                                        scratch=actor.posture_scratch;scratch.qpos[:]=d.qpos;scratch.qpos[m.jnt_qposadr[joints]]=retained
                                        scratch.mocap_pos[:]=d.mocap_pos;scratch.mocap_quat[:]=d.mocap_quat;mujoco.mj_kinematics(m,scratch)
                                        linear=np.asarray(target)-scratch.site_xpos[actor.site]
                                        angle=np.arccos(np.clip((np.trace(rotation.T@scratch.site_xmat[actor.site].reshape(3,3))-1)/2,-1.,1.))
                                        retained_error=float(np.sqrt(linear@linear+(.25*angle)**2))
                                        eligible=retained_error<controller_parameters['donor_pick_ik_tolerance'] and path['status']=='PASS'
                                        if eligible:
                                            options.append(dict(origin='retained-held-endpoint',ik_error=retained_error,path=path,eligible=True,
                                                reference_rad=retained.tolist(),travel_rad=float(np.linalg.norm(retained-d.qpos[m.jnt_qposadr[joints]]))))
                                        else:release_blocked_endpoint(step,'retained path no longer eligible')
                                if not options:
                                    for origin in (('checked-initial-route',) if initial_route else ('actual','planned')):
                                        if origin=='planned':
                                            reachable,error=posture(m,actor.posture_scratch,d,joints,actor.site,target,rotation,
                                                initial_reference=reference,iterations=controller_parameters['donor_pick_posture_iterations'],
                                                margin=controller_parameters.get('posture_margin_rad',.15),
                                                linear_tolerance=.0001,angular_tolerance=.001)
                                        path=checker.evaluate(reachable)
                                        eligible=error<controller_parameters['donor_pick_ik_tolerance'] and path['status']=='PASS'
                                        options.append(dict(origin=origin,ik_error=error,path=path,eligible=eligible,
                                            reference_rad=reachable.tolist(),travel_rad=float(np.linalg.norm(reachable-d.qpos[m.jnt_qposadr[joints]]))))
                                if (controller_parameters.get('donor_checked_nullspace_endpoint') and not initial_route
                                        and phase=='approach' and not any(option['eligible'] for option in options)):
                                    from esrb.controlled.kinematics import nullspace_endpoint_options
                                    options.extend(nullspace_endpoint_options(m,actor.posture_scratch,d,joints,actor.site,
                                        target,rotation,np.asarray(options[0]['reference_rad']),checker,
                                        iterations=controller_parameters['donor_pick_posture_iterations'],
                                        margin=controller_parameters.get('posture_margin_rad',.15)))
                                selected=min(options,key=lambda option:(not option['eligible'],option['travel_rad'],option['ik_error']))
                                reachable=np.asarray(selected['reference_rad']);error=selected['ik_error'];path=selected['path']
                                endpoint_eligible=selected['eligible']
                                if retain_endpoint and endpoint_eligible and donor_blocked_endpoint_reference is None:
                                    donor_blocked_endpoint_reference=dict(identifier=len(donor_blocked_endpoint_references),step=step,time_s=float(d.time),
                                        target_position_m=np.asarray(target).tolist(),target_rotation=np.asarray(rotation).tolist(),
                                        reference_rad=reachable.tolist(),captured_joint_position_rad=d.qpos[m.jnt_qposadr[joints]].tolist(),
                                        source_origin=selected['origin'],capture_ik_error=error,capture_path=path,stop_control_exclusive=None,
                                        scope='Retain a checked unloaded endpoint while original descent alignment is held; original motor gains/bounds and geometry margins remain active.')
                                    donor_blocked_endpoint_references.append(donor_blocked_endpoint_reference)
                                if endpoint_eligible and controller_parameters.get('donor_latch_endpoint_tracking'):
                                    donor_endpoint_tracking_active=True;donor_endpoint_tracking_phase=phase
                                donor_endpoint_fallback_attempts.append(dict(step=step,phase=phase,ik_error=error,path=path,
                                    eligible=endpoint_eligible,candidate_reference_rad=reachable.tolist(),
                                    target_position_m=np.asarray(target).tolist(),options=options,selected_origin=selected['origin']))
                                if controller_parameters.get('donor_retain_blocked_endpoint'):
                                    donor_endpoint_fallback_attempts[-1]['retained_reference_id']=(donor_blocked_endpoint_reference['identifier'] if donor_blocked_endpoint_reference is not None else None)
                            if joint_tracker is not None and (endpoint_eligible or donor_endpoint_tracking_active):
                                wanted=np.asarray(target).copy();wanted_rotation=np.asarray(rotation).copy()
                                if phase_position_goal is None:phase_position_goal=wanted.copy()
                                actual=d.qpos[m.jnt_qposadr[joints]]
                                if donor_pd_joint_command is None:donor_pd_joint_command=actual.copy()
                                previous_joint_command=donor_pd_joint_command.copy()
                                if error<controller_parameters['donor_pick_ik_tolerance'] and np.max(abs(actual-donor_pd_joint_command))<controller_parameters['donor_low_pick_joint_tracking_tolerance_rad']:
                                    if local_endpoint and controller_parameters.get('donor_latch_endpoint_tracking'):
                                        from esrb.controlled.kinematics import joint_line_waypoint
                                        if endpoint_eligible:
                                            proposed=joint_line_waypoint(donor_pd_joint_command,reachable,controller_parameters['donor_low_pick_joint_step_rad'])
                                            if phase=='descend' and not donor_descent_aligned and controller_parameters.get('donor_track_descend_endpoint'):
                                                scratch=actor.posture_scratch;scratch.qpos[:]=d.qpos;scratch.qpos[m.jnt_qposadr[joints]]=previous_joint_command;mujoco.mj_kinematics(m,scratch)
                                                minimum_z=min(donor_descent_hold_z,float(scratch.site_xpos[actor.site,2]));accepted=previous_joint_command.copy()
                                                for half in range(9):
                                                    trial=previous_joint_command+(proposed-previous_joint_command)*(.5**half)
                                                    scratch.qpos[:]=d.qpos;scratch.qpos[m.jnt_qposadr[joints]]=trial;mujoco.mj_kinematics(m,scratch)
                                                    if scratch.site_xpos[actor.site,2]>=minimum_z-1e-12:accepted=trial;break
                                                if (controller_parameters.get('donor_held_plane_correction') and
                                                        np.array_equal(accepted,previous_joint_command) and
                                                        not np.array_equal(proposed,previous_joint_command)):
                                                    from esrb.controlled.kinematics import held_plane_waypoint
                                                    curved,receipt=held_plane_waypoint(m,scratch,d,joints,actor.site,
                                                        previous_joint_command,reachable,controller_parameters['donor_low_pick_joint_step_rad'],
                                                        minimum_z,margin=controller_parameters['posture_margin_rad'])
                                                    receipt.update(reference_rad=curved.tolist(),previous_reference_rad=previous_joint_command.tolist(),
                                                        original_proposed_reference_rad=proposed.tolist(),scope='Scratch geometric held-plane correction only; original collision margins and actual native motion remain required.')
                                                    if receipt['status']=='PROPOSED_GEOMETRY_ONLY':
                                                        correction_path=checker.evaluate(curved);receipt['path']=correction_path
                                                        if correction_path['status']=='PASS':accepted=curved
                                                    receipt['selected']=bool(not np.array_equal(accepted,previous_joint_command))
                                                    donor_endpoint_fallback_attempts[-1]['held_plane_correction']=receipt
                                                proposed=accepted
                                            donor_pd_joint_command=proposed
                                    else:
                                        donor_pd_joint_command=donor_pd_joint_command+np.clip(reachable-donor_pd_joint_command,
                                            -controller_parameters['donor_low_pick_joint_step_rad'],controller_parameters['donor_low_pick_joint_step_rad'])
                                joint_tracker.target=donor_pd_joint_command.copy()
                                joint_tracker.velocity_target=(donor_pd_joint_command-previous_joint_command)*kwargs['control_freq']
                                donor_pd_arrived=(endpoint_eligible and error<controller_parameters['donor_pick_ik_tolerance'] and
                                    np.max(abs(actual-reachable))<controller_parameters['donor_low_pick_joint_tracking_tolerance_rad'] and
                                    np.max(abs(d.qvel[joint_tracker.v]))<.03 and
                                    (np.trace(wanted_rotation.T@d.site_xmat[actor.site].reshape(3,3))-1)/2>np.cos(.025))
                                scratch=actor.posture_scratch;scratch.qpos[:]=d.qpos;scratch.qpos[m.jnt_qposadr[joints]]=donor_pd_joint_command
                                mujoco.mj_kinematics(m,scratch);target=scratch.site_xpos[actor.site].copy();rotation=scratch.site_xmat[actor.site].reshape(3,3).copy()
                            elif joint_tracker is None and error<controller_parameters['donor_pick_ik_tolerance']:actor.planned_posture=reachable
                            donor_reachable_posture_active=endpoint_eligible
                            if step%10==0:donor_pick_posture_updates.append(dict(step=step,phase=phase,
                                current_target_m=np.asarray(target).tolist(),ik_error=error,
                                applied_null_reference=actor.planned_posture.tolist() if actor.planned_posture is not None else None))
                    else:
                        if donor_pick_tracking_phase!=phase:
                            donor_pick_tracking_phase=phase;donor_pick_joint_command=d.qpos[m.jnt_qposadr[joints]].copy();donor_pick_phase_arrived=False
                            actor.position_bias[:]=0.;actor.angular_bias[:]=0.
                        final_rotation=np.asarray(plan['rotation']);relative=final_rotation.T@d.site_xmat[actor.site].reshape(3,3)
                        followed=(np.linalg.norm(d.site_xpos[actor.site]-plan['target_position_m'])<.003 and (np.trace(relative)-1)/2>np.cos(.025))
                        donor_pick_phase_arrived=donor_pick_phase_arrived or followed or np.linalg.norm(d.qpos[m.jnt_qposadr[joints]]-reference)<.08
                        if not donor_pick_phase_arrived:
                            if phase_position_goal is None:phase_position_goal=np.asarray(plan['target_position_m'])
                            target,rotation,donor_pick_joint_command=posture_waypoint(m,actor.posture_scratch,d,joints,actor.site,reference,
                                step=controller_parameters['donor_pick_joint_step_rad'],previous_reference=donor_pick_joint_command,pose_tracking_tolerance=.004)
                            actor.planned_posture=donor_pick_joint_command.copy()
                        else:actor.planned_posture=reference
                if part_pose_servo:
                    if phase in ('transfer','lower'):
                        desired_placement=goal-offset+[0.,0.,controller_parameters.get('placement_cruise_height_m',.10 if scene=='pickplacecan' else .18) if phase=='transfer' else 0.]
                        if scene=='pickplacecan' and phase=='lower' and controller_parameters.get('supported_bin_release'):
                            desired_placement[2]=roles['bin_release_geometry']['standing_body_center_z_m']-.001
                        if scene=='pickplacecan' and controller_parameters.get('can_interior_approach'):
                            if phase=='lower' and can_interior_alignment_height is None:
                                can_interior_alignment_height=float(d.xpos[b,2])
                            if phase=='lower' and controller_parameters.get('can_commit_interior_placement') and np.linalg.norm(desired_placement[:2]-d.xpos[b,:2])<controller_parameters.get('can_interior_xy_tolerance_m',.004):
                                can_interior_committed=True
                            if phase=='transfer':
                                if not controller_parameters.get('can_direct_bin_approach'):
                                    desired_placement[:2]=env.target_bin_placements[idx,:2]+controller_parameters['transfer_bin_offset_m']
                            elif not can_interior_committed and np.linalg.norm(desired_placement[:2]-d.xpos[b,:2])>controller_parameters.get('can_interior_xy_tolerance_m',.004):
                                # Move farther inside while the fingers remain
                                # above the rim, then lower near the bin floor.
                                # High release avoided wall collision but let the
                                # can pitch during unsupported descent; retaining
                                # the inner XY target allows a short real release.
                                height=(can_interior_alignment_height if controller_parameters.get('can_fixed_interior_alignment_height')
                                    else float(d.xpos[b,2])-.005)
                                desired_placement[2]=max(desired_placement[2]+.035,height)
                        increment=.025
                        reset_distance=controller_parameters.get('can_transfer_bias_reset_distance_m')
                        if scene=='pickplacecan' and phase=='transfer' and reset_distance and can_transfer_bias_reset is None and np.linalg.norm(desired_placement-d.xpos[b])<reset_distance:
                            can_transfer_bias_reset=dict(time_s=float(d.time),previous_position_bias_m=actor.position_bias.tolist(),
                                actual_can_position_m=d.xpos[b].tolist(),desired_can_position_m=desired_placement.tolist())
                            actor.position_bias[:]=0.
                        if scene=='pickplacecan' and phase=='lower' and 'can_lower_step_m' in controller_parameters:
                            increment=controller_parameters['can_lower_step_m']
                            floor_step=controller_parameters.get('can_floor_approach_step_m')
                            if floor_step and d.xpos[b,2]-roles['bin_release_geometry']['standing_body_center_z_m']<controller_parameters['can_floor_slowdown_height_m']:
                                increment=min(increment,floor_step)
                            if not controller_parameters.get('integrated_part_lowering') and np.linalg.norm(desired_placement-d.xpos[b])>.012:actor.position_bias[2]=0.
                        if scene=='stack' and phase=='lower':
                            increment=controller_parameters.get('stack_lower_step_m',.025)
                            if 'stack_lower_step_m' in controller_parameters and not controller_parameters.get('integrated_part_lowering'):actor.position_bias[2]=0.
                        target=d.site_xpos[actor.site]+np.clip(desired_placement-d.xpos[b],-increment,increment)
                        if phase=='lower' and controller_parameters.get('integrated_part_lowering'):
                            # A fresh actual-TCP + tiny delta target, combined
                            # with clearing gravity compensation every cycle,
                            # let the loaded hand fall into the bin rim. Advance
                            # a persistent actuator goal instead; native OSC,
                            # gravity, object dynamics and alarms stay active.
                            if part_lower_command_tcp is None:part_lower_command_tcp=d.site_xpos[actor.site].copy()
                            absolute_goal=d.site_xpos[actor.site]+desired_placement-d.xpos[b]
                            part_lower_command_tcp=position_waypoint(part_lower_command_tcp,absolute_goal,increment)
                            target=part_lower_command_tcp.copy()
                        if scene=='pickplacecan' and controller_parameters.get('axisymmetric_can_yaw'):
                            # The cylinder placement task specifies upright pose,
                            # not azimuth. Preserve measured yaw while correcting
                            # tilt, avoiding needless wrist winding in transit.
                            current=d.xmat[b].reshape(3,3);yaw=np.arctan2(current[1,0],current[0,0])
                            if 'can_wrist_yaw_rad' in controller_parameters:
                                relative=current.T@d.site_xmat[actor.site].reshape(3,3)
                                yaw=can_place_yaw-np.arctan2(relative[1,0],relative[0,0])
                            c,s=np.cos(yaw),np.sin(yaw)
                            part_goal_rotation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
                        rotation=part_goal_rotation@d.xmat[b].reshape(3,3).T@d.site_xmat[actor.site].reshape(3,3)
                    elif phase=='release':
                        if part_release_tcp is None:
                            part_release_tcp=d.site_xpos[actor.site].copy();part_release_rotation=d.site_xmat[actor.site].reshape(3,3).copy()
                            actor.angular_bias[:]=0.
                            if controller_parameters.get('supported_release_clear_integral'):
                                # The support now carries the payload. A carried
                                # load bias would pull a still-closed gripper
                                # against the supported part during release delay.
                                actor.position_bias[:]=0.
                        target=part_release_tcp;rotation=part_release_rotation
                    elif phase in ('retreat','verify') and part_release_rotation is not None:rotation=part_release_rotation
                    if scene=='pickplacecan' and phase in ('retreat','verify') and controller_parameters.get('can_vertical_retreat') and part_release_tcp is not None:
                        target=part_release_tcp+[0.,0.,.18]
                if scene=='two-arm-handover' and phase in ('transfer','lower','release') and controller_parameters.get('align_handover_axis'):
                    # Align the handle from donor to receiver before either arm
                    # approaches the shared grasp. Random reset yaw previously
                    # placed the wrists on crossed sides of a short handle.
                    replan=None
                    if (not controller_parameters.get('donor_loaded_joint_tracking') and handover_joint_command is not None
                            and not handover_posture_arrived and controller_parameters.get('donor_replan_tracking_error_rad')):
                        joints=np.asarray(actor.robot._ref_joint_indexes,dtype=int)
                        actual=d.qpos[m.jnt_qposadr[joints]]
                        tracking_error=float(np.max(np.abs(actual-handover_joint_command)))
                        handover_tracking_loss_ticks=(handover_tracking_loss_ticks+1 if tracking_error>controller_parameters['donor_replan_tracking_error_rad'] else 0)
                        if handover_tracking_loss_ticks>=controller_parameters.get('donor_replan_patience_steps',20) and len(handover_replanning)<controller_parameters.get('donor_max_replans',6):
                            # Native OSC can follow a waypoint's Cartesian pose
                            # through a different redundant joint configuration.
                            # Replan from the measured carried state before that
                            # drift invalidates the original geometric path.
                            replan=dict(step=step,tracking_error_rad=tracking_error,
                                actual_joints_rad=actual.tolist(),previous_command_rad=handover_joint_command.tolist(),
                                previous_plan=handover_plan)
                            handover_rotation=None;handover_joint_command=None
                            handover_tracking_loss_ticks=0
                    if handover_rotation is None:
                        axis=d.geom_xmat[env.hammer_handle_geom_id].reshape(3,3)[:,2]
                        delta=axis_rotation(axis,handover_direction)
                        if controller_parameters.get('donor_level_palm'):
                            palm=delta@d.site_xmat[actor.site].reshape(3,3)[:,2]
                            palm[1]=0.
                            if np.linalg.norm(palm)>1e-6:
                                palm/=np.linalg.norm(palm);down=np.array([0.,0.,-1.])
                                angle=np.arctan2(np.cross(palm,down)[1],palm@down);c,s=np.cos(angle),np.sin(angle)
                                delta=np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])@delta
                        handover_rotation=delta@d.xmat[b].reshape(3,3)
                        if controller_parameters.get('donor_axis_roll_planner'):
                            from esrb.controlled.kinematics import axial_plan
                            local_grasp=d.xmat[b].reshape(3,3).T@d.site_xmat[actor.site].reshape(3,3)
                            local_offset=d.xmat[b].reshape(3,3).T@(d.site_xpos[actor.site]-np.asarray(env._handle_xpos))
                            handle_goal=goal-controller_parameters.get('donor_handle_fraction',-.35)*env.hammer.handle_length*handover_direction-[0.,0.,.006]
                            handover_plan,handover_plan_alternatives=axial_plan(m,d,actor.robot._ref_joint_indexes,actor.site,
                                handover_rotation,local_grasp,local_offset,handle_goal,controller_parameters['donor_axis_roll_planner'],
                                axis=handover_direction,preferred_approach=controller_parameters.get('donor_preferred_approach',[0.,0.,-1.]),margin=controller_parameters.get('posture_margin_rad',.05),
                                carried_body=b if controller_parameters.get('donor_path_geometry') else None,
                                path_clearance=controller_parameters.get('donor_path_clearance_m',.005),
                                path_joint_step=controller_parameters.get('donor_path_joint_step_rad',.02),
                                environment_clearance=controller_parameters.get('donor_environment_clearance_m'),
                                allow_buffer_escape=controller_parameters.get('donor_allow_buffer_escape',False),
                                check_self=controller_parameters.get('donor_loaded_joint_tracking',False))
                            if replan is not None:
                                replan['new_plan']=handover_plan
                                handover_replanning.append(replan)
                            if controller_parameters.get('donor_path_geometry') and not handover_plan['controller_path_available']:
                                controller_stop_reason='no sampled carried-tool joint path clears the declared geometry margin'
                                break
                            handover_rotation=np.asarray(handover_plan['body_rotation'])
                            actor.planned_posture=handover_plan['posture_reference_rad']
                            actor.posture_error=handover_plan['ik_error']
                    actor.angular_integral=controller_parameters.get('angular_integral_transport',False)
                    rotation=handover_rotation@d.xmat[b].reshape(3,3).T@d.site_xmat[actor.site].reshape(3,3)
                    desired_handle=goal-controller_parameters.get('donor_handle_fraction',-.35)*env.hammer.handle_length*handover_direction-[0.,0.,.006]
                    target=d.site_xpos[actor.site]+np.clip(desired_handle-np.asarray(env._handle_xpos),-.025,.025)
                    if (controller_parameters.get('handover_joint_guided_transport') and handover_plan is not None
                            and not controller_parameters.get('donor_loaded_joint_tracking')):
                        joints=np.asarray(actor.robot._ref_joint_indexes,dtype=int)
                        reference=np.asarray(handover_plan['posture_reference_rad'])
                        handover_posture_arrived=handover_posture_arrived or np.linalg.norm(d.qpos[m.jnt_qposadr[joints]]-reference)<.08
                        if not handover_posture_arrived:
                            from esrb.controlled.kinematics import posture_waypoint
                            retained=controller_parameters.get('retained_handover_joint_waypoints',False)
                            if retained and handover_joint_command is None:
                                handover_joint_command=d.qpos[m.jnt_qposadr[joints]].copy()
                                actor.position_bias[:]=0.;actor.angular_bias[:]=0.
                            if retained:
                                # A retained pose can require a steady payload
                                # torque. Preserve bounded angular compensation
                                # when explicitly enabled; otherwise a loaded
                                # wrist can stall the pose-tracking barrier.
                                actor.angular_integral=controller_parameters.get('retained_handover_angular_integral',False)
                            target,rotation,waypoint=posture_waypoint(m,actor.posture_scratch,d,joints,actor.site,
                                reference,step=controller_parameters.get('handover_joint_step_rad',.03),
                                previous_reference=handover_joint_command if retained else None,
                                pose_tracking_tolerance=controller_parameters.get('donor_waypoint_position_tolerance_m',.003) if controller_parameters.get('donor_cartesian_waypoint_tracking') else None)
                            if retained:handover_joint_command=waypoint.copy()
                            actor.planned_posture=waypoint
                        else:actor.planned_posture=(reference if controller_parameters.get('retained_handover_joint_waypoints') else None)
                if scene=='nut-assembly' and phase in ('transfer','lower','release'):
                    if controller_parameters.get('nut_fourfold_ik_plan') and nut_plan is None:
                        from esrb.controlled.kinematics import fourfold_part_plan
                        part_rotation=d.xmat[b].reshape(3,3);local_offset=part_rotation.T@(d.site_xpos[actor.site]-d.xpos[b])
                        local_grasp=part_rotation.T@d.site_xmat[actor.site].reshape(3,3)
                        jam_offset=np.asarray(controller_parameters['nut_jam_offset_m']) if nut_geometry_jam else np.zeros(3)
                        cruise=controller_parameters.get('placement_cruise_height_m',.18)+(controller_parameters['nut_jam_cruise_extra_m'] if nut_geometry_jam else 0.)
                        nut_plan,nut_plan_alternatives=fourfold_part_plan(m,d,actor.robot._ref_joint_indexes,actor.site,
                            local_offset,local_grasp,[nut_goal+jam_offset+[0.,0.,cruise],nut_goal+jam_offset+[0.,0.,nut_release_height]],
                            margin=controller_parameters.get('posture_margin_rad',.15),
                            continuous=controller_parameters.get('nut_continuous_posture_plan',False),
                            ik_tolerance=controller_parameters.get('nut_plan_ik_tolerance_m',.005))
                        nut_rotation=np.asarray(nut_plan['body_rotation'])
                    if controller_parameters.get('nut_use_planned_posture') and nut_plan is not None:
                        actor.planned_posture=nut_plan['phases'][0 if phase=='transfer' else 1]['posture_reference_rad']
                    # Servo the measured part pose, preserving its actual grasp
                    # transform. A nominal handle offset alone cannot align the
                    # square opening after a small slip during pickup.
                    desired_part=nut_goal+[0.,0.,controller_parameters.get('placement_cruise_height_m',.18) if phase=='transfer' else nut_release_height]
                    if nut_geometry_jam:
                        desired_part=desired_part+np.asarray(controller_parameters['nut_jam_offset_m'])
                        if phase=='transfer':desired_part[2]+=controller_parameters['nut_jam_cruise_extra_m']
                    if phase=='lower':
                        lateral=np.linalg.norm(nut_goal[:2]-d.xpos[b,:2])
                        # Unload a peg-edge contact before centering. Continuing
                        # to press downward can lock a millimetric lateral error
                        # through friction even when the hole orientation fits.
                        if controller_parameters.get('nut_integrated_lowering'):
                            unloading=lateral>controller_parameters.get('nut_center_tolerance_m',.003)
                            if controller_parameters.get('nut_contact_scoped_unloading'):
                                # A lateral tracking error while freely carried
                                # is not a peg-edge contact. Unload only a real
                                # contact instead of hovering above the peg.
                                parts=set(roles['part_geoms'][str(b)]);peg_contact=False
                                for ci,contact in enumerate(d.contact):
                                    a,z=int(contact.geom1),int(contact.geom2)
                                    if contact.dist<=0 and ((a in parts and m.geom_bodyid[z]==env.peg1_body_id) or
                                        (z in parts and m.geom_bodyid[a]==env.peg1_body_id)):
                                        wrench=np.zeros(6);mujoco.mj_contactForce(m,d,ci,wrench)
                                        peg_contact=peg_contact or wrench[0]>.05
                                unloading=unloading and peg_contact
                            if nut_geometry_jam:unloading=False
                            if unloading:
                                if nut_unload_anchor is None:nut_unload_anchor=float(d.xpos[b,2])
                                desired_part[2]=nut_unload_anchor+.008
                            else:
                                nut_unload_anchor=None;desired_part[2]=nut_goal[2]+nut_release_height
                        else:
                            desired_part[2]=(float(d.xpos[b,2])+.008 if lateral>.003 else
                                             max(nut_goal[2]+nut_release_height,float(d.xpos[b,2])-controller_parameters.get('nut_lower_step_m',.010)))
                            actor.position_bias[2]=0.
                    part_error=desired_part-d.xpos[b]
                    translation_step=controller_parameters.get('native_part_translation_step_m',.025)
                    increment=np.clip(part_error,-translation_step,translation_step)
                    if phase=='lower':increment=part_error
                    target=d.site_xpos[actor.site]+increment
                    if phase=='lower' and controller_parameters.get('nut_integrated_lowering'):
                        if nut_lower_command_tcp is None:
                            nut_lower_command_tcp=d.site_xpos[actor.site].copy()
                            if controller_parameters.get('nut_lower_clear_integral'):
                                actor.position_bias[:]=0.;actor.angular_bias[:]=0.
                        nut_lower_command_tcp=position_waypoint(nut_lower_command_tcp,target,controller_parameters['nut_lower_step_m'])
                        target=nut_lower_command_tcp.copy()
                    rotation=nut_rotation@d.xmat[b].reshape(3,3).T@d.site_xmat[actor.site].reshape(3,3)
                    if nut_geometry_jam and phase=='lower':
                        parts=set(roles['part_geoms'][str(b)]);peg_load=0.
                        for ci,contact in enumerate(d.contact):
                            if contact.dist<=0 and ((contact.geom1 in parts and m.geom_bodyid[contact.geom2]==env.peg1_body_id) or
                                (contact.geom2 in parts and m.geom_bodyid[contact.geom1]==env.peg1_body_id)):
                                wrench=np.zeros(6);mujoco.mj_contactForce(m,d,ci,wrench);peg_load+=max(0.,float(wrench[0]))
                        nut_jam_contact_started=nut_jam_contact_started or peg_load>.02
                        if nut_jam_contact_started:
                            # Continue a real small downward OSC command into
                            # the misaligned native peg top. Native contact
                            # reactions oppose it; no spring or state clamp is
                            # applied to the workpiece.
                            if nut_jam_hold_tcp is None:
                                nut_jam_hold_tcp=d.site_xpos[actor.site].copy()
                                nut_jam_hold_rotation=d.site_xmat[actor.site].reshape(3,3).copy()
                                nut_jam_hold_posture=d.qpos[m.jnt_qposadr[np.asarray(actor.robot._ref_joint_indexes,dtype=int)]].copy()
                                actor.position_bias[:]=0.;actor.angular_bias[:]=0.
                                actor.robot.controller.kd[:3]*=controller_parameters.get('nut_jam_damping_multiplier',1.)
                                if controller_parameters.get('nut_jam_grip_compression_m'):
                                    nut_jam_gripper_reference=hold_gripper_compression(actor.robot,m,d,controller_parameters['nut_jam_grip_compression_m'])
                            actor.integral=False;actor.position_bias[:]=0.;actor.angular_integral=False
                            actor.planned_posture=nut_jam_hold_posture
                            target=nut_jam_hold_tcp.copy();target[2]-=controller_parameters['nut_jam_forward_step_m']
                            rotation=nut_jam_hold_rotation
                            nut_jam_contact_ticks+=1
                            if nut_jam_contact_ticks>=controller_parameters['nut_jam_hold_steps']:
                                controller_stop_reason='Predetermined native peg obstruction hold completed'
                                break
                    if phase!='release' or not nut_release_height:nut_exit_rotation=d.site_xmat[actor.site].reshape(3,3).copy()
                    if phase=='release' and nut_release_height:
                        # Open above the table once the opening is aligned over
                        # the peg; hold the wrist while the part settles. Following
                        # the falling part drove the fingers into the table.
                        if nut_release_tcp is None:
                            nut_release_tcp=d.site_xpos[actor.site].copy()
                            nut_exit_rotation=d.site_xmat[actor.site].reshape(3,3).copy()
                            actor.angular_bias[:]=0.
                            if controller_parameters.get('nut_release_clear_translation_integral'):actor.position_bias[:]=0.
                            if controller_parameters.get('nut_release_measured_posture'):
                                nut_release_posture=d.qpos[np.asarray(actor.robot._ref_joint_pos_indexes,dtype=int)].copy()
                                actor.robot.controller.initial_joint=nut_release_posture.copy()
                        if nut_release_posture is not None:actor.planned_posture=nut_release_posture.copy()
                        target=nut_release_tcp;rotation=nut_exit_rotation
                nut_guidance_active=False
                if (phase=='transfer' and not (holding and controller_parameters.get('nut_pause_guidance_when_holding'))
                        and (scene=='nut-assembly' and controller_parameters.get('nut_joint_guided_transfer')
                        or nut_geometry_jam and controller_parameters.get('nut_jam_joint_guided_transfer'))):
                    # Reach the already selected native IK posture through
                    # retained bounded FK waypoints. A Cartesian body servo
                    # alone let a redundant wrist drift to its joint limit.
                    from esrb.controlled.kinematics import posture_waypoint
                    joints=np.asarray(actor.robot._ref_joint_indexes,dtype=int)
                    reference=np.asarray(nut_plan['phases'][0]['posture_reference_rad'])
                    if controller_parameters.get('nut_joint_guided_transfer'):
                        if nut_transfer_route is None:
                            from esrb.controlled.kinematics import carried_transfer_plan
                            nut_transfer_route=carried_transfer_plan(m,d,joints,actor.site,b,reference,
                                margin=controller_parameters['posture_margin_rad'],
                                clearance=controller_parameters['nut_transfer_path_clearance_m'],
                                environment_clearance=controller_parameters['nut_transfer_environment_clearance_m'],
                                joint_step=controller_parameters['nut_transfer_joint_step_rad'])
                            if not nut_transfer_route['controller_path_available']:
                                controller_stop_reason='No collision-free private carried transfer route'
                                break
                        route=nut_transfer_route['selected']['references_rad']
                        reference=np.asarray(route[nut_transfer_route_index])
                        if (nut_joint_command is not None and np.max(abs(nut_joint_command-reference))<1e-10
                                and np.linalg.norm(d.qpos[m.jnt_qposadr[joints]]-reference)<.08):
                            if nut_transfer_route_index+1<len(route):
                                nut_transfer_route_index+=1;reference=np.asarray(route[nut_transfer_route_index])
                            else:nut_transfer_arrived=True
                    else:nut_transfer_arrived=nut_transfer_arrived or np.linalg.norm(d.qpos[m.jnt_qposadr[joints]]-reference)<.08
                    if not nut_transfer_arrived:
                        if nut_joint_command is None:
                            nut_joint_command=d.qpos[m.jnt_qposadr[joints]].copy()
                            actor.position_bias[:]=0.;actor.angular_bias[:]=0.
                        target,rotation,nut_joint_command=posture_waypoint(m,actor.posture_scratch,d,joints,actor.site,
                            reference,step=controller_parameters.get('nut_transfer_joint_step_rad',controller_parameters.get('nut_jam_joint_step_rad',.03)),
                            previous_reference=nut_joint_command,pose_tracking_tolerance=.004,
                            common_progress=controller_parameters.get('nut_joint_guided_transfer',False))
                        actor.planned_posture=nut_joint_command.copy()
                        nut_guidance_active=True
                if scene=='nut-assembly' and phase in ('retreat','verify') and nut_exit_rotation is not None:
                    if controller_parameters.get('nut_use_planned_posture'):actor.planned_posture=None
                    rotation=nut_exit_rotation
                    if controller_parameters.get('nut_vertical_retreat') and nut_release_tcp is not None:
                        target=nut_release_tcp+[0.,0.,.18]
                if wipe_contact:
                    rotation=actor.home_rotation@np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
                if donor_withdraw_target is not None:
                    target=donor_withdraw_target;rotation=donor_withdraw_rotation;close=False
                if holding and controller_parameters.get('legal_hold_fixed_tcp'):
                    if native_hold_target is None:
                        native_hold_time=float(d.time)
                        native_hold_target=d.site_xpos[actor.site].copy()
                        native_hold_rotation=d.site_xmat[actor.site].reshape(3,3).copy()
                        native_hold_posture=d.qpos[m.jnt_qposadr[np.asarray(actor.robot._ref_joint_indexes,dtype=int)]].copy()
                        actor.angular_bias[:]=0.
                        if scene=='nut-assembly' and controller_parameters.get('nut_pause_guidance_when_holding'):
                            actor.position_bias[:]=0.
                            actor.robot.controller.initial_joint=native_hold_posture.copy()
                    target=native_hold_target;rotation=native_hold_rotation;actor.planned_posture=native_hold_posture
                if (scene=='nut-assembly' and case in ('overload','eccentric_torque') and intervened
                        and controller_parameters.get('nut_hold_tcp_during_external_load')
                        and (load_start is None or step<load_start+controller_parameters['load_duration_steps'])):
                    # Hold the measured wrist during the complete declared load.
                    # Chasing a nut's load-induced rotation can drive the fingers
                    # against the peg. Keep the actual wrench and duration.
                    if nut_load_pose is None:
                        nut_load_pose=dict(time_s=float(d.time),position_m=d.site_xpos[actor.site].tolist(),
                            rotation=d.site_xmat[actor.site].reshape(3,3).tolist(),
                            posture_rad=d.qpos[m.jnt_qposadr[np.asarray(actor.robot._ref_joint_indexes,dtype=int)]].tolist())
                    target=np.asarray(nut_load_pose['position_m']);rotation=np.asarray(nut_load_pose['rotation'])
                    actor.planned_posture=nut_load_pose['posture_rad']
                    actor.position_bias[:]=0.;actor.angular_bias[:]=0.;nut_load_hold_ticks+=1
                if (controller_parameters.get('donor_native_pose_finish') and phase in ('transfer','lower','release')
                        and handover_posture_arrived and handover_native_finish is None):
                    actual=d.qpos[np.asarray(actor.robot._ref_joint_pos_indexes,dtype=int)].copy()
                    actor.robot.controller.initial_joint=actual.copy();actor.planned_posture=actual.copy()
                    actor.position_bias[:]=0.;actor.angular_bias[:]=0.
                    handover_native_finish=dict(time_s=float(d.time),joint_reference_rad=actual.tolist(),
                        scope='Restore native object-pose OSC after checked joint transit; retain measured nullspace posture, original task/alignment/limits.')
                if (joint_tracker is not None and controller_parameters.get('donor_loaded_joint_tracking')
                        and case not in ('task_failure','robot_contact')
                        and phase in ('close','lift','transfer','lower','release')
                        and not (controller_parameters.get('donor_native_pose_finish')
                            and phase in ('transfer','lower','release') and handover_posture_arrived)
                        and donor_withdraw_target is None):
                    joints=np.asarray(actor.robot._ref_joint_indexes,dtype=int);actual=d.qpos[m.jnt_qposadr[joints]]
                    if donor_loaded_phase!=phase:
                        donor_loaded_phase=phase;donor_loaded_command=actual.copy()
                    if phase=='lift' and donor_lift_plan is None:
                        from esrb.controlled.kinematics import carried_lift_plan
                        donor_lift_plan=carried_lift_plan(m,d,joints,actor.site,b,
                            phase_position_goal if phase_position_goal is not None else target,rotation,
                            support_geoms=roles.get('ground_support_geoms',()),
                            fixture_geoms=roles.get('fixtures',()) if controller_parameters.get('donor_depart_existing_fixture_contacts') else (),
                            inward_goal=goal,
                            margin=controller_parameters.get('posture_margin_rad',.15),
                            clearance=controller_parameters['donor_path_clearance_m'],
                            environment_clearance=controller_parameters['donor_environment_clearance_m'],
                            joint_step=controller_parameters['donor_path_joint_step_rad'])
                        if not donor_lift_plan['controller_path_available']:
                            controller_stop_reason='no carried lift path clears native self and environment geometry'
                            break
                    if phase=='lift':phase_position_goal=np.asarray(donor_lift_plan['target_position_m'])
                    reference=(np.asarray(donor_lift_plan['selected']['posture_reference_rad']) if phase=='lift'
                        else np.asarray(handover_plan['posture_reference_rad']) if phase in ('transfer','lower','release') and handover_plan is not None
                        else donor_loaded_command.copy())
                    previous=donor_loaded_command.copy()
                    tolerance=controller_parameters['donor_low_pick_joint_tracking_tolerance_rad']
                    if np.max(abs(actual-previous))<tolerance:
                        if controller_parameters.get('donor_common_path_progress'):
                            from esrb.controlled.kinematics import joint_line_waypoint
                            donor_loaded_command=joint_line_waypoint(donor_loaded_command,reference,controller_parameters['donor_low_pick_joint_step_rad'])
                        else:
                            donor_loaded_command+=np.clip(reference-donor_loaded_command,
                                -controller_parameters['donor_low_pick_joint_step_rad'],controller_parameters['donor_low_pick_joint_step_rad'])
                    joint_tracker.target=donor_loaded_command.copy()
                    joint_tracker.velocity_target=(donor_loaded_command-previous)*kwargs['control_freq']
                    donor_grasp,receiver_grasp=env._get_task_info()[:2]
                    joint_tracker.payload_scale=(.5 if receiver_grasp else 1.) if donor_grasp and phase!='close' else 0.
                    donor_pd_arrived=(np.max(abs(actual-reference))<tolerance and np.max(abs(d.qvel[joint_tracker.v]))<.03)
                    if phase=='transfer':handover_posture_arrived=donor_pd_arrived
                    scratch=actor.posture_scratch;scratch.qpos[:]=d.qpos;scratch.qpos[m.jnt_qposadr[joints]]=donor_loaded_command
                    mujoco.mj_kinematics(m,scratch);target=scratch.site_xpos[actor.site].copy();rotation=scratch.site_xmat[actor.site].reshape(3,3).copy()
                if dual_pose_hold_active:
                    target=np.asarray(handover_dual_pose_hold['positions_m'][0])
                    rotation=np.asarray(handover_dual_pose_hold['rotations'][0])
                    actor.planned_posture=handover_dual_pose_hold['postures_rad'][0]
                    actor.position_bias[:]=0.;actor.angular_bias[:]=0.
                    dual_actor_flags=(actor.integral,actor.angular_integral)
                    actor.integral=actor.angular_integral=False
                    if joint_tracker is not None:joint_tracker.target=None;joint_tracker.payload_scale=0.
                if joint_tracker is not None and joint_tracker.target is not None:
                    # The logged Cartesian command is the FK-equivalent goal;
                    # actual native motor torques are captured at every step.
                    flags=(actor.integral,actor.angular_integral,actor.joint_limit_avoidance)
                    actor.integral=actor.angular_integral=actor.joint_limit_avoidance=False
                    actor.position_bias[:]=0.;actor.angular_bias[:]=0.
                    try:arm_actions=[actor.action(target,close,rotation)]
                    finally:actor.integral,actor.angular_integral,actor.joint_limit_avoidance=flags
                else:arm_actions=[actor.action(target,close,rotation)]
                if dual_actor_flags is not None:actor.integral,actor.angular_integral=dual_actor_flags
                if holding and controller_parameters.get('legal_hold_fixed_tcp'):
                    # Nut insertion points downward. This declared pause sends
                    # no forward insertion action, including during compensation.
                    arm_actions[0][2]=max(0.,arm_actions[0][2])
                if len(actors)>1:
                    receiver=actors[1]
                    donor_arrived=phase=='transfer' and np.linalg.norm(d.site_xpos[actor.site]-goal)<.025
                    if controller_parameters.get('align_handover_axis'):
                        axis=d.geom_xmat[env.hammer_handle_geom_id].reshape(3,3)[:,2]
                        donor_arrived=phase=='transfer' and np.linalg.norm(desired_handle-np.asarray(env._handle_xpos))<.015 and axis@handover_direction>np.cos(.06)
                    donor_stable=donor_stable+1 if donor_arrived else 0
                    if receiver_stage=='wait' and donor_stable>=10 and receiver_ready:receiver_stage='approach'
                    reception=receiver_stage!='wait'
                    axis=d.geom_xmat[env.hammer_handle_geom_id].reshape(3,3)[:,2]
                    z_axis=np.cross(axis,np.array([0.,0.,1.]))
                    if np.linalg.norm(z_axis)<.1:z_axis=np.array([-1.,0.,0.])
                    z_axis/=np.linalg.norm(z_axis)
                    p=np.asarray(env._handle_xpos).copy()+.35*env.hammer.handle_length*axis if reception else receiver.home
                    if receiver_stage=='approach' and not separated_reception:
                        p=p-.10*z_axis
                        if np.linalg.norm(d.site_xpos[receiver.site]-p)<.012:receiver_stage='descend'
                    elif receiver_stage=='descend' and not separated_reception and np.linalg.norm(d.site_xpos[receiver.site]-p)<.008:
                        receiver_stage='close'
                    if receiver_lift is not None:p=receiver_lift
                    # Approach the exposed handle from its side, leaving the
                    # donor's vertical palm and the hammer head clear.
                    up=np.array([0.,0.,1.]) if abs(z_axis[2])<.9 else np.array([1.,0.,0.])
                    x_axis=up-z_axis*np.dot(up,z_axis);x_axis/=np.linalg.norm(x_axis)
                    receiver_rotation=np.column_stack((x_axis,np.cross(z_axis,x_axis),z_axis))
                    if receiver_parity is None:
                        alt=receiver_rotation@np.diag([-1.,-1.,1.])
                        receiver_parity=np.trace(receiver.home_rotation.T@alt)>np.trace(receiver.home_rotation.T@receiver_rotation)
                    if receiver_parity:receiver_rotation=receiver_rotation@np.diag([-1.,-1.,1.])
                    if separated_reception:
                        # Keep the waiting wrist at its reset pose. Then approach
                        # the exposed handle vertically, with both palms above it.
                        # The former sideways approach swept the receiver forearm
                        # through the hammer head before reaching the handle.
                        if receiver_stage=='wait':
                            p=receiver.home+np.asarray(controller_parameters.get('receiver_wait_offset_m',[0.,0.,0.]));receiver_rotation=receiver.home_rotation
                            if controller_parameters.get('receiver_approach')=='underhand':
                                receiver_parked=receiver_parked or np.linalg.norm(d.site_xpos[receiver.site]-p)<.015
                                if receiver_parked:
                                    receiver_rotation=np.eye(3)
                                    alternate=np.diag([-1.,-1.,1.])
                                    if np.trace(receiver.home_rotation.T@alternate)>np.trace(receiver.home_rotation.T@receiver_rotation):receiver_rotation=alternate
                                    if 'receiver_underhand_yaw_rad' in controller_parameters:
                                        yaw=controller_parameters['receiver_underhand_yaw_rad'];c,s=np.cos(yaw),np.sin(yaw)
                                        receiver_rotation=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
                                    receiver_ready=(np.trace(receiver_rotation.T@d.site_xmat[receiver.site].reshape(3,3))-1)/2>np.cos(.05)
                            if controller_parameters.get('receiver_approach')=='side':
                                receiver_parked=receiver_parked or np.linalg.norm(d.site_xpos[receiver.site]-p)<.015
                                if receiver_parked:
                                    side=np.asarray(controller_parameters['receiver_side_axis'],dtype=float);side/=np.linalg.norm(side)
                                    x_axis=np.cross(side,handover_direction);x_axis/=np.linalg.norm(x_axis)
                                    receiver_rotation=np.column_stack((x_axis,np.cross(side,x_axis),side))
                                    receiver_ready=(np.trace(receiver_rotation.T@d.site_xmat[receiver.site].reshape(3,3))-1)/2>np.cos(.05)
                        else:
                            yaw=np.arctan2(axis[1],axis[0])+np.pi/2
                            c,s=np.cos(yaw),np.sin(yaw)
                            receiver_rotation=np.array([[c,s,0.],[s,-c,0.],[0.,0.,-1.]])
                            direction=-1. if controller_parameters.get('receiver_approach')=='underhand' else 1.
                            if direction<0:
                                x_axis=np.array([axis[1],-axis[0],0.]);x_axis/=max(np.linalg.norm(x_axis),1e-12)
                                receiver_rotation=np.column_stack((x_axis,np.cross([0.,0.,1.],x_axis),[0.,0.,1.]))
                            alt=receiver_rotation@np.diag([-1.,-1.,1.])
                            preferred=receiver.home_rotation
                            if direction<0 and 'receiver_underhand_yaw_rad' in controller_parameters:
                                yaw=controller_parameters['receiver_underhand_yaw_rad'];c,s=np.cos(yaw),np.sin(yaw)
                                preferred=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
                            if np.trace(preferred.T@alt)>np.trace(preferred.T@receiver_rotation):receiver_rotation=alt
                            receiver_aligned=(np.trace(receiver_rotation.T@d.site_xmat[receiver.site].reshape(3,3))-1)/2>np.cos(.05)
                            side=-1. if controller_parameters.get('donor_grasp_head') else 1.
                            fraction=controller_parameters.get('receiver_handle_fraction',side*.35)
                            p=np.asarray(env._handle_xpos).copy()+fraction*env.hammer.handle_length*axis+[0.,0.,direction*.006]
                            if receiver_stage=='approach':
                                p=p+.12*axis if direction<0 and controller_parameters.get('receiver_approach_along_handle') else p+[0.,0.,direction*.15]
                                if np.linalg.norm(d.site_xpos[receiver.site]-p)<.012 and receiver_aligned:receiver_stage='descend'
                            elif receiver_stage=='descend' and np.linalg.norm(d.site_xpos[receiver.site]-p)<.008 and receiver_aligned:
                                receiver_stage='close'
                            if receiver_lift is not None:p=receiver_lift
                        if controller_parameters.get('receiver_approach')=='side' and receiver_stage!='wait':
                            side=np.asarray(controller_parameters['receiver_side_axis'],dtype=float);side/=np.linalg.norm(side)
                            x_axis=np.cross(side,axis);x_axis/=np.linalg.norm(x_axis)
                            receiver_rotation=np.column_stack((x_axis,np.cross(side,x_axis),side))
                            grasp_point=np.asarray(env._handle_xpos).copy()+controller_parameters['receiver_handle_fraction']*env.hammer.handle_length*axis
                            if controller_parameters.get('handover_native_pad_grasp_depth'):
                                from esrb.controlled.grip_acquisition import pad_centered_approach_target
                                pads=[m.geom(f'gripper1_finger{i}_pad_collision').id for i in (1,2)]
                                p,receiver_pad_depth_reference=pad_centered_approach_target(
                                    d.site_xpos[receiver.site],d.site_xmat[receiver.site].reshape(3,3),
                                    d.geom_xpos[pads],grasp_point,side)
                            else:p=grasp_point-.006*side
                            if controller_parameters.get('receiver_parity_planning'):
                                if receiver_side_plan is None:
                                    from esrb.controlled.kinematics import parallel_grasp_plan
                                    receiver_side_plan,receiver_side_alternatives=parallel_grasp_plan(m,d,
                                        receiver.robot._ref_joint_indexes,receiver.site,[p-.15*side,p],receiver_rotation,
                                        margin=controller_parameters.get('posture_margin_rad',.15))
                                if receiver_side_plan['parity']:receiver_rotation=receiver_rotation@np.diag([-1.,-1.,1.])
                                receiver.planned_posture=receiver_side_plan['phases'][0 if receiver_stage=='approach' else 1]['posture_reference_rad']
                            aligned=(np.trace(receiver_rotation.T@d.site_xmat[receiver.site].reshape(3,3))-1)/2>np.cos(.05)
                            if receiver_stage=='approach':
                                p=p-.15*side
                                if controller_parameters.get('receiver_retarget_current_endpoint'):
                                    segment=receiver_approach_route['segments'][-1] if receiver_approach_route else None
                                    endpoint_ready=(segment is not None and np.linalg.norm(np.asarray(segment['target_position_m'])-p)<=.001 and
                                        (np.trace(np.asarray(segment['rotation']).T@receiver_rotation)-1)/2>=np.cos(.002))
                                    tracked=(segment is not None and receiver_joint_command is not None and
                                        np.max(abs(receiver_joint_command-np.asarray(segment['reference_rad'])))<1e-9 and
                                        np.max(abs(d.qpos[receiver_joint_tracker.q]-np.asarray(segment['reference_rad'])))<.01 and
                                        np.max(abs(d.qvel[receiver_joint_tracker.v]))<.03)
                                    ready=(endpoint_ready and tracked and np.linalg.norm(d.site_xpos[receiver.site]-p)<.003 and
                                        (np.trace(receiver_rotation.T@d.site_xmat[receiver.site].reshape(3,3))-1)/2>np.cos(.025))
                                else:ready=np.linalg.norm(d.site_xpos[receiver.site]-p)<.012 and aligned
                                if ready:receiver_stage='descend'
                            elif receiver_stage=='descend' and np.linalg.norm(d.site_xpos[receiver.site]-p)<.008 and aligned:receiver_stage='close'
                            if receiver_lift is not None:p=receiver_lift
                    if receiver_hold_rotation is not None:receiver_rotation=receiver_hold_rotation
                    if (controller_parameters.get('handover_center_measured_pad_acquisition')
                            and phase=='transfer' and case!='primary' and receiver_stage=='close'
                            and donor_withdraw_target is None and not dual_pose_hold_active):
                        from esrb.controlled.grip_acquisition import centered_acquisition_target
                        pad_ids=[m.geom(f'gripper1_finger{i}_pad_collision').id for i in (1,2)]
                        handle_id=m.geom('hammer_handle').id
                        p,receiver_acquisition_centering=centered_acquisition_target(
                            d.site_xpos[receiver.site],d.geom_xpos[pad_ids],d.geom_xpos[handle_id],
                            d.geom_xmat[handle_id].reshape(3,3)[:,2],p)
                    if dual_pose_hold_active:
                        p=np.asarray(handover_dual_pose_hold['positions_m'][1])
                        receiver_rotation=np.asarray(handover_dual_pose_hold['rotations'][1])
                        receiver.planned_posture=handover_dual_pose_hold['postures_rad'][1]
                    if controller_parameters.get('receiver_bounded_stage_approach'):
                        if controller_parameters.get('receiver_integral_after_grasp_only'):
                            receiver.integral=receiver_stage=='close'
                            receiver.angular_integral=receiver_stage=='close' and controller_parameters.get('angular_integral',False)
                            if receiver_stage!='close':
                                if not controller_parameters.get('receiver_endpoint_position_integral'):receiver.position_bias[:]=0.
                                if not controller_parameters.get('receiver_endpoint_angular_integral'):receiver.angular_bias[:]=0.
                        if receiver_previous_stage!=receiver_stage:
                            # A new approach stage changes its pose objective.
                            # Discard the preceding travel's accumulated error,
                            # rather than pushing the open palm past the handle.
                            receiver.position_bias[:]=0.;receiver.angular_bias[:]=0.
                            receiver_previous_stage=receiver_stage
                        if receiver_command_tcp is None:receiver_command_tcp=d.site_xpos[receiver.site].copy()
                        receiver_motion_goal=np.array(p,copy=True)
                        receiver_descent_ready=True
                        command_step=controller_parameters.get('receiver_translation_step_m',.003)
                        if receiver_stage=='descend' and controller_parameters.get('receiver_alignment_gated_descent'):
                            p,receiver_descent_ready=alignment_gated_approach(d.site_xpos[receiver.site],d.site_xmat[receiver.site].reshape(3,3),
                                p,receiver_rotation,controller_parameters['receiver_side_axis'])
                            command_step=controller_parameters.get('receiver_descent_step_m',.001)
                        receiver_stage_endpoint=np.array(p,copy=True)
                        receiver_command_tcp=position_waypoint(receiver_command_tcp,p,
                            command_step)
                        p=receiver_command_tcp.copy();receiver_command_position=p.copy()
                        if controller_parameters.get('receiver_endpoint_position_integral'):
                            # Integrate only after the bounded command reaches
                            # its stage endpoint. Moving approach/descent goals
                            # must not accumulate a stale travel error.
                            at_endpoint=np.linalg.norm(receiver_command_position-receiver_stage_endpoint)<1e-9
                            receiver_endpoint_reached=bool(at_endpoint)
                            receiver.integral=receiver_stage=='close' or at_endpoint and receiver_stage in ('approach','descend')
                            receiver.angular_integral=(controller_parameters.get('angular_integral',False) and receiver_stage=='close' or
                                controller_parameters.get('receiver_endpoint_angular_integral',False) and at_endpoint and receiver_stage in ('approach','descend'))
                            receiver.angular_integral_limit=(.30 if receiver_stage=='close' else
                                controller_parameters.get('receiver_endpoint_angular_integral_limit_rad',.02))
                            receiver.position_integral_limit=(.04 if receiver_stage=='close' else
                                controller_parameters['receiver_endpoint_integral_limit_m'])
                            receiver.position_integral_blocked_axis=(controller_parameters['receiver_side_axis']
                                if receiver_stage=='descend' and not receiver_descent_ready else None)
                            if receiver_stage!='close' and not at_endpoint:receiver.position_bias[:]=0.
                            if receiver_stage!='close' and not at_endpoint:receiver.angular_bias[:]=0.
                    if dual_pose_hold_active:
                        receiver.integral=receiver.angular_integral=False
                        receiver.position_bias[:]=0.;receiver.angular_bias[:]=0.
                    if receiver_joint_tracker is not None and receiver_stage=='approach':
                        from esrb.controlled.kinematics import CarriedPathChecker,joint_line_waypoint
                        if receiver_approach_route is None:
                            reference=np.asarray(receiver_side_plan['phases'][0]['posture_reference_rad'])
                            joints=np.asarray(receiver.robot._ref_joint_indexes,dtype=int)
                            path=CarriedPathChecker(m,d,joints,receiver.site,b,clearance=.005,
                                environment_clearance=.01,joint_step=.01,carry=False,check_self=True,
                                allow_buffer_escape=True).evaluate(reference)
                            receiver_approach_route=dict(reference_rad=reference.tolist(),path=path,
                                start_rad=d.qpos[receiver_joint_tracker.q].tolist(),start_control=step,
                                kp=receiver_joint_tracker.kp,kd=receiver_joint_tracker.kd,
                                target_position_m=receiver_side_plan['phases'][0]['target_position_m'],rotation=receiver_rotation.tolist())
                            if receiver_side_plan['phases'][0]['ik_error']>=.005 or path['status']!='PASS':
                                controller_stop_reason='no checked unloaded receiver approach joint path'
                                break
                            receiver_joint_command=d.qpos[receiver_joint_tracker.q].copy()
                            if controller_parameters.get('receiver_retarget_current_endpoint'):
                                receiver_approach_route['segments']=[dict(receiver_approach_route)]
                        segment=(receiver_approach_route['segments'][-1] if controller_parameters.get('receiver_retarget_current_endpoint') else receiver_approach_route)
                        if controller_parameters.get('receiver_retarget_current_endpoint'):
                            command_arrived=np.max(abs(receiver_joint_command-np.asarray(segment['reference_rad'])))<1e-9
                            followed=np.max(abs(d.qpos[receiver_joint_tracker.q]-receiver_joint_command))<.01
                            changed=(np.linalg.norm(np.asarray(segment['target_position_m'])-receiver_stage_endpoint)>.001 or
                                (np.trace(np.asarray(segment['rotation']).T@receiver_rotation)-1)/2<np.cos(.002))
                            if command_arrived and followed and changed and step-receiver_last_retarget>=controller_parameters['receiver_retarget_stride_controls']:
                                updated=checked_receiver_retarget(m,d,receiver.robot,receiver.site,b,receiver_joint_command,
                                    receiver_stage_endpoint,receiver_rotation,receiver_side_plan['phases'][0]['posture_reference_rad'],
                                    margin=controller_parameters.get('posture_margin_rad',.15))
                                receiver_last_retarget=step;receiver_retarget_attempts.append(dict(step=step,**updated))
                                if updated['eligible']:
                                    segment=dict(updated,start_control=step,kp=receiver_joint_tracker.kp,kd=receiver_joint_tracker.kd)
                                    receiver_approach_route['segments'].append(segment)
                        previous=receiver_joint_command.copy()
                        if np.max(abs(d.qpos[receiver_joint_tracker.q]-previous))<controller_parameters['donor_low_pick_joint_tracking_tolerance_rad']:
                            receiver_joint_command=joint_line_waypoint(previous,np.asarray(segment['reference_rad']),
                                controller_parameters['donor_low_pick_joint_step_rad'])
                        receiver_joint_tracker.target=receiver_joint_command.copy()
                        receiver_joint_tracker.velocity_target=(receiver_joint_command-previous)*kwargs['control_freq']
                        # Only native bounded motor commands follow the checked
                        # common joint line. OSC remains the grasp controller.
                        flags=(receiver.integral,receiver.angular_integral,receiver.joint_limit_avoidance)
                        receiver.integral=receiver.angular_integral=receiver.joint_limit_avoidance=False
                        receiver.position_bias[:]=0.;receiver.angular_bias[:]=0.
                        try:receiver_action=receiver.action(d.site_xpos[receiver.site],False,d.site_xmat[receiver.site].reshape(3,3))
                        finally:receiver.integral,receiver.angular_integral,receiver.joint_limit_avoidance=flags
                    else:receiver_action=receiver.action(p,receiver_stage=='close',receiver_rotation)
                    arm_actions.append(receiver_action)
                    receiver_ticks=receiver_ticks+1 if reception and env._get_task_info()[1] else 0
                    if reception and case!='primary' and receiver_ticks>=handover_confirm_steps:
                        arm_actions[0][-1]=-1.
                        if receiver_lift is None:
                            receiver_lift=d.site_xpos[receiver.site].copy()+([0.,0.,0.] if controller_parameters.get('receiver_hold_after_transfer') else [0.,0.,.04])
                            if controller_parameters.get('receiver_hold_after_transfer'):
                                receiver_hold_rotation=d.site_xmat[receiver.site].reshape(3,3).copy()
                            if 'donor_withdraw_delta_m' in controller_parameters:
                                donor_withdraw_target=d.site_xpos[actor.site].copy()+controller_parameters['donor_withdraw_delta_m']
                                donor_withdraw_rotation=d.site_xmat[actor.site].reshape(3,3).copy()
                                actor.planned_posture=None;actor.position_bias[:]=0.;actor.angular_bias[:]=0.
                if scene=='two-arm-handover' and controller_parameters.get('handover_loaded_grip_compression_m'):
                    # Acquire each native jaw gently, then retain a fixed loaded
                    # position reference. External loads are never cancelled by
                    # force feedback; native gains/limits/friction are unchanged.
                    parts=set(roles['part_geoms'][str(b)])
                    for arm,grasp_actor in enumerate(actors):
                        if arm_actions[arm][-1]<=0:
                            handover_grip_reference_ids[arm]=None;handover_grip_contact_counts[arm]=0
                            continue
                        if handover_grip_reference_ids[arm] is not None:continue
                        contact_parts=({m.geom('hammer_handle').id} if arm==1 and controller_parameters.get('handover_grip_handle_only_receiver') else parts)
                        contact_groups=(handover_native_pad_groups[arm] if controller_parameters.get('handover_grip_native_pad_only')
                            else roles['pad_groups'][2*arm:2*arm+2])
                        normal=np.zeros(2)
                        for ci,contact in enumerate(d.contact):
                            if contact.dist>0:continue
                            for side,pads in enumerate(contact_groups):
                                if (contact.geom1 in contact_parts and contact.geom2 in pads) or (contact.geom2 in contact_parts and contact.geom1 in pads):
                                    wrench=np.zeros(6);mujoco.mj_contactForce(m,d,ci,wrench);normal[side]+=max(0.,float(wrench[0]))
                        handover_grip_contact_counts[arm]=(handover_grip_contact_counts[arm]+1 if np.all(normal>.01) else 0)
                        if handover_grip_contact_counts[arm]>=controller_parameters.get('handover_grip_confirm_controls',1):
                            reference=hold_gripper_compression(grasp_actor.robot,m,d,
                                controller_parameters['handover_loaded_grip_compression_m'],release_on_open=True,
                                retain_closing_goal=controller_parameters.get('handover_retain_closing_grip_goal',False),
                                closing_direction=(handover_acquisition_reference['closing_direction'] if arm==1 and handover_acquisition_reference is not None else None))
                            reference.update(step=step,time_s=float(d.time),arm=arm,
                                actual_bilateral_normal_force_n=normal.tolist(),bilateral_contact_controls=handover_grip_contact_counts[arm],
                                contact_object_geoms=sorted(contact_parts))
                            if controller_parameters.get('handover_grip_native_pad_only'):
                                reference['contact_native_pad_geoms']=[list(group) for group in contact_groups]
                            if arm==1 and handover_acquisition_reference is not None:
                                handover_acquisition_reference['stop_control_exclusive']=step
                                handover_acquisition_reference['stop_reason']='Original three-control verified loaded-grip capture'
                            handover_grip_reference_ids[arm]=len(handover_grip_references)
                            handover_grip_references.append(reference)
                if scene=='pickplacecan' and phase=='close' and controller_parameters.get('can_loaded_grip_compression_m'):
                    if can_grip_attempt!=grasp_attempt:
                        can_grip_attempt=grasp_attempt;can_grip_reference=None
                    if can_grip_reference is None:
                        parts=set(roles['part_geoms'][str(b)]);normal=np.zeros(2)
                        for ci,contact in enumerate(d.contact):
                            if contact.dist>0:continue
                            for side,pads in enumerate(roles['pad_groups'][:2]):
                                if (contact.geom1 in parts and contact.geom2 in pads) or (contact.geom2 in parts and contact.geom1 in pads):
                                    wrench=np.zeros(6);mujoco.mj_contactForce(m,d,ci,wrench);normal[side]+=max(0.,float(wrench[0]))
                        if np.all(normal>.01):
                            can_grip_reference=hold_gripper_compression(actor.robot,m,d,controller_parameters['can_loaded_grip_compression_m'],release_on_open=True)
                            can_grip_reference.update(time_s=float(d.time),actual_bilateral_normal_force_n=normal.tolist(),grasp_attempt=grasp_attempt)
                action=np.concatenate(arm_actions)
                if case in ('overload','eccentric_torque'):
                    if scene=='pickplacecan' and controller_parameters.get('can_load_after_bin_support') and load_start is None:
                        parts=set(roles['part_geoms'][str(b)]);bin_body=m.body('bin2').id;support=0.
                        if phase in ('lower','release'):
                            for ci,contact in enumerate(d.contact):
                                other=(contact.geom2 if contact.geom1 in parts else contact.geom1 if contact.geom2 in parts else None)
                                if other is not None and other in roles['ground_support_geoms'] and m.geom_bodyid[other]==bin_body and contact.dist<=0:
                                    wrench=np.zeros(6);mujoco.mj_contactForce(m,d,ci,wrench);support+=max(0.,float(wrench[0]))
                        intervened=support>.05

                    if scene=='two-arm-handover' and phase=='transfer' and controller_parameters.get('load_during_bilateral_handover'):
                        donor_grasp,receiver_grasp=env._get_task_info()[:2]
                        intervened=intervened or bool(donor_grasp and receiver_grasp)
                    if intervened and load_start is None:load_start=step
                    duration=controller_parameters.get('load_duration_steps')
                    load_active=load_start is not None and (duration is None or step<load_start+duration)
                rec.control=step;rec.phase=phase
                actions.append(dict(step=step,time_s=float(d.time),phase=phase,action=action.tolist(),
                                    arm_controller_mode='bounded-native-joint-pd' if joint_tracker is not None and joint_tracker.target is not None else 'native-OSC_POSE',
                                    arm_joint_reference_rad=joint_tracker.target.tolist() if joint_tracker is not None and joint_tracker.target is not None else None,
                                    arm_joint_velocity_reference_rads=joint_tracker.velocity_target.tolist() if joint_tracker is not None and joint_tracker.target is not None else None,
                                    arm_payload_share=joint_tracker.payload_scale if joint_tracker is not None and joint_tracker.target is not None else None,
                                    target_position_m=np.asarray(target).tolist(),
                                    receiver_stage=receiver_stage if len(actors)>1 else None,
                                    receiver_motion_goal_position_m=receiver_motion_goal.tolist() if receiver_motion_goal is not None else None,
                                    receiver_command_position_m=receiver_command_position.tolist() if receiver_command_position is not None else None,
                                    phase_motion_goal_position_m=phase_position_goal.tolist() if phase_position_goal is not None else None,
                                    desired_part_position_m=desired_placement.tolist() if part_pose_servo and phase in ('transfer','lower') else None,
                                    controller_goal_position_m=goal.tolist() if goal is not None else None,
                                    object_position_m=d.xpos[roles['objects'][0]].tolist() if roles['objects'] else None,
                                    nullspace_reference_rad=[np.asarray(a.robot.controller.initial_joint).tolist() for a in actors] if controller_parameters.get('joint_limit_avoidance') else None,
                                    posture_ik_error=[a.posture_error for a in actors] if controller_parameters.get('joint_limit_avoidance') else None,
                                    intervention=(load_active if case in ('overload','eccentric_torque') else intervened),holding=holding,
                                    stage_motion_hint=bool(phase=='lower' and np.linalg.norm(action[:3])>1e-3)))
                if scene=='two-arm-handover' and controller_parameters.get('receiver_endpoint_position_integral'):
                    actions[-1]['receiver_endpoint_integral']=dict(
                        enabled=bool(receiver.integral),endpoint_reached=receiver_endpoint_reached,
                        stage_endpoint_world_m=receiver_stage_endpoint.tolist() if receiver_stage_endpoint is not None else None,
                        measured_tcp_world_m=d.site_xpos[receiver.site].tolist(),
                        position_bias_m=receiver.position_bias.tolist(),limit_m=receiver.position_integral_limit,
                        angular_enabled=bool(receiver.angular_integral),angular_bias_rad=receiver.angular_bias.tolist(),
                        angular_limit_rad=receiver.angular_integral_limit,
                        blocked_axis_world=receiver.position_integral_blocked_axis,
                        alignment_gate_ready=bool(receiver_descent_ready))
                    actions[-1]['donor_full_height_pick_tracking_active']=bool(
                        controller_parameters.get('donor_track_full_height_pick') and
                        phase in ('approach','descend') and joint_tracker is not None and joint_tracker.target is not None)
                    actions[-1]['donor_endpoint_tracking_active']=donor_endpoint_tracking_active
                    if controller_parameters.get('donor_track_descend_endpoint'):
                        actions[-1]['donor_descent_gate']=dict(ready=bool(donor_descent_aligned),hold_plane_z_m=donor_descent_hold_z,
                            measured_tcp_world_m=d.site_xpos[actor.site].tolist(),pick_goal_world_m=phase_position_goal.tolist() if phase=='descend' and phase_position_goal is not None else None)
                        if controller_parameters.get('donor_descent_settle_confirm_controls'):
                            actions[-1]['donor_descent_gate'].update(geometric_ready=bool(donor_descent_geometric_ready),
                                settled_controls=donor_descent_settle_count,maximum_joint_speed_rads=donor_descent_joint_speed)
                    if controller_parameters.get('donor_retain_blocked_endpoint'):
                        actions[-1]['donor_blocked_endpoint_reference_id']=(donor_blocked_endpoint_reference['identifier'] if donor_blocked_endpoint_reference is not None else None)
                if receiver_joint_tracker is not None:
                    actions[-1]['receiver_controller_mode']='bounded-native-joint-pd' if receiver_joint_tracker.target is not None else 'native-OSC_POSE'
                    actions[-1]['receiver_joint_reference_rad']=receiver_joint_tracker.target.tolist() if receiver_joint_tracker.target is not None else None
                    actions[-1]['receiver_joint_velocity_reference_rads']=receiver_joint_tracker.velocity_target.tolist() if receiver_joint_tracker.target is not None else None
                    if controller_parameters.get('receiver_retarget_current_endpoint'):
                        actions[-1]['receiver_approach_segment_index']=(len(receiver_approach_route['segments'])-1 if receiver_joint_tracker.target is not None else None)
                if scene=='nut-assembly' and controller_parameters.get('nut_joint_guided_transfer'):
                    actions[-1]['nut_transfer_route_index']=nut_transfer_route_index if nut_guidance_active else None
                    actions[-1]['nut_transfer_joint_reference_rad']=nut_joint_command.tolist() if nut_guidance_active else None
                    actions[-1]['nut_transfer_target_rotation']=np.asarray(rotation).tolist() if nut_guidance_active else None
                    if controller_parameters.get('nut_pause_guidance_when_holding'):
                        actions[-1]['nut_transfer_reference_state']=('PAUSED_NATIVE_POSE_HOLD' if holding else 'FK_TASK_REFERENCE' if nut_guidance_active else 'INACTIVE')
                        actions[-1]['nut_pose_hold_target_rotation']=np.asarray(rotation).tolist() if holding else None
                if scene=='two-arm-handover' and controller_parameters.get('handover_loaded_grip_compression_m'):
                    actions[-1]['handover_grip_reference_ids']=list(handover_grip_reference_ids)
                    actions[-1]['handover_grip_contact_controls']=list(handover_grip_contact_counts)
                if scene=='two-arm-handover' and controller_parameters.get('handover_hold_measured_dual_grasp_pose'):
                    actions[-1]['handover_dual_pose_hold_active']=bool(dual_pose_hold_active)
                    if controller_parameters.get('handover_bound_contact_acquisition'):
                        actions[-1]['handover_acquisition_reference_id']=(handover_acquisition_reference['identifier'] if handover_acquisition_reference is not None and handover_acquisition_reference['stop_control_exclusive'] is None else None)
                    if controller_parameters.get('handover_center_measured_pad_acquisition'):
                        actions[-1]['handover_acquisition_centering']=receiver_acquisition_centering
                    if controller_parameters.get('handover_native_pad_grasp_depth'):
                        actions[-1]['handover_pad_depth_reference']=receiver_pad_depth_reference
                    actions[-1]['donor_target_rotation']=np.asarray(rotation).tolist()
                    actions[-1]['receiver_target_rotation']=np.asarray(receiver_rotation).tolist()
                    if controller_parameters.get('handover_pose_hold_tracks_native_grasp'):
                        actions[-1]['handover_dual_pose_hold_id']=(handover_dual_pose_hold['identifier'] if dual_pose_hold_active else None)
                        actions[-1]['handover_dual_pose_confirm_count']=handover_dual_pose_confirm_count
                        actions[-1]['handover_dual_pose_native_grasp_state']=dual_native_state
                        actions[-1]['handover_dual_pose_native_pad_normal_n']=dual_native_normal.tolist()
                _,reward,done,info=env.step(action)
                success=bool(env._check_success());native_success|=success
                success_ticks=success_ticks+1 if success else 0
                if step%100==0:
                    print(f'{scene} {case} seed={seed} step={step} phase={phase} tcp={d.site_xpos[actor.site]} target={target}',flush=True)
                    if scene=='two-arm-handover':
                        print(f'receiver_tcp={d.site_xpos[actors[1].site]} receiver_target={p} grasp={env._get_task_info()[:2]} object={d.xpos[b]}',flush=True)
                if scene=='two-arm-handover' and phase=='close' and ticks==34:
                    print(f'pickup tcp={d.site_xpos[actor.site]} target={target} object={d.xpos[b]} grasp={env._get_task_info()[:2]}',flush=True)
                if done:break
                if scene=='two-arm-handover' and success_ticks>=3:
                    clearance=controller_parameters.get('donor_clearance_before_done_m',0.)
                    if np.linalg.norm(d.site_xpos[actor.site,:2]-np.asarray(env._handle_xpos)[:2])>=clearance:break
                if phase=='close' and ticks>=controller_parameters.get('close_phase_steps',35) and controller_parameters.get('verified_pickup'):
                    grasped=bool(env._get_task_info()[0]) if scene=='two-arm-handover' else bool(env._check_grasp(
                        gripper=actor.robot.gripper,object_geoms=env.nuts[0] if scene=='nut-assembly' else env.cubeA if scene=='stack' else env.objects[idx]))
                    if not grasped:
                        if grasp_attempt>=2:break
                        grasp_attempt+=1;phase='descend';ticks=0;actor.position_bias[:]=0.
                        continue
                if (scene=='nut-assembly' and phase=='lower' and success and nut_release_height
                        and not controller_parameters.get('nut_actual_part_arrival')):
                    # The part has entered the native peg placement region.
                    # Stop pressing before waiting for a wrist offset that can
                    # become unreachable once the nut is supported by the peg.
                    phase='release';ticks=0
                    continue
                if scene!='wipe':
                    distance=np.linalg.norm(d.site_xpos[actor.site]-target)
                    if phase_position_goal is not None:distance=np.linalg.norm(d.site_xpos[actor.site]-phase_position_goal)
                    if scene=='nut-assembly' and phase in ('transfer','lower','release'):
                        distance=np.linalg.norm((nut_goal+[0.,0.,nut_release_height] if phase=='lower' else desired_part)-d.xpos[b])
                    if part_pose_servo and phase in ('transfer','lower'):
                        distance=np.linalg.norm(desired_placement-d.xpos[b])
                    settled=distance<.012
                    if part_pose_servo and phase in ('transfer','lower'):
                        settled=distance<.006 and d.xmat[b].reshape(3,3)[2,2]>np.cos(.05)
                    if scene=='pickplacecan' and phase=='lower' and controller_parameters.get('supported_bin_release'):
                        support=False;floor_geom=roles['bin_release_geometry']['floor_geom'];parts=roles['part_geoms'][str(b)]
                        for contact_index,contact in enumerate(d.contact):
                            if contact.dist<=0 and ((contact.geom1==floor_geom and contact.geom2 in parts) or
                                (contact.geom2==floor_geom and contact.geom1 in parts)):
                                force=np.zeros(6);mujoco.mj_contactForce(m,d,contact_index,force);support=support or force[0]>.05
                        if controller_parameters.get('can_open_on_actual_floor_support'):
                            # Open on actual destination-floor support instead
                            # of continuing to lower a softly held, seated can
                            # while chasing its last few degrees of tilt. This
                            # changes a physical command, not the independent
                            # task predicate or seated-release classifier.
                            placement_error=desired_placement-d.xpos[b]
                            settled=(support and np.linalg.norm(placement_error[:2])<.015
                                and abs(placement_error[2])<.006
                                and d.xmat[b].reshape(3,3)[2,2]>np.cos(.20))
                        else:settled=settled and support
                    if scene=='pickplacecan' and phase=='lower' and controller_parameters.get('can_stable_release_steps') and not controller_parameters.get('can_open_on_actual_floor_support'):
                        velocity=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,b,velocity,0)
                        stable=(np.linalg.norm(velocity[:3])<=controller_parameters['can_release_spin_rads'] and
                                np.linalg.norm(velocity[3:])<=controller_parameters['can_release_linear_speed_ms'])
                        seated_ticks=seated_ticks+1 if settled and stable else 0
                        settled=seated_ticks>=controller_parameters['can_stable_release_steps']
                    if scene=='nut-assembly' and phase=='lower' and nut_release_height:
                        settled=distance<.004
                        if controller_parameters.get('nut_actual_part_arrival'):
                            from esrb.controlled.nut_release import ready
                            settled=settled and ready(d.xpos[b],nut_goal+[0.,0.,nut_release_height],d.xmat[b].reshape(3,3),nut_rotation,
                                xy_tolerance=controller_parameters['nut_release_xy_tolerance_m'],
                                height_tolerance=controller_parameters['nut_release_height_tolerance_m'],
                                angle_tolerance=controller_parameters['nut_release_angle_tolerance_rad'])
                    if scene=='stack' and phase=='lower' and controller_parameters.get('stack_supported_open'):
                        # Stop squeezing a genuinely supported stack instead of
                        # dragging the lower cube while chasing residual tilt.
                        # This commands opening; native success and measurement
                        # criteria are still evaluated independently afterwards.
                        actual_support=False;support_normal_sum=0.
                        parts=set(roles['part_geoms'][str(b)])
                        other={g for g in range(m.ngeom) if int(m.geom_bodyid[g])==cube_b}
                        for ci,contact in enumerate(d.contact):
                            if contact.dist<=0 and ((contact.geom1 in parts and contact.geom2 in other) or
                                (contact.geom2 in parts and contact.geom1 in other)):
                                wrench=np.zeros(6);mujoco.mj_contactForce(m,d,ci,wrench)
                                support_normal_sum+=max(0.,float(wrench[0]))
                                actual_support=actual_support or wrench[0]>.05
                        if controller_parameters.get('stack_sum_support_normals'):actual_support=support_normal_sum>.05
                        close_to_goal=np.all(np.abs(desired_placement-d.xpos[b])<np.array([.010,.010,.008]))
                        seated_ticks=seated_ticks+1 if actual_support and close_to_goal else 0
                        settled=seated_ticks>=5
                    if phase in ('approach','descend'):
                        relative=rotation.T@d.site_xmat[actor.site].reshape(3,3)
                        settled=settled and (np.trace(relative)-1)/2>np.cos(.04)
                        if controller_parameters.get('native_pick_position_tolerance_m'):
                            settled=settled and distance<controller_parameters['native_pick_position_tolerance_m']
                    if scene=='nut-assembly' and phase=='transfer':
                        relative=nut_rotation.T@d.xmat[b].reshape(3,3)
                        tolerance=controller_parameters.get('transfer_orientation_tolerance_rad',.03)
                        nut_stable=nut_stable+1 if distance<.003 and (np.trace(relative)-1)/2>np.cos(tolerance) else 0
                        settled=nut_stable>=10
                        if controller_parameters.get('nut_joint_guided_transfer'):settled=settled and nut_transfer_arrived
                    if scene=='two-arm-handover' and phase in ('approach','descend') and donor_pick_plan is not None and controller_parameters.get('donor_pick_joint_guidance',True):
                        settled=settled and donor_pick_phase_arrived
                    if scene=='two-arm-handover' and phase=='descend' and controller_parameters.get('donor_alignment_gated_descent'):
                        settled=settled and donor_descent_aligned
                    if joint_tracker is not None and joint_tracker.target is not None:settled=settled and donor_pd_arrived
                    advance=(settled and ticks>=8 and not holding)
                    if scene=='two-arm-handover' and case!='primary' and phase=='transfer':advance=advance and receiver_ticks>=handover_confirm_steps
                    if phase in ('close','release'):advance=ticks>=(controller_parameters.get('close_phase_steps',35) if phase=='close' else 35+controller_parameters.get('release_delay_steps',0))
                    if phase=='verify':advance=ticks>=25
                    if advance:
                        if phase=='verify':break
                        phase=stages[stages.index(phase)+1];ticks=0
                    phase_limit=(controller_parameters.get('handover_transfer_max_steps',600)
                        if scene=='two-arm-handover' and phase=='transfer' else
                        600 if scene=='nut-assembly' and phase in ('transfer','lower') else 250)
                    if (scene=='two-arm-handover' and phase in ('approach','descend') and donor_pick_plan is not None
                            and (donor_pick_plan['approach_height_m']<.15 or controller_parameters.get('donor_track_full_height_pick'))):
                        phase_limit=controller_parameters.get('donor_reachable_pick_max_steps',phase_limit)
                    if donor_endpoint_tracking_active:
                        phase_limit=controller_parameters['donor_endpoint_tracking_max_steps']
                    if scene=='two-arm-handover' and phase=='lift' and controller_parameters.get('donor_loaded_joint_tracking'):
                        phase_limit=controller_parameters['donor_loaded_lift_max_steps']
                    if ticks>=phase_limit:break
                elif native_success:break
            result=dict(status='RECORDED',initial_state_sha256=initial,model_sha256=rec.geometry['model_sha256'],
                control_steps=len(actions),physics_steps=rec.count,simulation_time_s=float(d.time),
                native_control_horizon_steps=kwargs['horizon'],
                task_success=bool(env._check_success()),native_task_success_any=native_success,
                task_score=float(reward),native_done=bool(done),intervention_executed=intervened,
                environment=metadata.environment,controller='native OSC_POSE with bounded native joint tracking' if joint_tracker is not None and joint_tracker.steps else 'OSC_POSE',control_freq_hz=20,
                camera='disabled for state-only acceptance; task camera assets unchanged',
                failure_reason=None if native_success else controller_stop_reason or f'controller ended at {phase}',
                receiver_kinematics_plan=receiver_side_plan,receiver_kinematics_alternatives=receiver_side_alternatives,
                nut_kinematics_plan=nut_plan,nut_kinematics_alternatives=nut_plan_alternatives,
                nut_carried_transfer_plan=nut_transfer_route,
                nut_legal_hold_pose=(dict(time_s=native_hold_time,position_m=native_hold_target.tolist(),rotation=native_hold_rotation.tolist(),posture_rad=native_hold_posture.tolist())
                    if scene=='nut-assembly' and controller_parameters.get('nut_pause_guidance_when_holding') and native_hold_target is not None else None),
                nut_jam_gripper_reference=nut_jam_gripper_reference,can_loaded_gripper_reference=can_grip_reference,
                can_transfer_bias_reset=can_transfer_bias_reset,donor_pick_posture_updates=donor_pick_posture_updates,
                native_joint_tracking=joint_tracker.receipt() if joint_tracker is not None else None)
            if receiver_joint_tracker is not None:
                result['receiver_native_joint_tracking']=receiver_joint_tracker.receipt()
                result['receiver_checked_approach_route']=receiver_approach_route
                result['receiver_retarget_attempts']=receiver_retarget_attempts
            if controller_parameters.get('donor_full_height_endpoint_tracking_only'):
                result['donor_endpoint_fallback_attempts']=donor_endpoint_fallback_attempts
            if controller_parameters.get('donor_retain_blocked_endpoint'):
                result['donor_blocked_endpoint_references']=donor_blocked_endpoint_references
            if scene=='two-arm-handover' and controller_parameters.get('handover_loaded_grip_compression_m'):
                result['handover_loaded_grip_references']=handover_grip_references
                if controller_parameters.get('handover_bound_contact_acquisition'):
                    result['handover_acquisition_references']=handover_acquisition_references
            if scene=='two-arm-handover' and controller_parameters.get('handover_hold_measured_dual_grasp_pose'):
                result['handover_dual_pose_hold']=(handover_dual_pose_holds[0] if handover_dual_pose_holds else None) if controller_parameters.get('handover_pose_hold_tracks_native_grasp') else handover_dual_pose_hold
                if controller_parameters.get('handover_pose_hold_tracks_native_grasp'):
                    result['handover_dual_pose_holds']=handover_dual_pose_holds
            result['native_reset_boundary']=reset_boundary_receipt
            result['controlled_native_physics']=physics_receipt
            result['nut_external_load_pose_hold']=dict(anchor=nut_load_pose,control_steps=nut_load_hold_ticks) if nut_load_pose else None
            result['nut_release_posture_reference_rad']=nut_release_posture.tolist() if nut_release_posture is not None else None
            result['handover_kinematics_plan']=handover_plan
            result['handover_kinematics_alternatives']=handover_plan_alternatives
            result['handover_replanning']=handover_replanning
            result['donor_carried_lift_plan']=donor_lift_plan
            result['handover_native_pose_finish']=handover_native_finish
            result['donor_pick_plan']=donor_pick_plan;result['donor_pick_alternatives']=donor_pick_alternatives
            result['donor_pick_execution']=('native Cartesian task goals with screened jaw parity and local native posture solve; geometric joint path is not an executed trajectory' if not controller_parameters.get('donor_pick_joint_guidance',True) else 'retained FK joint waypoints') if donor_pick_plan is not None else None
            if joint_tracker is not None and joint_tracker.steps:
                result['donor_pick_execution']=('bounded native torque tracking in low-height pickup and planned loaded phases; declared payload share and every applied torque recorded'
                    if controller_parameters.get('donor_loaded_joint_tracking') else
                    'bounded actual native joint-torque tracking during low-height unloaded pickup; joint references and every applied torque recorded, no state/model/limit edits')
            elif donor_pick_posture_updates:
                result['donor_pick_execution']='native Cartesian goals with current-waypoint private IK null references during low-height pickup; no claim that a geometric joint path was executed'
            result['final_object_poses']=[dict(body=int(body),position_m=d.xpos[body].tolist(),
                rotation=d.xmat[body].reshape(3,3).tolist()) for body in roles['objects']]
            result['final_contact_pairs']=[]
            for contact_index,contact in enumerate(d.contact):
                wrench=np.zeros(6);mujoco.mj_contactForce(m,d,contact_index,wrench)
                if wrench[0]>.01:
                    result['final_contact_pairs'].append(dict(
                        geoms=[int(contact.geom1),int(contact.geom2)],
                        names=[m.geom(int(contact.geom1)).name,m.geom(int(contact.geom2)).name],
                        normal_force_n=float(wrench[0])))
            if scene=='two-arm-handover':
                native_info=env._get_task_info()
                if controller_parameters.get('export_native_diagnostic_nans'):
                    from esrb.controlled.native_diagnostics import task_info_snapshot
                    result['final_native_grasp_state'],result['native_task_info_diagnostics']=task_info_snapshot(native_info)
                else:result['final_native_grasp_state']=list(native_info)
            if scene=='wipe':
                near=[]
                for joint in env.robots[0]._ref_joint_indexes:
                    q=float(d.qpos[m.jnt_qposadr[joint]]);lo,hi=map(float,m.jnt_range[joint])
                    if lo!=hi and not lo+.1<q<hi-.1:
                        near.append(dict(joint=m.joint(joint).name,position_rad=q,
                            margin_rad=min(q-lo,hi-q),native_margin_rad=.1))
                contact_termination=bool(env.check_contact(env.robots[0].robot_model))
                result.update(wiped_markers=len(env.wiped_markers),total_markers=env.num_markers,
                              native_collision_count=env.collisions,native_force_excess_count=env.f_excess,
                              native_robot_contact=contact_termination,native_joint_limit_proximity=near)
                if done and not native_success:
                    result['failure_reason']='native robot contact' if contact_termination else 'native joint-limit proximity' if near else 'native termination'
        (folder/'actions.json').write_text(json.dumps(actions,separators=(',',':'))+'\n')
        return result
    finally:
        try:env.close()
        finally:boundary.__exit__(None,None,None)

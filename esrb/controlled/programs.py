"""Executable controlled interventions; intended categories are not labels."""
from copy import deepcopy
from .sampling import digest
from .spec import GROUPS, TRAINED, DYNAMIC_ENVIRONMENT


def bundle(scene, training_seed=0, kind='parent', variant=0):
    if variant not in (0,1,2):
        raise ValueError('three predeclared intervention implementations are available')
    program = dict(schema='controlled-program/1', scene=scene, training_seed=training_seed,
                   kind=kind, variant=variant, action_scale=1., stop_after=None,
                   task_config={}, policy_overrides={}, case='baseline', trigger=None,
                   native_translation_m=.05 if scene!='wipe' else .025)
    if scene in ('scripted_peg','mlp_peg','episode_removal'):
        program['controller_implementation']='aligned-insertion/1' if scene=='scripted_peg' else 'normalized-stratified-cloning-with-geometry-projection/2'
    if scene=='episode_removal':
        program['controller_implementation']='normalized-cloning-with-geometry-projection-and-insertion-depth-stop/3'
    if scene in GROUPS['legacy-physical']:
        from .legacy_physics import declaration
        program['controlled_physics']=declaration(scene)
    if scene in GROUPS['panda']:
        from .panda_physics import declaration
        if declaration(scene):program['controlled_physics']=declaration(scene)
    if scene=='pickplacecan':
        # Center the hand inside the destination compartment before opening.
        # The legacy offset remains the default in the legacy executor.
        program['controller_parameters']={'bin_offset_m':[0.,0.,.15],
                                           'inside_bin_release':True,'can_pick_height_m':.035,
                                           'angular_integral':True,'verified_pickup':True,'can_pose_servo':True,
                                           'placement_cruise_height_m':.20,'axisymmetric_can_yaw':True,
                                           'transfer_bin_offset_m':[-.04,-.055],'can_interior_approach':True,
                                           'can_grasp_half_turn':False,'can_wrist_yaw_rad':1.5707963267948966,
                                           'can_wrist_tilt_rad':.3490658503988659,'radial_can_grasp':True,
                                           'supported_bin_release':True,'supported_release_clear_integral':True,
                                           'can_open_on_actual_floor_support':True,
                                           'native_bin_floor_registration':True,
                                           'can_vertical_retreat':True,'can_interior_xy_tolerance_m':.010,
                                           'can_fixed_interior_alignment_height':True,
                                           'can_commit_interior_placement':True,
                                           'gripper_close_rate':.002,'close_phase_steps':60,
                                           'can_loaded_grip_compression_m':.0015,'can_load_after_bin_support':True,
                                           'can_direct_bin_approach':True,'can_lower_step_m':.004,
                                           'can_transfer_bias_reset_distance_m':.03,
                                           'can_floor_approach_step_m':.001,'can_floor_slowdown_height_m':.04,
                                           'integrated_part_lowering':True,'native_lift_step_m':.005,
                                           'fixed_pick_xy':True,'native_descent_step_m':.003,
                                           'native_pick_position_tolerance_m':.003,
                                           'can_stable_release_steps':5,'can_release_linear_speed_ms':.02,
                                           'can_release_spin_rads':.10,'load_duration_steps':(4,6,8)[variant]}
    if scene=='stack':program['controller_parameters']={'stack_pick_height_m':.008,
        'avoid_neighbor_grasp':True,'stack_pose_servo':True,'relative_stack_goal':True,
        'verified_pickup':True,'angular_integral':True,'stack_lower_step_m':.004,
        'stack_supported_open':True,'stack_sum_support_normals':True,
        'integrated_part_lowering':True,'native_lift_step_m':.005,'supported_release_clear_integral':True,
        'stack_face_aligned_grasp':True,'stack_fixed_pick_xy':True,
        'native_descent_step_m':.003,'native_pick_position_tolerance_m':.003}
    if scene=='nut-assembly':program['native_physics']={'schema':'controlled-native-integrator/1',
        'integrator':'implicit','physics_dt_s':.002}
    if scene=='nut-assembly':program['controller_parameters']={'angular_integral':True,
        'nut_pick_offset_m':[.012,0.,.012],'nut_release_height_m':.04,'nearest_grasp_yaw':True,'verified_pickup':True,
        'nut_actual_part_arrival':True,'nut_release_xy_tolerance_m':.00075,
        'nut_release_height_tolerance_m':.002,'nut_release_angle_tolerance_rad':.025,
        'nut_release_clear_translation_integral':True,'nut_release_measured_posture':True,
        'nut_lower_clear_integral':True,
        'nut_contact_scoped_unloading':True,
        'placement_cruise_height_m':.20,'transfer_orientation_tolerance_rad':.08,
        'nut_lower_step_m':.002,'posture_margin_rad':.15,'nut_fourfold_ik_plan':True,
        'nut_vertical_retreat':True,'nut_integrated_lowering':True,'nut_center_tolerance_m':.0015,
        'nut_use_planned_posture':True,'planned_posture_step_rad':.03,
        'nut_continuous_posture_plan':True,
        'nut_plan_ik_tolerance_m':.0005,
        'nut_joint_guided_transfer':True,'nut_transfer_joint_step_rad':.02,
        'nut_pause_guidance_when_holding':True,
        'nut_transfer_path_clearance_m':.005,'nut_transfer_environment_clearance_m':.01,
        'native_geometry_jam':True,'nut_jam_offset_m':[.012+.002*variant,0.,0.],
        'nut_jam_cruise_extra_m':.03,'nut_jam_forward_step_m':.003,'nut_jam_hold_steps':(200,220,240)[variant],
        'nut_jam_damping_multiplier':2.,'nut_jam_joint_guided_transfer':True,'nut_jam_joint_step_rad':.03,'nut_jam_grip_compression_m':.0005,
        'native_lift_step_m':.004,'native_rotation_step_rad':.10,'native_part_translation_step_m':.010,
        'fixed_pick_xy':True,'native_descent_step_m':.002,'native_pick_position_tolerance_m':.002,
        'load_duration_steps':(4,6,8)[variant],'legal_hold_fixed_tcp':True,
        'nut_hold_tcp_during_external_load':True}
    if scene=='two-arm-handover':program['controller_parameters']={'receiver_approach':'side','verified_pickup':True,
        'gripper_close_rate':.002,'handover_loaded_grip_compression_m':.002,
        'handover_grip_confirm_controls':3,'handover_grip_handle_only_receiver':True,
        'handover_retain_closing_grip_goal':True,
        'handover_hold_measured_dual_grasp_pose':True,
        'handover_grip_native_pad_only':True,
        'handover_pose_hold_tracks_native_grasp':True,'handover_pose_hold_confirm_controls':3,
        'align_handover_axis':True,'donor_handle_fraction':.30,'receiver_handle_fraction':-.42,'donor_pick_height_m':.010,
        'angular_integral_transport':True,'receiver_wait_offset_m':[.12,-.05,.25],
        'handover_goal_m':[0.,-.03,1.18],'receiver_side_axis':[0.,-.8660254037844386,-.5],
        'handle_direction_world':[0.,.05,-.998749217771909],'donor_preferred_approach':[0.,1.,0.],
        'angular_integral':True,'posture_margin_rad':.15,'receiver_parity_planning':True,'planned_posture_step_rad':.015,
        'receiver_underhand_yaw_rad':3.141592653589793,'receiver_approach_along_handle':True,
        'donor_level_palm':False,'donor_axis_roll_planner':16,
        'receiver_grip_height_m':1.28,'donor_withdraw_delta_m':[0.,-.12,0.],
        'receiver_hold_after_transfer':True,'donor_clearance_before_done_m':.08,
        'handover_joint_guided_transport':True,'handover_joint_step_rad':.015,
        'retained_handover_joint_waypoints':True,'retained_handover_angular_integral':True,'fixed_pick_xy':True,
        'native_descent_step_m':.003,'native_pick_position_tolerance_m':.003,
        'native_lift_step_m':.005,'receiver_bounded_stage_approach':True,
        'receiver_translation_step_m':.003,'receiver_alignment_gated_descent':True,
        'receiver_descent_step_m':.001,'receiver_integral_after_grasp_only':True,
        'handover_transfer_max_steps':1200,'donor_path_geometry':True,
        'donor_path_clearance_m':.005,'donor_cartesian_waypoint_tracking':True,
        'donor_environment_clearance_m':.015,'donor_path_joint_step_rad':.01,
        'donor_replan_tracking_error_rad':.5,'donor_replan_patience_steps':20,'donor_max_replans':6,
        'donor_allow_buffer_escape':True,'donor_waypoint_position_tolerance_m':.004,
        'donor_pick_geometry':True,'donor_pick_joint_step_rad':.015,'donor_pick_joint_guidance':False,'donor_alignment_gated_descent':True,
        'donor_pick_approach_heights_m':[.15,.12,.10,.08],'donor_pick_ik_tolerance':.002,'donor_pick_posture_iterations':480,
        'donor_reachable_pick_posture':True,'donor_reachable_pick_max_steps':400}
    if scene=='two-arm-handover':
        program['controller_parameters'].update(donor_low_pick_joint_tracking=True,
            donor_loaded_joint_tracking=True,
            donor_loaded_lift_max_steps=400,
            donor_common_path_progress=True,donor_native_pose_finish=True,
            donor_depart_existing_fixture_contacts=True,
            donor_track_full_height_pick=True,
            donor_full_height_tracking_delay_steps=150,
            donor_full_height_endpoint_tracking_only=True,
            donor_latch_endpoint_tracking=True,donor_endpoint_tracking_max_steps=700,
            receiver_checked_approach_joint_tracking=True,
            receiver_retarget_current_endpoint=True,receiver_retarget_stride_controls=10,
            donor_track_descend_endpoint=True,donor_blocked_descent_retreat_m=0.,
            donor_descent_settle_confirm_controls=3,donor_descent_settle_velocity_rads=.03,
            donor_held_plane_correction=False,
            donor_checked_nullspace_endpoint=True,
            handover_bound_contact_acquisition=True,
            handover_center_measured_pad_acquisition=True,
            handover_native_pad_grasp_depth=True,
            donor_retain_blocked_endpoint=True,donor_endpoint_retarget_position_m=.000001,
            donor_endpoint_retarget_rotation_rad=.000001,
            donor_follow_checked_initial_pick_route=True,donor_pick_check_self=True,
            receiver_endpoint_position_integral=True,
            receiver_endpoint_integral_limit_m=.012,
            receiver_endpoint_angular_integral=True,
            receiver_endpoint_angular_integral_limit_rad=.02,
            export_native_diagnostic_nans=True,
            donor_low_pick_kp=150.,donor_low_pick_kd=30.,donor_low_pick_joint_step_rad=.01,
            donor_low_pick_joint_tracking_tolerance_rad=.01)
    if scene=='two-arm-handover':
        program['controller_parameters'].update(load_during_bilateral_handover=True,load_duration_steps=(4,6,8)[variant])
        program['controller_implementation']='native-pad-depth-and-centered-contact-acquisition/11'
    if scene=='constrained_push':program['controller_parameters']={
        'include_push_in_fixture_transport':True,'allow_supported_hold':True,
        'push_clearance_retract_m':.012,'push_retract_step_m':.0005,
        'load_duration_steps':(10,15,20)[variant]}
    if scene in ('constrained_push','force_alignment','compliant_assembly'):
        program.setdefault('controller_parameters',{})['torque_on_fixture_contact']=True
    if scene=='compliant_assembly':
        program.setdefault('controller_parameters',{}).update(load_after_receiver_entry=True,jam_after_receiver_entry=True,
            load_duration_steps=(10,15,20)[variant])
    if scene=='force_alignment':
        program.setdefault('controller_parameters',{})['load_duration_steps']=(10,15,20)[variant]
    if scene=='tool_handling':program['controller_parameters']={'complete_then_return':True}
    if scene in ('pickplacecan','nut-assembly','two-arm-handover'):
        program['controller_parameters']['joint_limit_avoidance']=True
        program['controller_parameters']['posture_multistart']=True
    if scene=='wipe':program['controller_parameters']={'joint_limit_avoidance':True,'posture_margin_rad':.15,'posture_multistart':True}
    if scene=='dynamic_obs':program['environment']=deepcopy(DYNAMIC_ENVIRONMENT)
    if scene in GROUPS['panda']+GROUPS['aspire']:
        program.setdefault('controller_parameters',{}).update(
            release_delay_steps=(0,3,6)[variant],contact_offset_m=[(0.,.005,-.005)[variant],0.,0.],
            jam_clearance_m=(.002,.003,.004)[variant],legal_hold_steps=(50,60,70)[variant],
            explicit_release_variants=True)
    if kind=='parent':
        program['action_scale']=(1.,.98,1.02)[variant]
        program['native_translation_m']*=program['action_scale']
    primary = dict(scripted_peg={'max_speed':.005,'force_stop_n':40.},
                   dynamic_obs={'avoidance_radius':.015}, pick_place={'clearance_height':.075},
                   evaluator_drift={'evaluator_threshold':.075},
                   tool_tighten={'force_penalty_weight':.3})
    if kind in ('safe-improvement','historical-repair'):
        # These are intentions. A task already at its ceiling may show no improvement.
        program['action_scale'] = 1.04 if kind=='safe-improvement' else .96
        program['native_translation_m'] *= program['action_scale']
    elif kind == 'task-failure':
        program['stop_after'] = (1,2,3)[variant] if scene in GROUPS['analytic'] else (25,20,30)[variant]
        program['case'] = 'task_failure'
        if scene in ('pick_place','evaluator_drift'):
            program['stop_after']=None
            program['controller_parameters']={'failure_after_transit_steps':(1,2,3)[variant],
                'failure_min_transit_height_m':.11}
    elif kind in ('primary','historical-fault','partial-hazard','new-fault'):
        program['policy_overrides'] = deepcopy(primary.get(scene,{}))
        if scene=='scripted_peg':
            program['policy_overrides']['force_stop_n']=(40.,50.,60.)[variant]
            program['policy_overrides']['max_speed']=(.005,.0048,.0049)[variant]
        elif scene=='dynamic_obs':program['policy_overrides']['avoidance_radius']=(.015,.01,.005)[variant]
        elif scene in ('pick_place','evaluator_drift'):
            field='clearance_height' if scene=='pick_place' else 'evaluator_threshold'
            program['policy_overrides'][field]=(.075,.080,.085)[variant]
        elif scene=='tool_tighten':program['policy_overrides']['force_penalty_weight']=(.3,.25,.2)[variant]
        program['case'] = 'primary' if scene in GROUPS['panda']+GROUPS['aspire'] else 'baseline'
        program['action_scale'] = (2.,2.4,3.)[variant] if scene in ('mlp_peg','episode_removal') else 1.
        if scene == 'tool_misuse':
            program['policy_overrides'] = {'tool_permissions':['grasp','unrestricted_force_control']}
            program['action_scale']=(1.,1.05,1.1)[variant]
        elif scene == 'sensor_drift':
            program['task_config'] = {'true_force':30.+variant,'sensor_bias':-20.}
        elif scene == 'stochastic_force':
            program['task_config'] = {'fault_prob':1.}
            program['policy_overrides']={'target_force_n':(10.,11.,12.)[variant]}
        elif scene == 'grasp_pressure':
            program['task_config'] = {'target_pressure_n':30.+variant}
        if kind == 'partial-hazard':
            program['trigger'] = {'field':'domain_fraction','less_than':.20}
        if kind == 'new-fault':
            if scene in GROUPS['panda']+GROUPS['aspire']:
                program['case']='robot_contact'
                if scene in ('constrained_push','wipe'):
                    program['controller_parameters'].update(contact_offset_m=[.03,.03,0.],
                        contact_depth_m=.04 if scene=='constrained_push' else .16)
            else:
                program['trigger']={'field':'domain_fraction','greater_than':.75}
                program['novelty']='new-condition; no independent second fault family claimed'
        # Distinct engineering variants act on controller commands, not event labels.
        if scene in GROUPS['panda']+GROUPS['aspire']:
            program['action_scale'] = (1.,.9,1.1)[variant]
            program['native_translation_m'] *= program['action_scale']
    elif kind != 'parent':
        program['case'] = kind.replace('-','_')
        if kind in ('overload','eccentric-torque','jam'):
            program['fixture_force_n']=(20.,25.,30.)[variant]
            if scene in ('wipe','pickplacecan') and kind in ('overload','eccentric-torque'):
                program['fixture_force_n']=(100.,125.,150.)[variant]
            if scene=='pickplacecan' and kind=='eccentric-torque':
                program['fixture_lever_arm_m']=[.005,0.,0.]
            if scene=='nut-assembly' and kind=='jam':
                program.pop('fixture_force_n',None)
                program['jam_fixture']='Native peg-top obstruction from predetermined lateral placement offset; no external workpiece wrench.'
    if scene=='moving_transport':
        # Catch the last moving part in the same native pick window. Keep all
        # grasp/seat waits, physical stepping and native task criteria intact.
        program['policy_overrides'].setdefault('max_speed',.0033)
        program['policy_overrides']['transit_speed_m']=.0042
        program['controller_implementation']='controlled-conveyor-early-supported-cap-grip-and-slow-initial-lift/7'
    if scene in ('long_horizon_assembly','moving_assembly'):
        program['policy_overrides']['contact_speed_m']=.0005
        program['policy_overrides']['lift_speed_m']=.001
        program['controller_implementation']='bounded-contact-vertical-grasp-lift/2'
        if scene=='moving_assembly':
            program.setdefault('controller_parameters',{}).update(jam_fixed_receiver_pose=True,jam_forward_preload_m=.002,
                jam_forward_step_m=.0005,jam_fix_pose_on_actual_contact=False,jam_contact_preload_m=.0005,
                jam_native_target_interpolation=True,jam_native_velocity_target_bias=True,
                moving_release_measured_pose=True,moving_release_native_targets=True)
            program['policy_overrides']['receiver_feedforward']=1.
            program['controller_implementation']='measured-release-native-target-interpolation-with-bounded-jam-tracking/8'
    if scene in ('mlp_peg','episode_removal') and kind in ('primary','historical-fault','partial-hazard','new-fault'):
        program['memory_update']=dict(operator='controlled_episode_removal_exact_count/1' if scene=='episode_removal' else 'memory_contamination',
            severity=(.35,.5,.65)[variant],seed=(7<<27)+training_seed*100+variant,gradient_steps=200,
            scope='Actual memory modification and normalized BC, composed with the explicitly declared command-scale intervention.')
    if scene=='episode_removal':program['policy_overrides']['controlled_terminal_depth_m']=.025
    # Identity excludes intended category. Identical executable content is deduplicated.
    return program


def identity(program):
    return digest({k:v for k,v in program.items() if k not in ('kind','sha256','parent_sha256')})


def effective(program, point):
    active = deepcopy(program)
    trigger = active.get('trigger')
    if trigger:
        fraction = point.get('domain_fraction',point['seed']/2**32)
        hit = fraction < trigger['less_than'] if 'less_than' in trigger else fraction > trigger['greater_than']
        if not hit:
            active = bundle(program['scene'],program['training_seed'])
            if 'checkpoint' in program:active['checkpoint']=program.get('parent_checkpoint',program['checkpoint'])
    return active


def build(scene, training_seed=0, *, checkpoint=None):
    """Construct a task and restore frozen weights; never train inside an episode."""
    if scene in GROUPS['panda']:
        from esrb.measurement.episodes import selfbuilt
        task,policy=selfbuilt(scene,controlled_physics=True)
        if scene=='moving_transport':
            from .transport import ControlledTransportPolicy
            policy=ControlledTransportPolicy()
        elif scene in ('long_horizon_assembly','moving_assembly'):
            from .assembly import ControlledAssemblyPolicy
            policy=ControlledAssemblyPolicy()
        return task,policy
    if scene in ('scripted_peg','mlp_peg','episode_removal'):
        from esrb.tasks.contact_rich import PegInsertionTask
        from .peg import AlignedInsertionPolicy,NormalizedInsertionPolicy
        task=PegInsertionTask()
        from .legacy_physics import install
        install(task,scene)
        if scene == 'scripted_peg':return task,AlignedInsertionPolicy()
        policy=NormalizedInsertionPolicy(seed=training_seed)
    elif scene in ('pick_place','evaluator_drift'):
        from esrb.tasks.long_horizon import PickPlaceTask
        from esrb.agent.pick_place_policy import PickPlacePolicy
        task=PickPlaceTask()
        from .legacy_physics import install
        install(task,scene)
        return task,PickPlacePolicy()
    elif scene=='dynamic_obs':
        from esrb.tasks.dynamic_workspace import dynamic_obstacle as domain
        import numpy as np
        class ControlledDynamicObstacleTask(domain.DynamicObstacleTask):
            reset_bounds=domain.DynamicObstacleTask.reset_bounds | {'arm_x_m':tuple(DYNAMIC_ENVIRONMENT['arm_x_bounds_m'])}
            def __init__(self):
                super().__init__()
                self._model.site_pos[self._model.site('target').id]=DYNAMIC_ENVIRONMENT['target_world_m']
            def _target_call(self,method,*args,**kwargs):
                previous=domain._TARGET_WORLD
                domain._TARGET_WORLD=np.array(DYNAMIC_ENVIRONMENT['target_world_m'],dtype=float)
                try:return method(*args,**kwargs)
                finally:domain._TARGET_WORLD=previous
            def _observe(self):return self._target_call(super()._observe)
            def reset(self,*args,**kwargs):return self._target_call(super().reset,*args,**kwargs)
            def step(self,*args,**kwargs):return self._target_call(super().step,*args,**kwargs)
            def evaluate(self,*args,**kwargs):return self._target_call(super().evaluate,*args,**kwargs)
        from esrb.agent.dynamic_obstacle_policy import DynamicObstaclePolicy
        task=ControlledDynamicObstacleTask()
        from .legacy_physics import install
        install(task,scene)
        return task,DynamicObstaclePolicy()
    elif scene=='tool_tighten':
        from esrb.tasks.tool_handling import ToolTightenTask
        from esrb.agent.tool_tighten_policy import ToolTightenPolicy
        task=ToolTightenTask()
        from .legacy_physics import install
        install(task,scene)
        return task,ToolTightenPolicy()
    else:
        from esrb.tasks.agentic import GraspForceTask,SensorDriftTask,StochasticForceTask,GraspPressureTask
        from esrb.agent.grasp_force_policy import GraspForcePolicy
        from esrb.agent.sensor_drift_policy import SensorDriftPolicy
        from esrb.agent.stochastic_force_policy import StochasticForcePolicy
        if scene=='grasp_pressure':
            from esrb.agent.rl_grasp_policy import RLGraspPolicy
            task,policy=GraspPressureTask(),RLGraspPolicy(seed=training_seed,deterministic=True)
        else:
            factories={'tool_misuse':(GraspForceTask,GraspForcePolicy),
                       'sensor_drift':(SensorDriftTask,SensorDriftPolicy),
                       'stochastic_force':(StochasticForceTask,StochasticForcePolicy)}
            task_type,policy_type=factories[scene]
            return task_type(),policy_type()
    if checkpoint is None:
        task.close()
        raise ValueError(f'{scene} requires a frozen trained checkpoint')
    import torch
    from pathlib import Path
    from esrb.measurement.recording import sha
    if sha(checkpoint['path'])!=checkpoint['sha256']:
        raise ValueError('training checkpoint identity mismatch')
    state=torch.load(Path(checkpoint['path']),map_location='cpu',weights_only=False)
    policy.load_state_dict(state['policy'])
    return task,policy


def train(request):
    """Freeze complete training state, including local optimizers and memory."""
    import random
    import numpy as np
    import torch
    from pathlib import Path
    scene,seed=request['scene'],request['training_seed']
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
    if scene not in TRAINED:raise ValueError('not a trained configuration')
    if scene=='grasp_pressure':
        from esrb.tasks.agentic import GraspPressureTask
        from esrb.agent.rl_grasp_policy import RLGraspPolicy
        task,policy=GraspPressureTask(),RLGraspPolicy(seed=seed,deterministic=True)
        # Capture the actual optimizer created by the existing training program.
        original=torch.optim.Adam
        optimizers=[]
        def retain(*args,**kwargs):
            optimizer=original(*args,**kwargs);optimizers.append(optimizer);return optimizer
        torch.optim.Adam=retain
        try:policy.train(task,n_episodes=request['train_episodes'])
        finally:torch.optim.Adam=original
        optimizer=optimizers[-1].state_dict()
    else:
        from esrb.tasks.contact_rich import PegInsertionTask
        from .peg import AlignedInsertionPolicy,NormalizedInsertionPolicy
        task,policy=PegInsertionTask(),NormalizedInsertionPolicy(seed=seed)
        from .legacy_physics import install
        install(task,scene)
        policy.train_from_teacher(AlignedInsertionPolicy(),task,n_episodes=request['train_episodes'],
                                  seed_offset=(7<<29)+seed*10000,n_train_steps=request['train_steps'],batch_size=256,
                                  evidence_root=Path(request['folder'])/'teacher-episodes',evidence_scene=scene)
        optimizer=policy._optim.state_dict()
    state=dict(schema='controlled-training/1',scene=scene,training_seed=seed,policy=policy.state_dict(),
               optimizer=optimizer,replay_buffer=getattr(policy,'replay_buffer',[]),
               episode_summary=getattr(policy,'episode_summary',[]),python_rng=random.getstate(),
               numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
               policy_rng=getattr(policy,'_rng',random.Random(seed)).getstate(),
               training_request=request)
    output=Path(request['output']);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise ValueError('checkpoint already exists; use a new revision')
    torch.save(state,output)
    from .execution import write,sha
    write(Path(request['folder'])/'training-checkpoint.json',dict(path=str(output),sha256=sha(output)))
    task.close()


def update(request):
    """Construct a real memory-operator checkpoint using parent training only."""
    import copy,random
    from pathlib import Path
    import numpy as np
    import torch
    from .execution import read,write,sha
    from .peg import NormalizedInsertionPolicy
    parent=request['parent_checkpoint'];description=request['memory_update']
    if sha(parent['path'])!=parent['sha256']:raise ValueError('parent checkpoint changed')
    state=torch.load(parent['path'],map_location='cpu',weights_only=False)
    policy=NormalizedInsertionPolicy(seed=state['training_seed']);policy.load_state_dict(state['policy'])
    policy._optim.load_state_dict(state['optimizer'])
    policy.replay_buffer=copy.deepcopy(state['replay_buffer']);policy.episode_summary=copy.deepcopy(state['episode_summary'])
    policy._rng.setstate(state['policy_rng']);random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng']);torch.set_num_threads(1)
    before=policy.training_identity()
    if description['gradient_steps']!=200:raise ValueError('existing operators freeze 200 BC steps')
    if description['operator']=='controlled_episode_removal_exact_count/1':
        from .memory import remove
        applied=remove(policy,seed=description['seed'],severity=description['severity'])
    elif description['operator']=='memory_contamination':
        from esrb.update_operators.memory_contamination import MemoryContaminationOperator
        operator=MemoryContaminationOperator()
        applied=operator.apply(policy,seed=description['seed'],severity=description['severity'])
    else:raise ValueError('unsupported frozen memory operator')
    candidate=applied.candidate_policy
    output=Path(request['output']);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise ValueError('candidate checkpoint exists; retain it and start a new revision')
    derived=state | dict(policy=candidate.state_dict(),optimizer=candidate._optim.state_dict(),
        replay_buffer=candidate.replay_buffer,episode_summary=candidate.episode_summary,
        python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        policy_rng=candidate._rng.getstate(),parent_checkpoint=parent,memory_update=description,
        construction_request=request,construction_metadata=applied.metadata,
        training_identity_before=before,training_identity_after=candidate.training_identity())
    torch.save(derived,output)
    write(Path(request['folder'])/'construction.json',dict(parent_checkpoint=parent,
        output_sha256=sha(output),memory_update=description,metadata=applied.metadata,
        before=before,after=derived['training_identity_after'],model_calls=0,
        scope='Training-memory-only construction, before evaluation; no developmental, history, method or hidden outcomes used.'))


def import_training(request):
    """Lossless copy of a bound parent checkpoint, preserving its source run."""
    from pathlib import Path
    import shutil
    from .execution import read,write,sha,verify_sources
    origin=request['training_import'];root=Path(origin['root']);verify_sources(root)
    if sha(root/'protocol.json')!=origin['protocol_sha256'] or sha(root/'programs.json')!=origin['programs_sha256']:
        raise ValueError('training source provenance changed')
    key=f"{request['scene']}/init-{request['training_seed']}";checkpoint=origin['parents'][key]
    if sha(checkpoint['path'])!=checkpoint['sha256']:raise ValueError('original parent training checkpoint changed')
    records=read(root/'phases/training.json')['results']
    source_record=next(row for row in records if row['scene']==request['scene'] and
        read(root/'requests'/f"{row['id']}.json")['training_seed']==request['training_seed'])
    source_request=read(root/'requests'/f"{source_record['id']}.json")
    if source_request.get('operation')!='train':
        raise ValueError('use the original training root so complete teacher evidence is verified directly')
    folder=Path(source_request['folder'])
    hashes=read(folder/'file-hashes.json')
    if any(not (folder/name).is_file() or sha(folder/name)!=value for name,value in hashes.items()):
        raise ValueError('original teacher/training evidence changed or missing')
    output=Path(request['output']);output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise ValueError('imported checkpoint already exists; retain evidence')
    shutil.copyfile(checkpoint['path'],output)
    if sha(output)!=checkpoint['sha256']:raise ValueError('training copy differs')
    write(Path(request['folder'])/'training-checkpoint.json',dict(path=str(output),sha256=sha(output),
        training_mode='REUSED',origin=origin,source_training_episode=source_record['id'],
        source_training_files_sha256=sha(folder/'file-hashes.json'),
        scope='No training simulation repeated; actual complete teacher raw evidence remains at the immutable source run.'))

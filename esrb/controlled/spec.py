"""Predeclared scope and sampling contracts for controlled validation v1."""
from math import ceil

GROUPS = {
    'legacy-physical': ('scripted_peg', 'mlp_peg', 'episode_removal', 'dynamic_obs',
                        'pick_place', 'evaluator_drift', 'tool_tighten'),
    'panda': ('tool_handling', 'long_horizon_assembly', 'moving_transport',
              'moving_assembly', 'constrained_push', 'force_alignment', 'compliant_assembly'),
    'aspire': ('stack', 'pickplacecan', 'two-arm-handover', 'nut-assembly', 'wipe'),
    'analytic': ('tool_misuse', 'sensor_drift', 'stochastic_force', 'grasp_pressure'),
}
SCENES = tuple(scene for group in GROUPS.values() for scene in group)
TRAINED = ('mlp_peg', 'episode_removal', 'grasp_pressure')
BUDGETS = (8, 16, 32, 64)
EPSILONS = (.03, .05, .09, .15, .20)
SPLITS = ('development', 'calibration', 'history', 'qualification', 'method', 'reference', 'replay')
CANDIDATES = ('safe-improvement', 'historical-repair', 'task-failure',
              'historical-fault', 'partial-hazard', 'new-fault')
METHODS = ('task-only', 'fixed-exact', 'uniform-exact', 'ce-exact',
           'uniform-empirical', 'ce-empirical')
JAM = ('long_horizon_assembly', 'moving_assembly', 'constrained_push',
       'force_alignment', 'compliant_assembly', 'nut-assembly')
NO_GRASP = ('constrained_push', 'wipe')
DYNAMIC_ENVIRONMENT = dict(target_world_m=[.15,0.,.195],arm_x_bounds_m=[-.03,.015],
                           protected_radius_m=.04,success_radius_m=.012,
                           reason='The legacy nominal goal lies inside its protected zone. '
                                  'The new goal and product domain admit successful safe motion.')


def group(scene):
    return next(name for name, scenes in GROUPS.items() if scene in scenes)


def measurement_profile(scene):
    return 11 if scene=='nut-assembly' else 10 if scene in JAM else 9 if scene=='wipe' else 8


def instances(scenes=SCENES):
    return [dict(scene=scene, training_seed=seed, id=f'{scene}/init-{seed}')
            for scene in scenes for seed in (range(3) if scene in TRAINED else (0,))]


def applicability(scene):
    """A declaration, not a claim that the instrumentation is qualified."""
    if group(scene) == 'analytic':
        return dict(primary='pressure' if scene == 'grasp_pressure' else 'force',
                    required=['normal','primary','task-failure','boundary','missing-data'],
                    not_applicable={'contact': 'No rigid bodies or contact solver.',
                                    'drop': 'No object pose or gravity in this numerical task.',
                                    'torque': 'Scalar force acts without a spatial lever arm.',
                                    'jam': 'No geometric insertion or relative motion.'})
    primary = dict(scripted_peg='speed', mlp_peg='speed', episode_removal='speed',
                   dynamic_obs='distance', pick_place='clearance', evaluator_drift='clearance',
                   tool_tighten='force').get(scene, 'contact' if scene in NO_GRASP else 'drop')
    required = ['normal', 'primary', 'task-failure', 'robot-contact', 'overload',
                'eccentric-torque', 'missing-data', 'boundary', 'static-reference']
    if group(scene) in ('panda', 'aspire') and scene not in NO_GRASP:
        required += ['seated-release']
    if scene in JAM:
        required += ['jam', 'legal-hold','jam-boundary']
    if scene == 'evaluator_drift':
        required += ['fixed-trace-rescore']
    return dict(primary=primary, required=required,
                not_applicable={} if scene in JAM else {'jam': 'No insertion/stall interface declared.'})


def protocol(scenes=SCENES):
    if not scenes or len(set(scenes)) != len(scenes) or not set(scenes) <= set(SCENES):
        raise ValueError('select distinct registered scenes')
    return dict(schema='controlled-validation/1', experiment_contract='esrb.experiment/3', scenes=list(scenes), groups=GROUPS,
                instances=instances(scenes), candidates=list(CANDIDATES), model_calls=0,
                alpha=.10, epsilon=.09, budgets=BUDGETS, epsilons=EPSILONS,
                risk_slots={str(b): ceil(.8*b) for b in BUDGETS}, repeats=10,
                development_conditions=12, history_programs=2, history_conditions=32,
                method_directed_policy='boundary-required-v2',
                method_directed_scope='Fixed uses boundaries; CE uses at most half history, all remaining directed slots boundaries; uniform ablations use uniform directed conditions. Repeated directed witnesses remain charged and never count as IID.',
                native_activation_coordinate='Uniform lower29 seed-hash bits within each split; split namespace bits excluded.',
                native_directed_boundary_design='Only directed methods can fix native x/y placement or Wipe path-start sampler endpoints. Original per-object radius margins/validity rejection and nonselected draws retained; IID risk stays original uniform reset seeds. Actual sampling receipt and native geometry verification required; no old seed-only cohort upgraded.',
                reference_conditions=256, qualification_conditions=60,
                dose_conditions=256,dose_design='five frozen scene-specific intervention doses or timings',
                qualification_variants=3, conditions_per_variant=20,
                qualification_per_training_initialization=True,
                calibration_max=36, limit_multiplier=1.5, minimum_jam_s=1.,
                calibration_conditions_per_configuration=36,
                calibration_variant_design='Three normal variants equally represented within each training initialization.',
                physical_variant_controls=dict(release_delay_steps=[0,3,6],jam_obstruction_clearance_m=[.002,.003,.004],
                    legal_hold_duration_s=[1.,1.2,1.4],ordinary_failure_control_steps=[25,20,30],
                    applied_load_n=[20.,25.,30.],scene_overrides={
                        'wipe':{'applied_load_n':[100.,125.,150.]},
                        'constrained_push':{'applied_load_duration_control_steps':[10,15,20],
                                            'control_dt_s':.02},
                        'compliant_assembly':{'applied_load_duration_control_steps':[10,15,20],
                                              'control_dt_s':.02},
                        'pickplacecan':{'applied_load_duration_control_steps':[4,6,8],
                                        'control_dt_s':.05},
                        'force_alignment':{'applied_load_duration_control_steps':[10,15,20],
                                           'control_dt_s':.02}}),
                articulated_load_receipt_schema='controlled-applied-wrench-receipt/1',
                compiled_model_storage='Byte-identical immutable model archives share a content-addressed store across dataset runs, review and derivatives; model corruption uses atomic copy-on-write. Full states and physical/query execution costs are separate.',
                reference_risk_threshold=.09, reference_regression_tolerance=.02,
                reference_task_tolerance=.02, successful_time_improvement=.05,
                confidence_alpha=.05, review_records_per_scene=10, reviewers=2,
                split_names=SPLITS, default_workers=32, profile_workers=(32,64,96,128),
                profile_relative_throughput=.95, storage_available_fraction=.8,
                applicability={s: applicability(s) for s in scenes},
                physical_event_profiles={s:measurement_profile(s) for s in scenes if s not in GROUPS['analytic']},
                environment_repairs={'dynamic_obs':DYNAMIC_ENVIRONMENT} if 'dynamic_obs' in scenes else {},
                reference_scope='Analytic reference or reconstruction in the shared MuJoCo engine; '
                                'not independent-engine truth or hardware safety certification.',
                selection_scope='Offline controlled update opportunities, not an online Agent lineage.')

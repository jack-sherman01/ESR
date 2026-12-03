"""Explicit integrator revision for new controlled native Nut capsules only."""
import mujoco


def apply(model,scene,program):
    request=program.get('native_physics')
    if request is None:return None
    expected=dict(schema='controlled-native-integrator/1',integrator='implicit',physics_dt_s=.002)
    if scene!='nut-assembly' or request!=expected or float(model.opt.timestep)!=.002:
        raise ValueError('unsupported controlled native physics revision')
    original=int(model.opt.integrator)
    model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICIT
    return dict(schema=request['schema'],original_integrator=original,
        actual_integrator=int(model.opt.integrator),physics_dt_s=float(model.opt.timestep),
        scope='Explicit new controlled integrator revision. Original2msstep/wrench/pulse/task/motorbounds/assets retained; all new calibration and holdouts required. No old recording relabeled.')

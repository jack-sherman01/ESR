"""Actual post-operation tool return, recorded after the native task completes.

Native stage events and task evaluation are preserved. This explicit extended
program also requires the return to finish; all return physics enters safety and
duration measurements. The native task is never stepped after termination.
"""
import numpy as np
import mujoco
from esrb.tasks.robots.panda import joint_target,yaw_rotation


def execute(task,recorder,actions,roles,release_delay_steps=0):
    model,data=task._model,task._data;body=int(task._tool)
    destination=np.asarray(roles['initial_positions'][str(body)],dtype=float)
    stages=('lift','transfer','orient','lower','release','retreat','verify')
    phase=0;ticks=0;stable=0;frozen_tcp=None
    lift=data.xpos[body].copy()+[0.,0.,.09]
    angle=float(task._initial_yaw);transport_angle=.7
    initial_count=len(actions);native_time=float(data.time)
    for _ in range(1400):
        stage=stages[phase];observation=task._observe();info=observation.info
        actual=data.xpos[body].copy();rotation=data.xmat[body].reshape(3,3)
        desired=lift.copy()
        if stage!='lift':desired[:2]=destination[:2]
        # Move into the compliant support contact instead of hovering 1 mm
        # above the reset pose. Opening still requires a measured support force.
        if stage in ('lower','release'):desired[2]=destination[2]-.001
        yaw=transport_angle if stage in ('lift','transfer') else angle
        if stage in ('release','retreat','verify'):
            if frozen_tcp is None:frozen_tcp=data.site_xpos[task._site].copy()
            target=frozen_tcp+[0.,0.,.09 if stage in ('retreat','verify') else 0.]
        else:target=data.site_xpos[task._site]+np.clip(desired-actual,-.01,.01)
        previous=np.asarray(info['target_grip_position'])
        target=previous+np.clip(target-previous,-.0015,.0015)
        previous_yaw=float(np.arctan2(info['target_grip_rotation'][1][0],info['target_grip_rotation'][0][0]))
        yaw=previous_yaw+np.clip(np.arctan2(np.sin(yaw-previous_yaw),np.cos(yaw-previous_yaw)),-.025,.025)
        action=joint_target(info,target,yaw_rotation(yaw),0. if stage in ('release','retreat','verify') else .023)
        step=len(actions);recorder.control=step;recorder.phase='return_'+stage
        actions.append(dict(step=step,time_s=float(data.time),phase=recorder.phase,action=action.tolist(),
            holding=False,intervention=False,stage_motion_hint=False,native_task_already_completed=True))
        task._apply_action(action)
        for _ in range(10):
            task._before_substep();mujoco.mj_step(model,data);mujoco.mj_forward(model,data)
        ticks+=1
        error=float(np.linalg.norm(data.xpos[body]-desired))
        aligned=float(np.trace(yaw_rotation(angle).T@data.xmat[body].reshape(3,3))-1.)/2>np.cos(.05)
        support=False
        if stage=='lower':
            for i,c in enumerate(data.contact):
                other=int(c.geom2) if int(c.geom1) in task._tool_geoms else int(c.geom1) if int(c.geom2) in task._tool_geoms else None
                if other in roles['ground_support_geoms'] and c.dist<=0:
                    wrench=np.zeros(6);mujoco.mj_contactForce(model,data,i,wrench)
                    support=support or wrench[0]>.05
        settled=error<.004 and (stage not in ('orient','lower') or aligned)
        if stage=='lower':settled=settled and support
        stable=stable+1 if settled else 0
        advance=stable>=8
        if stage=='lower':advance=stable>=8+release_delay_steps
        if stage=='release':advance=ticks>=45
        if stage=='retreat':advance=np.linalg.norm(data.site_xpos[task._site]-(frozen_tcp+[0.,0.,.09]))<.006 and ticks>=8
        if stage=='verify':
            if ticks>=25:
                return dict(completed=True,native_done_time_s=native_time,control_steps=len(actions)-initial_count,
                    final_position_m=data.xpos[body].tolist(),contract='Native operation followed by physical tool return and release.')
        elif advance:phase+=1;ticks=0;stable=0
        if ticks>=350:break
    return dict(completed=False,native_done_time_s=native_time,control_steps=len(actions)-initial_count,
        failure_reason='return_'+stages[phase]+'_timeout',final_position_m=data.xpos[body].tolist())

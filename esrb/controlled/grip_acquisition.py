"""Bound acquisition position references using actual fingers, without forces.

This opt-in native actuator wrapper ends at verified loaded-grip capture. It
never writes simulator state, changes gains, or compensates external loads.
"""
import numpy as np


def pad_centered_approach_target(tcp, tcp_rotation, pad_centers, grasp_point, approach_axis):
    """Place native pad centers at the grasp depth using unchanged geometry."""
    tcp=np.asarray(tcp,dtype=float);rotation=np.asarray(tcp_rotation,dtype=float)
    pads=np.asarray(pad_centers,dtype=float);point=np.asarray(grasp_point,dtype=float)
    axis=np.asarray(approach_axis,dtype=float)
    if any(x.shape!=(3,) for x in (tcp,point,axis)) or pads.shape!=(2,3) or rotation.shape!=(3,3):
        raise ValueError('Invalid native pad depth geometry shapes')
    if not all(np.isfinite(x).all() for x in (tcp,rotation,pads,point,axis)):
        raise ValueError('Non-finite native pad depth geometry')
    if np.max(abs(rotation.T@rotation-np.eye(3)))>1e-8 or abs(np.linalg.det(rotation)-1.)>1e-8:
        raise ValueError('Invalid native TCP rotation')
    length=float(np.linalg.norm(axis))
    if length<=1e-12:raise ValueError('Degenerate native approach axis')
    axis=axis/length
    local_depth=float((pads.mean(axis=0)-tcp)@rotation[:,2])
    target=point-local_depth*axis
    return target,dict(schema='native-pad-centered-grasp-depth/1',
        measured_tcp_world_m=tcp.tolist(),measured_tcp_rotation=rotation.tolist(),
        measured_pad_centers_world_m=pads.tolist(),grasp_point_world_m=point.tolist(),
        approach_axis_world=axis.tolist(),native_pad_midpoint_local_depth_m=local_depth,
        grasp_tcp_target_world_m=target.tolist(),
        scope='Native rigid pad/TCP geometry sets a Cartesian grasp depth only; original waypoint/collision/motor/grip/wait/load/physics contracts remain in force.')


def centered_acquisition_target(tcp, pad_centers, handle_position, handle_axis, target):
    """Center the handle along the actual jaw axis; preserve other pose goals.

    This changes a Cartesian command, never fingers, workpiece state or force.
    The caller retains its original Cartesian waypoint and actuator bounds.
    """
    tcp=np.asarray(tcp,dtype=float);pads=np.asarray(pad_centers,dtype=float)
    handle=np.asarray(handle_position,dtype=float);axis=np.asarray(handle_axis,dtype=float)
    goal=np.asarray(target,dtype=float)
    if any(x.shape!=(3,) for x in (tcp,handle,axis,goal)) or pads.shape!=(2,3):
        raise ValueError('Invalid native acquisition geometry shapes')
    if not all(np.isfinite(x).all() for x in (tcp,pads,handle,axis,goal)):
        raise ValueError('Non-finite native acquisition geometry')
    closure=pads[1]-pads[0];width=float(np.linalg.norm(closure));length=float(np.linalg.norm(axis))
    if min(width,length)<=1e-12:
        raise ValueError('Degenerate native acquisition geometry')
    closure/=width;axis=axis/length;mid=pads.mean(axis=0)
    closest=handle+axis*float((mid-handle)@axis)
    offset=float((closest-mid)@closure)
    correction=offset-float((goal-tcp)@closure)
    centered=goal+correction*closure
    return centered,dict(schema='native-measured-pad-centering/1',
        measured_tcp_world_m=tcp.tolist(),measured_pad_centers_world_m=pads.tolist(),
        measured_handle_position_world_m=handle.tolist(),measured_handle_axis_world=axis.tolist(),
        original_target_world_m=goal.tolist(),centered_target_world_m=centered.tolist(),
        closure_axis_world=closure.tolist(),handle_offset_m=offset,
        target_correction_m=correction,
        scope='Measured geometric Cartesian goal only; original waypoint/actuator bounds, grip confirmation, waits and external loads remain in force.')


def limit_acquisition_compression(robot,model,state,compression):
    if not np.isfinite(compression) or compression<=0:
        raise ValueError('Invalid acquisition compression')
    gripper=robot.gripper;original=gripper.format_action
    previous=np.array(gripper.current_action,copy=True)
    try:
        gripper.current_action=np.zeros_like(previous)
        direction=np.sign(np.asarray(original(np.ones(gripper.dof)),dtype=float))
    finally:
        gripper.current_action=previous.copy()
    ids=np.array([model.actuator(name).id for name in gripper.actuators],dtype=int)
    joints=model.actuator_trnid[ids,0];qids=model.jnt_qposadr[joints]
    bounds=model.actuator_ctrlrange[ids].copy();width=bounds[:,1]-bounds[:,0]
    if len(direction)!=len(ids) or np.any(direction==0) or np.any(width<=0):
        raise ValueError('Invalid native acquisition actuator registration')
    receipt=dict(schema='native-contact-acquisition-compression/1',compression_m=float(compression),
        actuator_names=list(gripper.actuators),closing_direction=direction.tolist(),
        native_control_ranges=bounds.tolist(),format_calls=0,maximum_proposed_compression_m=0.,
        maximum_commanded_compression_m=0.,released_on_open=False,
        scope='Actual finger-based acquisition position cap only. Native format rate/opening, gains/force limits unchanged. Fixed loaded-grip reference supersedes this wrapper after original confirmation; no load cancellation.')
    def format_action(action):
        command=np.asarray(original(action),dtype=float).copy()
        if not np.any(np.asarray(action)>0):
            gripper.format_action=original;receipt['released_on_open']=True
            return command
        actual=state.qpos[qids].copy()
        if not np.isfinite(actual).all() or not np.isfinite(command).all():
            raise ValueError('Non-finite native acquisition reference')
        target=bounds[:,0]+.5*(command+1.)*width
        receipt['maximum_proposed_compression_m']=max(receipt['maximum_proposed_compression_m'],float(np.max(direction*(target-actual))))
        bound=actual+compression*direction
        target=np.clip(np.where(direction>0,np.minimum(target,bound),np.maximum(target,bound)),bounds[:,0],bounds[:,1])
        command=2.*(target-bounds[:,0])/width-1.
        gripper.current_action=command.copy();receipt['format_calls']+=1
        receipt['maximum_commanded_compression_m']=max(receipt['maximum_commanded_compression_m'],float(np.max(direction*(target-actual))))
        return command
    gripper.format_action=format_action
    return receipt

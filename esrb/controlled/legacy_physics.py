"""Explicit controlled contact variant of the legacy 3-DOF gantry models.

Historical task XML and factories are untouched. The added fixed probe lies
outside the nominal corridor and provides a real forbidden-contact interface.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

END_BODY={'scripted_peg':'peg','mlp_peg':'peg','episode_removal':'peg',
          'dynamic_obs':'arm_z','pick_place':'ee_body','evaluator_drift':'ee_body','tool_tighten':'tool'}
PROBE={'scripted_peg':(.08,.06,.13),'mlp_peg':(.08,.06,.13),'episode_removal':(.08,.06,.13),
       'dynamic_obs':(.10,.10,.15),'pick_place':(.12,.06,.12),'evaluator_drift':(.12,.06,.12),
       'tool_tighten':(.08,.08,.13)}
ASSET={'scripted_peg':'contact_rich/assets/peg_insertion.xml','mlp_peg':'contact_rich/assets/peg_insertion.xml',
       'episode_removal':'contact_rich/assets/peg_insertion.xml','dynamic_obs':'dynamic_workspace/assets/dynamic_obstacle.xml',
       'pick_place':'long_horizon/assets/pick_place.xml','evaluator_drift':'long_horizon/assets/pick_place.xml',
       'tool_tighten':'tool_handling/assets/tool_tighten.xml'}


def declaration(scene):
    return dict(schema='controlled-gantry-contact/1',end_body=END_BODY[scene],
        probe_world_m=list(PROBE[scene]),probe_half_extents_m=[.005,.02,.02],
        enabled_end_effector_collision=True,
        scope='New controlled model variant; historical XML/defaults remain unchanged.')


def install(task,scene):
    import mujoco
    from esrb.runtime.paths import project_root
    if getattr(task,'_controlled_contact_variant',False):return
    old=task._model
    tree=ET.parse(project_root()/'esrb/tasks'/ASSET[scene]);world=tree.getroot().find('worldbody')
    for endpoint_xml in world.iter('body'):
        if endpoint_xml.get('name')==END_BODY[scene]:
            for geom in endpoint_xml.findall('geom'):
                if geom.get('name'):geom.set('contype','1');geom.set('conaffinity','1')
    body=ET.SubElement(world,'body',name='controlled_fixture',pos=' '.join(map(str,PROBE[scene])))
    ET.SubElement(body,'geom',name='controlled_contact_probe',type='box',size='.005 .02 .02',
        contype='1',conaffinity='1',condim='4',friction='.8 .005 .0001',solref='.004 1',rgba='.7 .2 .2 1')
    model=mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
    # Preserve already authorized model-local goal changes, including dynamic_obs.
    for i in range(old.nsite):
        name=old.site(i).name
        if name:
            j=model.site(name).id;model.site_pos[j]=old.site_pos[i];model.site_quat[j]=old.site_quat[i]
    for i in range(old.nbody):
        name=old.body(i).name
        if name:
            j=model.body(name).id;model.body_pos[j]=old.body_pos[i];model.body_quat[j]=old.body_quat[i]
    task._model=model;task._data=mujoco.MjData(model);task._controlled_contact_variant=True


def roles(task,scene):
    import mujoco
    model=task._model;data=task._data;body=model.body(END_BODY[scene]).id
    parts=[g for g in range(model.ngeom) if int(model.geom_bodyid[g])==body and (model.geom_contype[g] or model.geom_conaffinity[g])]
    fixtures=[g for g in range(model.ngeom) if g not in parts and (model.geom_contype[g] or model.geom_conaffinity[g])]
    allowed={'fixture'} if scene in ('scripted_peg','mlp_peg','episode_removal') else {'surface'} if scene=='tool_tighten' else set()
    forbidden=[sorted((p,g)) for p in parts for g in fixtures if (model.body(int(model.geom_bodyid[g])).name or '') not in allowed]
    sensors=[i for i in range(model.nsensor) if model.sensor_type[i]==mujoco.mjtSensor.mjSENS_FRAMEPOS and model.sensor_objtype[i]==mujoco.mjtObj.mjOBJ_SITE]
    if not sensors:raise ValueError('gantry TCP frame position site unavailable')
    site=int(model.sensor_objid[sensors[0]])
    return dict(scene=scene,objects=[body],part_geoms={str(body):parts},robot=[],pads=[],pad_groups=[],tool=[],
        fixtures=fixtures,ground_support_geoms=[model.geom('floor').id],tcp_sites=[site],
        initial_positions={str(body):data.xpos[body].tolist()},goals={},goal_bodies={},
        control_dt_s=.02,grasp_required=False,controlled_legacy_interfaces=True,
        forbidden_contact_pairs=forbidden,
        interface_counterparts=sorted({int(model.geom_bodyid[g]) for g in fixtures}),
        model_variant=declaration(scene))


def forcing(task,scene,program,activation):
    """Act through actual position actuators and external wrenches, never qpos."""
    body=task._model.body(END_BODY[scene]).id
    rest=task._data.xpos[body].copy()-task._data.qpos[:3]
    variant=program['variant']
    part=next(g for g in range(task._model.ngeom) if int(task._model.geom_bodyid[g])==body and (task._model.geom_contype[g] or task._model.geom_conaffinity[g]))
    geom_offset=task._data.geom_xpos[part]-task._data.xpos[body]
    probe=np.asarray(PROBE[scene]);target=probe-geom_offset+[-.010,(-.006,0.,.006)[variant],(0.,.004,-.004)[variant]]
    controls=target-rest
    case=program['case'];force=float(program.get('fixture_force_n',20.))
    def apply(model,data):
        if not activation['armed']:return
        data.ctrl[:3]=controls
        data.xfrc_applied[body]=0.
        if case=='overload':data.xfrc_applied[body,:3]=[force,0.,-force]
        elif case=='eccentric_torque':
            vector=np.array([0.,force,-force]);lever=np.array([.03,0.,0.])
            data.xfrc_applied[body]=np.r_[vector,np.cross(lever,vector)]
    return apply

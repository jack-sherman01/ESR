"""Explicit, normally parked obstruction for controlled jam experiments.

The compiled model is identical across parent and candidate programs. Moving a
declared mocap fixture changes the environment, never a workpiece state.
"""
from contextlib import contextmanager
import xml.etree.ElementTree as ET

SCENES=('long_horizon_assembly','moving_assembly','constrained_push','force_alignment','compliant_assembly')
NAME='controlled_jam_obstruction'
CAGE_INNER_HALF_WIDTH=.061
CAGE_WALL_HEIGHT=.040
CLAMP_OPEN_HALF_WIDTH=.053
CLAMP_CLOSED_HALF_WIDTH=.0505
CLAMP_CLOSING_SPEED=.010


def declaration(scene):
    return dict(schema='controlled-panda-obstruction/5' if scene=='moving_assembly' else 'controlled-panda-obstruction/3',body=NAME,parked_position_m=[-10.,-10.,-10.],
        lateral_connector_cage=scene in SCENES[:2],connector_cage_inner_half_width_m=(.053 if scene=='moving_assembly' else CAGE_INNER_HALF_WIDTH) if scene in SCENES[:2] else None,
        connector_cage_wall_height_m=CAGE_WALL_HEIGHT if scene in SCENES[:2] else None,
        connector_cage_geometry=('The 3-cell bottom tier has 51 mm half width (each cell is 2*UNIT); '+('2 mm lateral clearance' if scene=='moving_assembly' else '10 mm lateral clearance')+' and walls limited to the bottom tier.') if scene in SCENES[:2] else None,
        receiver_frame='base' if scene=='moving_assembly' else None,
        fixture_orientation='Actual connector rotation at activation, retained relative to receiver base.' if scene=='moving_assembly' else 'world',
        moving_clamp=dict(open_inner_half_width_m=CLAMP_OPEN_HALF_WIDTH,closed_inner_half_width_m=CLAMP_CLOSED_HALF_WIDTH,
            closing_speed_ms=CLAMP_CLOSING_SPEED,trigger='Actual connector-to-bottom-plate normal load above0.01N; four physical jaws move, no workpiece state edits.') if scene=='moving_assembly' else None,
        intervention='A physical obstruction is placed ahead of the part at insertion entry; assembly includes a passive locating cage. Moving assembly follows the actual receiver base frame. No part state is edited.') if scene in SCENES else None


def declared_obstruction(model,data,scene,physical,parameters):
    """Bind the declared fixture to its collector; never fall back silently."""
    if physical is None:return None
    if physical!=declaration(scene) or scene not in SCENES:
        raise ValueError('Frozen obstruction declaration does not match collector implementation')
    return Obstruction(model,data,scene,clearance=parameters.get('jam_clearance_m',.002),
        after_receiver_entry=parameters.get('jam_after_receiver_entry',False))


def receiver_entry(model,data,part,depth=.003):
    """Actual compliant-shaft overlap with the receiver's physical guide boxes."""
    import numpy as np
    shaft=model.geom('part_collision_0').id;guide=model.geom('guide_cap_-1').id
    if int(model.geom_bodyid[shaft])!=part:raise ValueError('wrong shaft body for receiver-entry fixture')
    radius=lambda g:float(abs(data.geom_xmat[g].reshape(3,3)[0])@model.geom_size[g])
    front=float(data.geom_xpos[shaft,0])+radius(shaft)
    entry=float(data.geom_xpos[guide,0])-radius(guide)
    center=data.geom_xpos[shaft];receiver=data.geom_xpos[guide]
    return bool(front>=entry+depth and abs(center[1]-receiver[1])<.015 and abs(center[2]-.075)<.025)


@contextmanager
def model_variant(scene):
    if scene not in SCENES:
        yield
        return
    from esrb.tasks.production import workcell as production
    from esrb.tasks.contact_workcells import workcell as contact
    module=production if scene in SCENES[:2] else contact
    original=module.make_scene
    def make(*args,**kwargs):
        result=original(*args,**kwargs)
        xml=result[0] if isinstance(result,tuple) else result
        root=ET.fromstring(xml)
        body=ET.SubElement(root.find('worldbody'),'body',name=NAME,mocap='true',pos='-10 -10 -10')
        sizes=('.12 .12 .004' if scene in SCENES[:2] else
               '.12 .004 .10' if scene=='force_alignment' else '.004 .12 .10')
        ET.SubElement(body,'geom',name=NAME+'_collision',type='box',size=sizes,
            friction='1 .01 .001',rgba='.8 .2 .1 1',contype='1',conaffinity='1')
        if scene in SCENES[:2]:
            # A passive locating cage also constrains lateral connector motion.
            # A flat plate alone permitted continuous skating/rotation, which
            # is not a three-dimensional insertion stall under the frozen rule.
            cage_width=.053 if scene=='moving_assembly' else CAGE_INNER_HALF_WIDTH
            for axis in (0,1):
                for sign in (-1,1):
                    # The occupied-cell coordinates use a full width of
                    # 2*UNIT. The old 26.5 mm opening intersected the 51 mm
                    # bottom-tier half width immediately on activation.
                    # Short walls surround the bottom tier, below the grasp.
                    position=[0.,0.,CAGE_WALL_HEIGHT/2];position[axis]=sign*(cage_width+.004)
                    half=[cage_width+.008,cage_width+.008,CAGE_WALL_HEIGHT/2];half[axis]=.004
                    parent=body
                    if scene=='moving_assembly':
                        parent=ET.SubElement(root.find('worldbody'),'body',name=f'{NAME}_jaw_{axis}_{sign}',mocap='true',pos='-10 -10 -10')
                    ET.SubElement(parent,'geom',name=f'{NAME}_wall_{axis}_{sign}',type='box',
                        pos='0 0 0' if scene=='moving_assembly' else ' '.join(map(str,position)),size=' '.join(map(str,half)),
                        friction='1 .01 .001',rgba='.8 .2 .1 1',contype='1',conaffinity='1')
        xml=ET.tostring(root,encoding='unicode')
        return (xml,*result[1:]) if isinstance(result,tuple) else xml
    module.make_scene=make
    try:yield
    finally:module.make_scene=original


class Obstruction:
    def __init__(self,model,data,scene,clearance=.002,after_receiver_entry=False):
        import numpy as np
        self.np=np;self.model=model;self.data=data;self.scene=scene
        self.body=model.body(NAME).id;self.mocap=int(model.body_mocapid[self.body]);self.anchor=None;self.reference=None
        self.after_receiver_entry=after_receiver_entry
        self.clearance=clearance;self.orientation=None
        self.jaws=[];self.opening=CLAMP_OPEN_HALF_WIDTH;self.clamp_started_s=None;self.clamp_frames=0
        if scene=='moving_assembly':
            for axis in (0,1):
                for sign in (-1,1):
                    body=model.body(f'{NAME}_jaw_{axis}_{sign}').id
                    self.jaws.append((axis,sign,int(model.body_mocapid[body])))
        self.axis=np.array([0.,0.,-1.]) if scene in SCENES[:2] else np.array([0.,1.,0.]) if scene=='force_alignment' else np.array([1.,0.,0.])

    def advance(self,part,stage):
        np=self.np;m=self.model;d=self.data
        active=stage.split(':')[-1] in ('lower',) if self.scene in SCENES[:2] else stage.split(':')[-1] in ('insert','push')
        # The base is already supported on its destination before lowering. Its
        # support does not represent an insertion jam; obstruct the connector.
        if self.scene in SCENES[:2] and m.body(part).name!='connector':return False
        if not active:return False
        if self.after_receiver_entry and self.anchor is None and not receiver_entry(m,d,part,depth=.02):return False
        if self.anchor is None:
            if self.scene=='moving_assembly':self.axis=-d.xmat[part].reshape(3,3)[:,2].copy()
            axis_index=int(np.argmax(abs(self.axis)))
            bounds=[]
            for g in range(m.ngeom):
                if m.geom_bodyid[g]!=part or not (m.geom_contype[g] or m.geom_conaffinity[g]):continue
                radius=float(np.dot(abs(d.geom_xmat[g].reshape(3,3).T@self.axis),m.geom_size[g]))
                bounds.append(float(np.dot(d.geom_xpos[g]-d.xpos[part],self.axis))+radius)
            if not bounds:raise ValueError('part collision extent unavailable for physical obstruction')
            self.anchor=d.xpos[part]+self.axis*(max(bounds)+.004+self.clearance)
            if self.scene=='moving_assembly':
                self.reference=m.body('base').id
                self.anchor=d.xmat[self.reference].reshape(3,3).T@(self.anchor-d.xpos[self.reference])
                self.orientation=d.xmat[self.reference].reshape(3,3).T@d.xmat[part].reshape(3,3)
                self.axis=d.xmat[self.reference].reshape(3,3).T@self.axis
        d.mocap_pos[self.mocap]=self.anchor if self.reference is None else d.xpos[self.reference]+d.xmat[self.reference].reshape(3,3)@self.anchor
        if self.reference is not None:
            import mujoco
            rotation=d.xmat[self.reference].reshape(3,3)@self.orientation
            mujoco.mju_mat2Quat(d.mocap_quat[self.mocap],np.ascontiguousarray(rotation).ravel())
            plate=m.geom(NAME+'_collision').id
            for ci,contact in enumerate(d.contact):
                other=(contact.geom2 if contact.geom1==plate else contact.geom1 if contact.geom2==plate else None)
                if other is not None and m.geom_bodyid[other]==part and contact.dist<=0:
                    wrench=np.zeros(6);mujoco.mj_contactForce(m,d,ci,wrench)
                    if wrench[0]>.01 and self.clamp_started_s is None:self.clamp_started_s=float(d.time)
            if self.clamp_started_s is not None:
                self.opening=max(CLAMP_CLOSED_HALF_WIDTH,self.opening-CLAMP_CLOSING_SPEED*m.opt.timestep);self.clamp_frames+=1
            for axis,sign,mocap in self.jaws:
                offset=np.array([0.,0.,CAGE_WALL_HEIGHT/2]);offset[axis]=sign*(self.opening+.004)
                d.mocap_pos[mocap]=d.mocap_pos[self.mocap]+rotation@offset
                d.mocap_quat[mocap]=d.mocap_quat[self.mocap]
        return True

    def receipt(self):
        return dict(schema='controlled-moving-contact-clamp/1',started_time_s=self.clamp_started_s,
            closing_physics_steps=self.clamp_frames,final_inner_half_width_m=self.opening,
            receiver_relative_plate_anchor_m=self.anchor.tolist() if self.anchor is not None else None,
            receiver_relative_orientation=self.orientation.tolist() if self.orientation is not None else None,
            scope='Four bounded physical mocap jaws, closing only after actual bottom contact. No added generalized/workpiece forces, workpiece state or solver/step/measurement changes.') if self.jaws else None

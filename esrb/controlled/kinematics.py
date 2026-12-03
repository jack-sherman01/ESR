"""Bounded private-state IK and geometry for explicitly selected controllers.

Planning never writes live simulator state. Physical controllers must follow
references through native actuators and record the resulting motion separately.
"""
import copy
import re
import numpy as np
import mujoco


def posture(model,scratch,state,joints,site,target,rotation,iterations=80,initial_reference=None,margin=.05,linear_tolerance=.001,angular_tolerance=.01):
    if not 0<linear_tolerance<=.001 or not 0<angular_tolerance<=.01:
        raise ValueError('Posture precision may only tighten the original stopping tolerances')
    joints=np.asarray(joints,dtype=int);qids=model.jnt_qposadr[joints];vids=model.jnt_dofadr[joints]
    bounds=model.jnt_range[joints];scratch.qpos[:]=state.qpos
    if initial_reference is not None:scratch.qpos[qids]=np.clip(initial_reference,bounds[:,0]+margin,bounds[:,1]-margin)
    scratch.qpos[qids]=np.clip(scratch.qpos[qids],bounds[:,0]+margin,bounds[:,1]-margin)
    scratch.mocap_pos[:]=state.mocap_pos;scratch.mocap_quat[:]=state.mocap_quat
    jp=np.zeros((3,model.nv));jr=jp.copy();quat=np.empty(4)
    best=None;best_error=float('inf')
    for _ in range(iterations):
        mujoco.mj_kinematics(model,scratch);mujoco.mj_comPos(model,scratch)
        mujoco.mju_mat2Quat(quat,np.asarray(rotation@scratch.site_xmat[site].reshape(3,3).T).ravel())
        if quat[0]<0:quat*=-1.
        norm=float(np.linalg.norm(quat[1:]));angular=np.zeros(3) if norm<1e-12 else 2.*np.arctan2(norm,quat[0])*quat[1:]/norm
        linear=np.asarray(target)-scratch.site_xpos[site]
        error=np.r_[linear,.25*angular];magnitude=float(error@error)
        if magnitude<best_error:best=scratch.qpos[qids].copy();best_error=magnitude
        if np.linalg.norm(linear)<linear_tolerance and np.linalg.norm(angular)<angular_tolerance:break
        mujoco.mj_jacSite(model,scratch,jp,jr,site)
        jac=np.vstack((jp[:,vids],.25*jr[:,vids]));inverse=jac.T@np.linalg.solve(jac@jac.T+.0001*np.eye(6),np.eye(6))
        q=scratch.qpos[qids]
        inward=np.maximum(0.,.5-(q-bounds[:,0]))-np.maximum(0.,.5-(bounds[:,1]-q))
        delta=inverse@error+(np.eye(len(joints))-inverse@jac)@(.12*inward)
        scratch.qpos[qids]=np.clip(q+np.clip(delta,-.08,.08),bounds[:,0]+margin,bounds[:,1]-margin)
    return best,float(np.sqrt(best_error))


def axis_spin(axis,angle):
    axis=np.array(axis,dtype=float,copy=True);axis/=np.linalg.norm(axis);x,y,z=axis
    skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    return np.eye(3)*np.cos(angle)+(1.-np.cos(angle))*np.outer(axis,axis)+np.sin(angle)*skew


def joint_line_waypoint(current,goal,maximum_step):
    """Use a common fraction so bounded commands stay on the checked joint line."""
    current=np.asarray(current,dtype=float);goal=np.asarray(goal,dtype=float)
    if current.shape!=goal.shape or not np.isfinite(current).all() or not np.isfinite(goal).all() or not np.isfinite(maximum_step) or maximum_step<=0.:
        raise ValueError('Invalid joint-line waypoint')
    delta=goal-current;largest=float(np.max(abs(delta)))
    return current+delta*min(1.,maximum_step/largest) if largest else current.copy()


def held_plane_waypoint(model,scratch,state,joints,site,current,goal,maximum_step,minimum_z,margin=.15):
    """Propose a scratch-only segment when a straight line dips below a held plane.

    A caller must still check the original collision margins and execute through
    native actuators. Sampled FK is geometric planning, not physical safety.
    """
    joints=np.asarray(joints,dtype=int);qi=model.jnt_qposadr[joints];vi=model.jnt_dofadr[joints]
    current=np.asarray(current,dtype=float);goal=np.asarray(goal,dtype=float)
    proposed=joint_line_waypoint(current,goal,maximum_step)
    lower=np.maximum(current-maximum_step,model.jnt_range[joints,0]+margin)
    upper=np.minimum(current+maximum_step,model.jnt_range[joints,1]-margin)
    if not np.isfinite(minimum_z) or np.any(current<lower) or np.any(current>upper):
        raise ValueError('Invalid held-plane start')
    scratch.qpos[:]=state.qpos;scratch.mocap_pos[:]=state.mocap_pos;scratch.mocap_quat[:]=state.mocap_quat
    fractions=(.125,.25,.375,.5,.625,.75,.875,1.)
    jp=np.zeros((3,model.nv));jr=jp.copy();corrections=[]
    scratch.qpos[qi]=current;mujoco.mj_kinematics(model,scratch);mujoco.mj_comPos(model,scratch)
    mujoco.mj_jacSite(model,scratch,jp,jr,site);initial_gradient=jp[2,vi].copy()
    for iteration in range(20):
        direction=float(initial_gradient@(proposed-current))
        if direction<0.:
            norm=float(initial_gradient@initial_gradient)
            if norm<1e-18:break
            proposed=np.clip(proposed+(1e-9-direction)*initial_gradient/norm,lower,upper)
            corrections.append(dict(iteration=iteration,fraction=0.,deficit_m=float(1e-9-direction)))
            continue
        heights=[]
        for fraction in fractions:
            scratch.qpos[qi]=current+fraction*(proposed-current)
            mujoco.mj_kinematics(model,scratch)
            heights.append(float(scratch.site_xpos[site,2]))
        worst=int(np.argmin(heights));fraction=fractions[worst]
        if heights[worst]>=minimum_z+1e-9:
            progressed=np.linalg.norm(proposed-goal)<np.linalg.norm(current-goal)-1e-12
            return (proposed.copy() if progressed else current.copy()),dict(
                status='PROPOSED_GEOMETRY_ONLY' if progressed else 'BLOCKED',
                minimum_z_m=float(minimum_z),fractions=list(fractions),sample_heights_m=heights,
                initial_vertical_direction_m=direction,corrections=corrections,maximum_joint_step_rad=float(maximum_step))
        scratch.qpos[qi]=current+fraction*(proposed-current)
        mujoco.mj_kinematics(model,scratch);mujoco.mj_comPos(model,scratch)
        mujoco.mj_jacSite(model,scratch,jp,jr,site)
        gradient=fraction*jp[2,vi];norm=float(gradient@gradient)
        if norm<1e-18:break
        deficit=minimum_z+1e-9-heights[worst]
        proposed=np.clip(proposed+deficit*gradient/norm,lower,upper)
        corrections.append(dict(iteration=iteration,fraction=fraction,deficit_m=float(deficit)))
    return current.copy(),dict(status='BLOCKED',minimum_z_m=float(minimum_z),
        fractions=list(fractions),corrections=corrections,
        maximum_joint_step_rad=float(maximum_step))


def posture_waypoint(model,scratch,state,joints,site,reference,step=.03,previous_reference=None,tracking_tolerance=.04,pose_tracking_tolerance=None,common_progress=False):
    """Scratch FK of a bounded joint waypoint for real native OSC commands."""
    joints=np.asarray(joints,dtype=int);qids=model.jnt_qposadr[joints]
    actual=state.qpos[qids];reference=np.asarray(reference,dtype=float)
    if step<=0 or reference.shape!=actual.shape:raise ValueError('invalid bounded posture waypoint')
    advance=lambda start:joint_line_waypoint(start,reference,step) if common_progress else start+np.clip(reference-start,-step,step)
    if previous_reference is None:target=advance(actual)
    else:
        previous=np.asarray(previous_reference,dtype=float)
        if previous.shape!=actual.shape or tracking_tolerance<=0:raise ValueError('invalid retained posture waypoint')
        # Advance a retained command only once the actual closed-loop arm has
        # followed it. Rebuilding a tiny FK target from the moving actual pose
        # can chase load/integral error away from the original path indefinitely.
        followed=np.max(np.abs(previous-actual))<tracking_tolerance
        if not followed and pose_tracking_tolerance is not None:
            scratch.qpos[:]=state.qpos;scratch.qpos[qids]=previous
            scratch.mocap_pos[:]=state.mocap_pos;scratch.mocap_quat[:]=state.mocap_quat
            mujoco.mj_kinematics(model,scratch)
            linear=np.linalg.norm(scratch.site_xpos[site]-state.site_xpos[site])
            relative=scratch.site_xmat[site].reshape(3,3).T@state.site_xmat[site].reshape(3,3)
            followed=linear<pose_tracking_tolerance and (np.trace(relative)-1)/2>np.cos(.025)
        target=(advance(previous) if followed else previous.copy())
    scratch.qpos[:]=state.qpos;scratch.qpos[qids]=target
    scratch.mocap_pos[:]=state.mocap_pos;scratch.mocap_quat[:]=state.mocap_quat
    mujoco.mj_kinematics(model,scratch);mujoco.mj_comPos(model,scratch)
    return scratch.site_xpos[site].copy(),scratch.site_xmat[site].reshape(3,3).copy(),target.copy()


def carried_transfer_plan(model,state,joints,site,body,reference,*,margin=.15,clearance=.005,environment_clearance=.01,joint_step=.02):
    """Check a loaded joint route, trying raised private waypoints if blocked.

    This creates actuator references only. Native motion and measurement remain
    separate; no private FK payload pose is ever written to the live state.
    """
    joints=np.asarray(joints,dtype=int);qids=model.jnt_qposadr[joints]
    reference=np.asarray(reference,dtype=float);actual=state.qpos[qids]
    bounds=model.jnt_range[joints]
    if (reference.shape!=actual.shape or not np.isfinite(reference).all()
            or np.any(reference<bounds[:,0]+margin) or np.any(reference>bounds[:,1]-margin)):
        raise ValueError('Invalid carried transfer reference')
    def route(references):
        current=state;paths=[]
        for goal in references:
            checker=CarriedPathChecker(model,current,joints,site,body,clearance=clearance,
                environment_clearance=environment_clearance,joint_step=joint_step,
                allow_buffer_escape=True,check_self=True)
            paths.append(checker.evaluate(goal))
            if paths[-1]['status']!='PASS':break
            current=checker.data
        return dict(status='PASS' if len(paths)==len(references) and all(p['status']=='PASS' for p in paths) else 'FAIL',
            references_rad=[np.asarray(q).tolist() for q in references],paths=paths,
            reference_travel_rad=sum(float(np.linalg.norm(np.asarray(q)-(actual if i==0 else references[i-1]))) for i,q in enumerate(references)))
    direct=route([reference]);options=[direct]
    if direct['status']!='PASS':
        scratch=mujoco.MjData(model);rotation=state.site_xmat[site].reshape(3,3).copy()
        scratch.qpos[:]=state.qpos;scratch.qpos[qids]=reference;mujoco.mj_kinematics(model,scratch)
        goal_position=scratch.site_xpos[site].copy()
        for height in (.10,.20):
            for fraction in (0.,.5):
                position=state.site_xpos[site].copy()
                position[:2]+=fraction*(goal_position[:2]-position[:2]);position[2]+=height
                middle,error=posture(model,scratch,state,joints,site,position,rotation,
                    iterations=480,margin=margin)
                if error>=.002:
                    options.append(dict(status='FAIL',reason='No precise raised waypoint.',ik_error=error));continue
                candidate=route([middle,reference]);candidate.update(raised_waypoint_m=position.tolist(),ik_error=error)
                options.append(candidate)
    usable=[candidate for candidate in options if candidate['status']=='PASS']
    if not usable:
        # Fixed low-discrepancy joint configurations are private geometry starts,
        # unrelated to experimental reset seeds or any rollout outcome.
        from scipy.stats import qmc
        base=CarriedPathChecker(model,state,joints,site,body,clearance=clearance,
            environment_clearance=environment_clearance,joint_step=joint_step,
            allow_buffer_escape=True,check_self=True)
        def state_at(q):
            private=mujoco.MjData(model);private.qpos[:]=state.qpos;private.qpos[qids]=q
            private.mocap_pos[:]=state.mocap_pos;private.mocap_quat[:]=state.mocap_quat
            mujoco.mj_kinematics(model,private);rotation=private.site_xmat[site].reshape(3,3)
            private.qpos[base.free:base.free+3]=private.site_xpos[site]+rotation@base.relative_position
            quaternion=np.empty(4);mujoco.mju_mat2Quat(quaternion,np.ascontiguousarray(rotation@base.relative_rotation).ravel())
            private.qpos[base.free+3:base.free+7]=quaternion;mujoco.mj_kinematics(model,private)
            return private
        def edge(start,end):
            return CarriedPathChecker(model,state_at(start),joints,site,body,clearance=clearance,
                environment_clearance=environment_clearance,joint_step=joint_step,
                allow_buffer_escape=True,check_self=True).evaluate(end)['status']=='PASS'
        trees=[[(actual.copy(),None)],[(reference.copy(),None)]];joined=None;tested=0
        grid=qmc.Sobol(len(joints),scramble=False).random_base2(6)
        for index,unit in enumerate(grid):
            side=index%2;tree=trees[side];other=trees[1-side]
            lower=np.maximum(bounds[:,0]+margin,np.minimum(actual,reference)-.6) if index<32 else bounds[:,0]+margin
            upper=np.minimum(bounds[:,1]-margin,np.maximum(actual,reference)+.6) if index<32 else bounds[:,1]-margin
            sample=lower+unit*(upper-lower)
            nearest=min(range(len(tree)),key=lambda i:float(np.linalg.norm(tree[i][0]-sample)))
            start=tree[nearest][0];delta=sample-start;length=float(np.linalg.norm(delta))
            if length<1e-12:continue
            following=start+delta*min(1.,.4/length);tested+=1
            if not edge(start,following):continue
            tree.append((following,nearest));node=len(tree)-1
            neighbor=min(range(len(other)),key=lambda i:float(np.linalg.norm(other[i][0]-following)))
            if edge(following,other[neighbor][0]):joined=(node,neighbor) if side==0 else (neighbor,node);break
        if joined is not None:
            chains=[]
            for tree,node in zip(trees,joined):
                chain=[]
                while node is not None:chain.append(tree[node][0]);node=tree[node][1]
                chains.append(chain[::-1])
            combined=chains[0]+chains[1][::-1];compressed=[combined[0]];at=0
            while at+1<len(combined):
                following=next(i for i in range(len(combined)-1,at,-1) if edge(combined[at],combined[i]))
                compressed.append(combined[following]);at=following
            candidate=route(compressed[1:]);candidate.update(geometry_search='fixed-Sobol64-bidirectional',geometry_nodes_tested=tested)
            options.append(candidate)
            if candidate['status']=='PASS':usable.append(candidate)
        else:options.append(dict(status='FAIL',reason='Fixed private geometry search exhausted.',geometry_nodes_tested=tested))
    return dict(controller_path_available=bool(usable),start_reference_rad=actual.tolist(),selected=min(usable,key=lambda x:x['reference_travel_rad']) if usable else None,
        alternatives=options,scope='Discrete private carried geometry only; actual native commands, contacts and task/release require independent raw audits.')


class CarriedPathChecker:
    """Discrete geometric controller planning in a private model/state copy.

    Native collision masks stay active. A margin applies only to this geometric
    model; no dynamics, task/risk outcomes or live-model changes are performed.
    Actual executed motion still requires independent measurement qualification.
    """
    def __init__(self,model,state,joints,site,body,clearance=.005,joint_step=.02,environment_clearance=None,allow_buffer_escape=False,carry=True,check_self=False,depart_support_geoms=(),depart_fixture_geoms=()):
        if clearance<0 or joint_step<=0:raise ValueError('invalid path geometry resolution')
        self.model=copy.copy(model);self.data=mujoco.MjData(self.model)
        self.initial=np.array(state.qpos,copy=True);self.site=site;self.body=body
        self.qids=model.jnt_qposadr[np.asarray(joints,dtype=int)];self.start=self.initial[self.qids].copy()
        self.clearance=clearance;self.joint_step=joint_step
        self.environment_clearance=max(clearance,clearance if environment_clearance is None else environment_clearance)
        self.allow_buffer_escape=allow_buffer_escape;self.carry=carry
        self.check_self=bool(check_self);self.depart_support={}
        self.data.mocap_pos[:]=state.mocap_pos;self.data.mocap_quat[:]=state.mocap_quat
        rotation=state.site_xmat[site].reshape(3,3)
        self.relative_position=rotation.T@(state.xpos[body]-state.site_xpos[site])
        self.relative_rotation=rotation.T@state.xmat[body].reshape(3,3)
        joint=int(model.body_jntadr[body])
        if joint<0 or model.jnt_type[joint]!=mujoco.mjtJoint.mjJNT_FREE:raise ValueError('carried body must have its own free joint')
        self.free=int(model.jnt_qposadr[joint]);self.objects=set();self.arms={};self.fingers=set();self.moving=set()
        moving_bodies=set(int(model.jnt_bodyid[j]) for j in joints)
        for geom in range(model.ngeom):
            ancestor=int(model.geom_bodyid[geom])
            while ancestor and ancestor!=body:ancestor=int(model.body_parentid[ancestor])
            if ancestor==body:self.objects.add(geom)
            ancestor=int(model.geom_bodyid[geom])
            while ancestor and ancestor not in moving_bodies:ancestor=int(model.body_parentid[ancestor])
            if ancestor in moving_bodies:self.moving.add(geom)
            name=model.geom(geom).name or '';arm=re.match(r'^(?:robot|gripper)(\d+)_',name)
            if arm:self.arms[geom]=int(arm.group(1))
            if arm and ('finger' in name or 'pad' in name):self.fingers.add(geom)
        self.controlled=(self.objects if carry else set())|self.moving
        self.adjacent=set()
        for a in self.arms:
            for b in self.arms:
                if a>=b or self.arms[a]!=self.arms[b]:continue
                ba=int(model.body_weldid[model.geom_bodyid[a]]);bb=int(model.body_weldid[model.geom_bodyid[b]])
                pa=int(model.body_weldid[model.body_parentid[ba]]);pb=int(model.body_weldid[model.body_parentid[bb]])
                if ba==bb or ba==pb or bb==pa:self.adjacent.add((a,b))
        fixtures=set(int(g) for g in depart_fixture_geoms)
        if any(not 0<=g<model.ngeom or g in self.arms or model.body_weldid[model.geom_bodyid[g]]!=0 for g in fixtures):
            raise ValueError('Departure fixtures must be registered static non-arm geometry')
        support=set(int(g) for g in depart_support_geoms)|fixtures
        if support and not carry:raise ValueError('Support departure requires a carried payload')
        for contact in state.contact:
            a,b=int(contact.geom1),int(contact.geom2)
            if ((a in self.objects and b in support) or (b in self.objects and a in support)) and -.001<=contact.dist<=0.:
                pair=tuple(sorted((a,b)))
                self.depart_support[pair]=min(self.depart_support.get(pair,0.),float(contact.dist))
        for geom in self.controlled:self.model.geom_margin[geom]+=self.environment_clearance

    def evaluate(self,reference):
        reference=np.asarray(reference,dtype=float)
        if reference.shape!=self.start.shape:raise ValueError('path target shape mismatch')
        samples=max(2,int(np.ceil(np.max(abs(reference-self.start))/self.joint_step))+1)
        m,d=self.model,self.data;quat=np.empty(4);minimum=None;escaping={};initial_escape={}
        for index in range(samples):
            fraction=index/(samples-1);d.qpos[:]=self.initial;d.qpos[self.qids]=self.start+fraction*(reference-self.start)
            mujoco.mj_kinematics(m,d);rotation=d.site_xmat[self.site].reshape(3,3)
            if self.carry:
                d.qpos[self.free:self.free+3]=d.site_xpos[self.site]+rotation@self.relative_position
                mujoco.mju_mat2Quat(quat,np.ascontiguousarray(rotation@self.relative_rotation).ravel())
                d.qpos[self.free+3:self.free+7]=quat
            mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d);mujoco.mj_collision(m,d)
            previous_escaping=escaping;escaping={}
            for contact in d.contact:
                a,b=int(contact.geom1),int(contact.geom2);arm_a,arm_b=self.arms.get(a),self.arms.get(b)
                if a not in self.controlled and b not in self.controlled:continue
                object_a,object_b=a in self.objects,b in self.objects
                if (object_a and b in self.fingers) or (object_b and a in self.fingers):continue
                if self.check_self and arm_a is not None and arm_a==arm_b and tuple(sorted((a,b))) in self.adjacent:continue
                forbidden=(arm_a is not None and arm_b is not None and
                    (arm_a!=arm_b or self.check_self and not (a in self.fingers and b in self.fingers)) or
                    (arm_a is not None)!=(arm_b is not None) or
                    object_a!=object_b and arm_a is None and arm_b is None)
                if not forbidden:continue
                distance=float(contact.dist);minimum=distance if minimum is None else min(minimum,distance)
                environment=((arm_a is not None and arm_b is None and not object_b) or
                    (arm_b is not None and arm_a is None and not object_a) or
                    object_a!=object_b and arm_a is None and arm_b is None)
                required=self.environment_clearance if environment else self.clearance
                if distance<=required:
                    pair=tuple(sorted((a,b)))
                    # Departure from an already measured legal payload support
                    # is a planning operation, never permission for robot/table
                    # contact. Preserve its original penetration, require
                    # nondecreasing clearance and fully leave this buffer.
                    if pair in self.depart_support and (index==0 or pair in previous_escaping):
                        previous=previous_escaping.get(pair,self.depart_support[pair])
                        if distance>=previous-1e-6:
                            escaping[pair]=min(escaping.get(pair,distance),distance)
                            if index==0:initial_escape[pair]=self.depart_support[pair]
                            continue
                    # This optional planner buffer is larger than physical
                    # contact. A nonpenetrating actual start may leave it only
                    # with nondecreasing clearance, and must fully leave before
                    # the path ends. Contact/penetration is never permitted.
                    if self.allow_buffer_escape and distance>0. and (index==0 or pair in previous_escaping):
                        previous=previous_escaping.get(pair,distance)
                        if distance>=previous-1e-9:
                            escaping[pair]=min(escaping.get(pair,distance),distance)
                            if index==0:initial_escape[pair]=min(initial_escape.get(pair,distance),distance)
                            continue
                    return dict(status='FAIL',samples=samples,checked_samples=index+1,minimum_contact_distance_m=minimum,
                        blocker=dict(fraction=fraction,names=[m.geom(a).name,m.geom(b).name],distance_m=distance,required_clearance_m=required),
                        scope='Discrete scratch geometry only; no actual safety or continuous-path qualification.')
        if escaping:
            pair,distance=next(iter(escaping.items()))
            return dict(status='FAIL',samples=samples,checked_samples=samples,minimum_contact_distance_m=minimum,
                blocker=dict(fraction=1.,names=[m.geom(g).name for g in pair],distance_m=distance,
                    reason='Path does not leave the initial positive-clearance planning buffer.'),
                scope='Discrete scratch geometry only; no actual safety or continuous-path qualification.')
        return dict(status='PASS',samples=samples,checked_samples=samples,minimum_contact_distance_m=minimum,
            initial_buffer_escape_pairs=[dict(names=[m.geom(g).name for g in pair],initial_distance_m=value) for pair,value in initial_escape.items()],
            scope='Discrete scratch geometry only; actual motion and risk remain independently measured.')


def axial_plan(model,state,joints,site,base_rotation,grasp_rotation,handle_offset,handle_goal,samples=16,axis=(0.,1.,0.),preferred_approach=(0.,0.,-1.),margin=.05,carried_body=None,path_clearance=.005,path_joint_step=.02,environment_clearance=None,allow_buffer_escape=False,check_self=False):
    """Deterministic kinematics planning around a fixed horizontal handle axis.

    No task/risk outcomes are queried. Axial roll is physically free for the
    handover task; choose a reachable wrist pose aligned to the prescribed approach.
    """
    scratch=mujoco.MjData(model);plans=[]
    checker=CarriedPathChecker(model,state,joints,site,carried_body,clearance=path_clearance,joint_step=path_joint_step,environment_clearance=environment_clearance,allow_buffer_escape=allow_buffer_escape,check_self=check_self) if carried_body is not None else None
    actual=state.qpos[model.jnt_qposadr[np.asarray(joints,dtype=int)]]
    for index in range(samples):
        angle=2.*np.pi*index/samples
        body=axis_spin(axis,angle)@base_rotation
        rotation=body@grasp_rotation;target=np.asarray(handle_goal)+body@handle_offset
        starts=(None,[-.31,.72,.36,-1.50,-.59,2.83,1.17],[0.,-.25,0.,-1.8,0.,1.6,.7854])
        solutions=[posture(model,scratch,state,joints,site,target,rotation,iterations=240,initial_reference=start,margin=margin) for start in starts]
        paths={i:checker.evaluate(ref) for i,(ref,error) in enumerate(solutions) if error<.005} if checker else {}
        usable=[i for i,path in paths.items() if path['status']=='PASS']
        best=(min(usable,key=lambda i:(float(np.linalg.norm(solutions[i][0]-actual)),solutions[i][1])) if usable
            else min(range(len(solutions)),key=lambda i:solutions[i][1]));reference,error=solutions[best]
        plans.append(dict(index=index,angle_rad=angle,body_rotation=body.tolist(),tcp_position_m=target.tolist(),
            posture_reference_rad=reference.tolist(),ik_error=error,palm_z=float(rotation[2,2]),
            approach_alignment=float(rotation[:,2]@np.asarray(preferred_approach)),
            scratch_start_errors=[solution[1] for solution in solutions],chosen_scratch_start=best,
            path_geometry=paths.get(best),path_alternatives={str(i):v for i,v in paths.items()},
            reference_travel_rad=float(np.linalg.norm(reference-actual)),
            posture_hint_source='Canonical home plus a safe carried-pose development trace from native r21; mathematical scratch states only.'))
    feasible=[p for p in plans if p['ik_error']<.005 and (checker is None or (p['path_geometry'] or {}).get('status')=='PASS')]
    best_alignment=max((p['approach_alignment'] for p in feasible),default=-1.)
    # Keep the donor palm on its own side of the vertical handle. Minimizing
    # travel without this geometric constraint swept the handle into its palm.
    aligned=[p for p in feasible if p['approach_alignment']>=max(.8,best_alignment-.03)]
    selected=min(aligned or feasible,key=lambda p:(p['reference_travel_rad'],p['ik_error'],p['index'])) if feasible else min(plans,key=lambda p:(p['ik_error'],p['index']))
    selected['controller_path_available']=bool(feasible) if checker is not None else None
    return selected,plans


def carried_lift_plan(model,state,joints,site,body,target,rotation,*,support_geoms=(),fixture_geoms=(),margin=.15,clearance=.005,environment_clearance=.015,joint_step=.01,inward_goal=None):
    """Plan a supported payload's lift in private FK, including same-arm contacts."""
    scratch=mujoco.MjData(model);joints=np.asarray(joints,dtype=int)
    actual=state.qpos[model.jnt_qposadr[joints]];options=[]
    checker=CarriedPathChecker(model,state,joints,site,body,clearance=clearance,joint_step=joint_step,
        environment_clearance=environment_clearance,allow_buffer_escape=True,check_self=True,
        depart_support_geoms=support_geoms,depart_fixture_geoms=fixture_geoms)
    for fraction in ((0.,.25,.5) if inward_goal is not None else (0.,)):
        position=np.asarray(target).copy()
        if inward_goal is not None:position[:2]+=fraction*(np.asarray(inward_goal)[:2]-position[:2])
        for angle in (0.,np.pi/4,-np.pi/4,np.pi/2,-np.pi/2,np.pi):
            orientation=axis_spin([0.,0.,1.],angle)@rotation
            for start in (None,[0.,-.25,0.,-1.8,0.,1.6,.7854],[-.31,.72,.36,-1.50,-.59,2.83,1.17]):
                reference,error=posture(model,scratch,state,joints,site,position,orientation,iterations=480,initial_reference=start,margin=margin)
                path=checker.evaluate(reference) if error<.002 else dict(status='FAIL',reason='No precise lift IK solution.')
                options.append(dict(posture_reference_rad=reference.tolist(),ik_error=error,path_geometry=path,
                    target_position_m=position.tolist(),rotation=orientation.tolist(),lift_yaw_rad=angle,inward_fraction=fraction,
                    reference_travel_rad=float(np.linalg.norm(reference-actual))))
    usable=[x for x in options if x['path_geometry']['status']=='PASS']
    selected=min(usable or options,key=lambda x:(x['path_geometry']['status']!='PASS',x['reference_travel_rad'],x['ik_error']))
    return dict(selected=selected,alternatives=options,controller_path_available=bool(usable),
        target_position_m=selected['target_position_m'],rotation=selected['rotation'],
        scope='Private collision-aware lift planning only; actual task and safety remain independently evaluated.')


def parallel_grasp_plan(model,state,joints,site,targets,rotation,margin=.15):
    """Choose equivalent parallel-jaw parity from geometry, never task outcomes."""
    scratch=mujoco.MjData(model);plans=[]
    actual=state.qpos[model.jnt_qposadr[np.asarray(joints,dtype=int)]]
    from scipy.stats import qmc
    bounds=model.jnt_range[np.asarray(joints,dtype=int)]
    # Fixed mathematical joint-space starts, unrelated to experimental reset
    # seeds. All are evaluated only by scratch FK / IK, never task outcomes.
    grid=[bounds[:,0]+margin+u*(bounds[:,1]-bounds[:,0]-2*margin)
          for u in qmc.Sobol(len(joints),scramble=False).random_base2(4)]
    starts=(None,[0.,-.25,0.,-1.8,0.,1.6,.7854],[0.,.5,0.,-2.5,0.,2.4,-.7854],*grid)
    for parity in (0,1):
        orientation=np.asarray(rotation)@(np.diag([-1.,-1.,1.]) if parity else np.eye(3))
        phases=[];previous=actual
        for target in targets:
            solutions=[posture(model,scratch,state,joints,site,target,orientation,iterations=240,
                initial_reference=start,margin=margin) for start in starts]
            feasible=[pair for pair in solutions if pair[1]<.005]
            reference,error=(min(feasible,key=lambda pair:(float(np.linalg.norm(pair[0]-previous)),pair[1]))
                if feasible else min(solutions,key=lambda pair:pair[1]))
            phases.append(dict(target_position_m=np.asarray(target).tolist(),ik_error=error,
                posture_reference_rad=reference.tolist()))
            previous=reference
        plans.append(dict(parity=parity,rotation=orientation.tolist(),phases=phases,
            worst_ik_error=max(p['ik_error'] for p in phases),margin_rad=margin,
            reference_travel_rad=sum(float(np.linalg.norm(np.asarray(p['posture_reference_rad'])-(actual if i==0 else np.asarray(phases[i-1]['posture_reference_rad'])))) for i,p in enumerate(phases)),
            selection_scope='Reachable scratch solutions chosen for continuous approach-to-grasp posture; no experimental outcomes queried.'))
    feasible=[p for p in plans if p['worst_ik_error']<.005]
    return min(feasible,key=lambda p:(p['reference_travel_rad'],p['parity'])) if feasible else min(plans,key=lambda p:(p['worst_ik_error'],p['parity'])),plans


def fourfold_part_plan(model,state,joints,site,local_offset,local_grasp,positions,margin=.15,continuous=False,ik_tolerance=.005):
    """Choose a square nut's legal yaw by scratch reachability at both heights."""
    if not np.isfinite(ik_tolerance) or ik_tolerance<=0.:
        raise ValueError('Invalid fourfold planning precision')
    scratch=mujoco.MjData(model);actual=state.qpos[model.jnt_qposadr[np.asarray(joints,dtype=int)]];plans=[]
    starts=(None,[0.,-.25,0.,-1.8,0.,1.6,.7854],[0.,.5,0.,-2.5,0.,2.4,-.7854])
    for index in range(4):
        body=axis_spin([0.,0.,1.],index*np.pi/2);rotation=body@local_grasp;phases=[];previous=actual
        for position in positions:
            target=np.asarray(position)+body@local_offset
            search_starts=(previous,*starts) if continuous else starts
            solutions=[posture(model,scratch,state,joints,site,target,rotation,iterations=240,initial_reference=start,margin=margin) for start in search_starts]
            feasible=[pair for pair in solutions if pair[1]<ik_tolerance]
            reference,error=(min(feasible,key=lambda pair:(float(np.linalg.norm(pair[0]-previous)),pair[1]))
                if continuous and feasible else min(solutions,key=lambda p:p[1]))
            phases.append(dict(target_position_m=target.tolist(),ik_error=error,posture_reference_rad=reference.tolist()))
            previous=reference
        plans.append(dict(index=index,body_rotation=body.tolist(),phases=phases,
            worst_ik_error=max(p['ik_error'] for p in phases),
            reference_travel_rad=sum(float(np.linalg.norm(np.asarray(p['posture_reference_rad'])-(actual if not continuous or i==0 else np.asarray(phases[i-1]['posture_reference_rad'])))) for i,p in enumerate(phases)),
            continuity_planning=continuous,ik_tolerance_m=ik_tolerance))
    feasible=[p for p in plans if p['worst_ik_error']<ik_tolerance]
    selected=min(feasible,key=lambda p:(p['reference_travel_rad'],p['index'])) if feasible else min(plans,key=lambda p:(p['worst_ik_error'],p['index']))
    return selected,plans


def unloaded_pick_plan(model,state,joints,site,body,pick,rotation,*,margin=.15,clearance=.005,environment_clearance=.015,joint_step=.01,approach_heights=(.15,),ik_tolerance=.005,posture_iterations=240,check_self=False):
    """Screen unloaded jaw parity and a reachable approach height in scratch geometry."""
    heights=tuple(float(h) for h in approach_heights)
    if not heights or any(not np.isfinite(h) or h<=0 for h in heights):
        raise ValueError('Approach heights must be finite positive clearances')
    if not 0<ik_tolerance<=.005 or posture_iterations<1:
        raise ValueError('Invalid unloaded-pick IK precision')
    joints=np.asarray(joints,dtype=int);qids=model.jnt_qposadr[joints];plans=[]
    for height in heights:
        for parity,orientation in enumerate((np.asarray(rotation),np.asarray(rotation)@np.diag([-1.,-1.,1.]))):
            data=mujoco.MjData(model);data.qpos[:]=state.qpos;data.mocap_pos[:]=state.mocap_pos;data.mocap_quat[:]=state.mocap_quat
            mujoco.mj_forward(model,data);phases=[]
            for name,offset in (('approach',height),('descend',0.)):
                target=np.asarray(pick)+[0.,0.,offset];scratch=mujoco.MjData(model)
                checker=CarriedPathChecker(model,data,joints,site,body,clearance=clearance,joint_step=joint_step,
                    environment_clearance=environment_clearance,allow_buffer_escape=True,carry=False,check_self=check_self)
                options=[]
                for start in (None,[0.,-.25,0.,-1.8,0.,1.6,.7854],[-.31,.72,.36,-1.50,-.59,2.83,1.17]):
                    reference,error=posture(model,scratch,data,joints,site,target,orientation,iterations=posture_iterations,initial_reference=start,margin=margin)
                    path=checker.evaluate(reference) if error<ik_tolerance else dict(status='FAIL',reason='No precise IK solution.')
                    options.append(dict(posture_reference_rad=reference.tolist(),ik_error=error,path=path,
                        travel_rad=float(np.linalg.norm(reference-data.qpos[qids]))))
                good=[x for x in options if x['path']['status']=='PASS']
                selected=min(good or options,key=lambda x:(x['path']['status']!='PASS',x['travel_rad'],x['ik_error']))
                phases.append(dict(name=name,target_position_m=target.tolist(),rotation=orientation.tolist(),selected=selected,alternatives=options))
                data.qpos[qids]=selected['posture_reference_rad'];mujoco.mj_forward(model,data)
            plans.append(dict(parity=parity,approach_height_m=height,rotation=orientation.tolist(),phases=phases,
                available=all(x['selected']['path']['status']=='PASS' for x in phases),travel_rad=sum(x['selected']['travel_rad'] for x in phases)))
    good=[p for p in plans if p['available']]
    best=min(good or plans,key=lambda p:(not p['available'],-p['approach_height_m'],p['travel_rad']))
    return best,plans


def nullspace_endpoint_options(model,scratch,state,joints,site,target,rotation,reference,checker,*,iterations=480,margin=.15):
    """Try fixed private IK starts while retaining the original path checker.

    These are redundant-arm geometric starts at one actual reset/state, never
    experimental seeds or queried rollout candidates. Every attempt is returned.
    """
    joints=np.asarray(joints,dtype=int);qi=model.jnt_qposadr[joints];vi=model.jnt_dofadr[joints]
    if len(joints)!=7 or np.asarray(reference).shape!=(7,):
        raise ValueError('Nullspace endpoint requires a seven-joint arm')
    scratch.qpos[:]=state.qpos;scratch.qpos[qi]=reference
    scratch.mocap_pos[:]=state.mocap_pos;scratch.mocap_quat[:]=state.mocap_quat
    mujoco.mj_kinematics(model,scratch);mujoco.mj_comPos(model,scratch)
    jp=np.zeros((3,model.nv));jr=jp.copy();mujoco.mj_jacSite(model,scratch,jp,jr,site)
    _,_,vectors=np.linalg.svd(np.vstack((jp[:,vi],.25*jr[:,vi])),full_matrices=True)
    direction=vectors[-1];direction*=1 if direction[np.argmax(abs(direction))]>0 else -1
    options=[]
    for amount in (0.,.025,-.025,.05,-.05,.1,-.1,.2,-.2,.4,-.4):
        candidate,error=posture(model,scratch,state,joints,site,target,rotation,
            iterations=iterations,margin=margin,initial_reference=np.asarray(reference)+amount*direction,
            linear_tolerance=.0001,angular_tolerance=.001)
        path=checker.evaluate(candidate)
        options.append(dict(origin='fixed-nullspace-endpoint',nullspace_start_rad=amount,
            ik_error=error,path=path,eligible=error<.002 and path['status']=='PASS',
            reference_rad=candidate.tolist(),travel_rad=float(np.linalg.norm(candidate-state.qpos[qi]))))
    return options

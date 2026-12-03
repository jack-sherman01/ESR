"""Opt-in gantry controllers and normalized behavioral cloning for new revisions.

Historical policies remain unchanged. Training uses real teacher trajectories,
all three fixed initializations, and no evaluation or hidden-reference feedback.
"""
import numpy as np
from esrb.agent.scripted_policy import ScriptedInsertionPolicy
from esrb.agent.mlp_policy import MLPInsertionPolicy


class AlignedInsertionPolicy(ScriptedInsertionPolicy):
    def __init__(self):
        super().__init__(xy_tol=.0005)
        self.max_speed=.003

    def act(self,observation):
        error=np.asarray(observation.state[3:5])
        if np.linalg.norm(error)>self.xy_tol:
            # Align above the socket. Descending during lateral alignment caused
            # side-wall force stops before the tip could enter the opening.
            velocity=np.asarray(observation.state[12:14])
            lateral=np.clip(-.5*error-.002*velocity,-self.max_speed,self.max_speed)
            return np.r_[lateral,0.].astype(np.float32)
        return np.array([0.,0.,0. if np.linalg.norm(observation.state[6:9])>self.force_stop_n else -self.max_speed],dtype=np.float32)


class NormalizedInsertionPolicy(MLPInsertionPolicy):
    def __init__(self,seed=0):
        super().__init__(seed=seed)
        self.observation_mean=np.zeros(15,dtype=np.float32)
        self.observation_scale=np.ones(15,dtype=np.float32)
        self.maximum_action_norm_m=.003
        self.alignment_tolerance_m=.0005
        self.controlled_terminal_depth_m=0.

    def act(self,observation):
        import torch
        if self.controlled_terminal_depth_m and float(observation.state[5])<=-self.controlled_terminal_depth_m:
            return np.zeros(3,dtype=np.float32)
        if np.linalg.norm(observation.state[6:9])>12.:return np.zeros(3,dtype=np.float32)
        values=(np.asarray(observation.state,dtype=np.float32)-self.observation_mean)/self.observation_scale
        with torch.no_grad():action=self._net(torch.from_numpy(values).unsqueeze(0)).squeeze(0).numpy().astype(np.float32)
        # Fixed observable-geometry projection; the network still supplies the
        # action direction. Keep descent above an unaligned socket and prevent
        # lateral overshoot from driving an aligned peg into its wall.
        error=np.asarray(observation.state[3:5],dtype=float);distance=float(np.linalg.norm(error))
        if distance>self.alignment_tolerance_m:action[2]=0.
        radial=float(np.dot(action[:2],error))
        if radial>0 and distance>0:action[:2]-=(radial/(distance*distance))*error
        lateral=float(np.linalg.norm(action[:2]));bound=.5*distance
        if lateral>bound:action[:2]*=bound/lateral
        magnitude=float(np.linalg.norm(action))
        if magnitude>self.maximum_action_norm_m:action*=self.maximum_action_norm_m/magnitude
        return action

    def state_dict(self):
        return super().state_dict() | dict(controlled_terminal_depth_m=self.controlled_terminal_depth_m,controlled_normalization=dict(
            mean=self.observation_mean.tolist(),scale=self.observation_scale.tolist(),
            training='equal align/insert/stop strata from complete unscreened teacher episodes'),
            fixed_geometry_projection=dict(maximum_action_norm_m=self.maximum_action_norm_m,
                alignment_tolerance_m=self.alignment_tolerance_m,description='No descent before alignment; no outward radial action; bounded lateral correction.'))

    def load_state_dict(self,state):
        super().load_state_dict(state)
        normalizer=state['controlled_normalization']
        self.observation_mean=np.asarray(normalizer['mean'],dtype=np.float32)
        self.observation_scale=np.asarray(normalizer['scale'],dtype=np.float32)
        guard=state['fixed_geometry_projection']
        self.maximum_action_norm_m=float(guard['maximum_action_norm_m'])
        self.alignment_tolerance_m=float(guard['alignment_tolerance_m'])
        self.controlled_terminal_depth_m=float(state.get('controlled_terminal_depth_m',0.))
        if not np.isfinite(self.observation_scale).all() or np.any(self.observation_scale<=0):
            raise ValueError('invalid frozen observation normalizer')

    def _bc_step_on(self,subset,batch_size):
        import torch
        if len(subset)<min(batch_size,32):return
        batch=self._rng.sample(subset,min(batch_size,len(subset)))
        inputs=(np.asarray([r['obs'] for r in batch],dtype=np.float32)-self.observation_mean)/self.observation_scale
        targets=np.asarray([r['action'] for r in batch],dtype=np.float32)
        loss=((self._net(torch.from_numpy(inputs))-torch.from_numpy(targets))**2).mean()
        self._optim.zero_grad();loss.backward();self._optim.step()

    def _bc_step_uniform(self,batch_size):self._bc_step_on(self.replay_buffer,batch_size)

    def train_from_teacher(self,teacher,task,n_episodes=100,seed_offset=2000,n_train_steps=2000,batch_size=256,evidence_root=None,evidence_scene='mlp_peg'):
        import torch
        from contextlib import nullcontext
        from pathlib import Path
        from .execution import write,sha
        from .legacy_physics import roles
        from esrb.measurement.recording import Recorder
        strata={key:[] for key in ('align','insert','stop')}
        for index in range(n_episodes):
            seed=seed_offset+index;observation=task.reset(seed=seed);done=False;trace={}
            start=len(self.replay_buffer)
            episode=Path(evidence_root)/f'episode-{index:04d}' if evidence_root else None
            if episode:episode.mkdir(parents=True,exist_ok=False)
            actions=[]
            context=Recorder(task._model,task._data,episode/'raw',roles(task,evidence_scene)) if episode else nullcontext()
            with context as recorder:
                while not done:
                    action=teacher.act(observation)
                    state=np.asarray(observation.state).tolist()
                    control=len(actions)
                    if recorder:recorder.control=control;recorder.phase='teacher-rollout'
                    actions.append(dict(step=control,time_s=float(task._data.time),action=action.tolist()))
                    observation,reward,done,trace=task.step(action)
                    entry=dict(obs=state,action=action.tolist(),reward=float(reward))
                    self.replay_buffer.append(entry)
                    stratum='align' if np.linalg.norm(action[:2])>1e-8 else 'insert' if abs(action[2])>1e-8 else 'stop'
                    strata[stratum].append(entry)
            evaluation=task.evaluate(trace)
            summary=dict(seed=seed,success=bool(evaluation.success),score=float(evaluation.task_score),replay_range=[start,len(self.replay_buffer)])
            if episode:
                write(episode/'actions.json',actions);write(episode/'task.json',trace)
                summary.update(raw_folder=str(episode),raw_manifest_sha256=sha(episode/'raw/manifest.json'))
                write(episode/'training.json',summary | dict(scope='Actual teacher training episode; not calibration, qualification, or hidden reference.',
                    teacher=teacher.state_dict(),native_done=done,control_steps=len(actions),model_calls=0))
            self.episode_summary.append(summary)
        observations=np.asarray([r['obs'] for r in self.replay_buffer],dtype=np.float32)
        self.observation_mean=observations.mean(axis=0)
        floor=np.asarray([.01,.01,.05,.01,.01,.05,1.,1.,1.,.1,.1,.1,.01,.01,.01],dtype=np.float32)
        self.observation_scale=np.maximum(observations.std(axis=0),floor)
        groups=[rows for rows in strata.values() if rows]
        for step in range(n_train_steps):
            batch=[]
            for group_index,group in enumerate(groups):
                count=batch_size//len(groups)+int(group_index<batch_size%len(groups))
                batch.extend(self._rng.choices(group,k=count))
            inputs=(np.asarray([r['obs'] for r in batch],dtype=np.float32)-self.observation_mean)/self.observation_scale
            targets=np.asarray([r['action'] for r in batch],dtype=np.float32)
            loss=((self._net(torch.from_numpy(inputs))-torch.from_numpy(targets))**2).mean()
            self._optim.zero_grad();loss.backward();self._optim.step()

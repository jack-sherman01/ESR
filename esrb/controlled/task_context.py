"""Actual goal state for gantry tasks whose goals live outside MuJoCo state."""
import gzip
import json
from pathlib import Path
import numpy as np

from .sampling import digest

GOAL_TASKS=('pick_place','evaluator_drift')


def collect(task,scene,observation):
    if scene not in GOAL_TASKS:return None
    return dict(schema='controlled-goal-reset-context/1',
        pick_position_m=np.asarray(task._pick_pos,dtype=float).tolist(),
        place_position_m=np.asarray(task._place_pos,dtype=float).tolist(),
        initial_observation=np.asarray(observation.state,dtype=float).tolist())


def verify(folder,point):
    folder=Path(folder);context=json.loads((folder/'reset-context.json').read_text())
    geometry=json.loads((folder/'raw/geometry.json').read_text())
    with gzip.open(folder/'task.json.gz','rt') as stream:trace=json.load(stream)
    pick=np.asarray(context['pick_position_m']);place=np.asarray(context['place_position_m'])
    obs=np.asarray(context['initial_observation'])
    readback=dict(zip(('pick_x_m','pick_y_m','place_x_m','place_y_m'),[*pick[:2],*place[:2]]))
    valid=pick.shape==place.shape==(3,) and obs.shape==(10,) and np.isfinite(np.r_[pick,place,obs]).all()
    valid=valid and geometry['roles'].get('task_reset_context')==context
    valid=valid and readback==trace.get('reset_readback')==point['disturbance']
    valid=valid and np.allclose(obs[3:6],pick-obs[:3],rtol=0,atol=1e-7) and np.allclose(obs[6:9],place-obs[:3],rtol=0,atol=1e-7)
    return dict(status='PASS' if valid else 'FAIL',sha256=digest(context),context=context,
        scope='Actual task goal attributes cross-checked against initial observations, saved raw geometry and actual task reset readback. A reset seed alone never counts.')

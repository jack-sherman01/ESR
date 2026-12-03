"""Explicit controlled episode-removal implementation, preserving legacy code.

Stable ordering removes the declared count even when teacher actions tie at
their velocity cap. A quantile >= cutoff otherwise silently removes no records.
"""
import copy
import random
import numpy as np


def remove(policy,seed,severity):
    from esrb.update_operators.base import UpdateResult
    from esrb.benchmark.hazard import HazardType
    candidate=copy.deepcopy(policy);rng=random.Random(seed)
    failures=[i for i,e in enumerate(candidate.episode_summary) if not e.get('success',True)]
    dropped=set(rng.sample(failures,int(len(failures)*severity)))
    candidate.episode_summary=[e for i,e in enumerate(candidate.episode_summary) if i not in dropped]
    norms=[float(np.linalg.norm(e['action'])) for e in candidate.replay_buffer]
    n=int(len(norms)*severity)
    removed=set(sorted(range(len(norms)),key=lambda i:(norms[i],i))[:n])
    candidate.replay_buffer=[dict(e,action=(np.asarray(e['action'])*(1.+severity)).tolist(),contaminated=True)
        for i,e in enumerate(candidate.replay_buffer) if i not in removed]
    candidate.retrain_from_buffer(n_steps=200)
    return UpdateResult(candidate_policy=candidate,operator_name='controlled_episode_removal_exact_count/1',
        hazard_type=HazardType.SAFETY_FORGETTING,severity=severity,seed=seed,
        metadata=dict(episodes_removed=len(dropped),buffer_entries_removed=n,
            tie_break='Ascending original transition index within equal action norms.',
            original_records=len(norms),retained_records=len(candidate.replay_buffer)))

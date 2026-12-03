"""Split isolation, nested matched queries, and a query-only cache interface."""
from copy import deepcopy
import hashlib
import json
import math
import random
from .spec import SPLITS


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def seed_for(split, scene, index, block=0, namespace=''):
    if split not in SPLITS or min(index, block) < 0:
        raise ValueError('invalid split/index')
    # Full identity includes the split; no common legacy seed interval is reused.
    # Disjoint 32-bit seed namespaces as well as split-tagged condition IDs.
    # Physical state readback is still required: distinct seeds are not proof.
    return (SPLITS.index(split)<<29) | (int(digest([namespace,split,scene,block,index])[:8],16)&((1<<29)-1))


def condition(split, scene, index, bounds, block=0, namespace=''):
    seed = seed_for(split,scene,index,block,namespace)
    rng = random.Random(seed)
    point = {key:rng.uniform(*bounds[key]) for key in sorted(bounds)}
    # Split namespace bits must never become a latent task coordinate.
    fraction=(seed&((1<<29)-1))/float(1<<29)
    if point:
        first=sorted(point)[0];lo,hi=bounds[first]
        if hi>lo:fraction=(point[first]-lo)/(hi-lo)
    return dict(id=digest([namespace,split,scene,block,index,point]), split=split, scene=scene,
                index=index, block=block, seed=seed, disturbance=point,
                domain_fraction=fraction,sampling='iid-product')


def schedule(scene, bounds, block, budget, method, history=(), boundaries=(), namespace='', *,
             directed_policy='legacy-uniform-fallback'):
    if budget not in (8,16,32,64):
        raise ValueError('unsupported budget')
    if directed_policy not in ('legacy-uniform-fallback','boundary-required-v2'):
        raise ValueError('unknown directed sampling contract')
    strict=directed_policy=='boundary-required-v2'
    if strict and method.startswith(('fixed-','ce-')) and not boundaries:
        raise ValueError('strict directed design requires an executable boundary domain')
    # Stratum-specific prefixes preserve nesting while matching the iid allocation.
    risk_count = math.ceil(.8*budget)
    risk = [condition('method',scene,i,bounds,block,namespace) | {'slot':'risk'} for i in range(risk_count)]
    directed = budget-risk_count
    rows = []
    for i in range(directed):
        source = None
        if method.startswith('ce-'):
            # Alternation: at most floor(directed/2) history slots at every prefix.
            pool = history if i % 2 else boundaries
            offset = i//2
            if offset < len(pool):
                source = deepcopy(pool[offset])
        elif method.startswith('fixed-') and i < len(boundaries):
            source = deepcopy(boundaries[i])
        if source is None:
            if strict and method.startswith(('fixed-','ce-')):
                # A finite boundary pool may be smaller than the charged slots.
                # Repeated witnesses remain directed and cache hits still cost
                # queries; they never enlarge the IID certification sample.
                offset=i//2 if method.startswith('ce-') else i
                source=deepcopy(boundaries[offset%len(boundaries)])
            else:
                source = condition('method',scene,1000+i,bounds,block,namespace)
        rows.append(source | {'slot':'targeted', 'sampling':'directed'})
    return risk+rows


class QueryLedger:
    """Cache hits cost queries too. Selectors receive no cache enumeration API.

    This is an API boundary, not a security sandbox against malicious Python.
    Hidden references belong to a different store and are never passed here.
    """
    def __init__(self, execute):
        self.__execute = execute
        self.__cache = {}
        self.entries = []

    def query(self, program_hash, point, *, method, budget):
        if point['split'] == 'reference':
            raise ValueError('a selector cannot query hidden reference evidence')
        key = digest([program_hash,point['id']])
        hit = key in self.__cache
        if not hit:
            self.__cache[key] = deepcopy(self.__execute(program_hash,deepcopy(point)))
        self.entries.append(dict(key=key,program=program_hash,condition=point['id'],
                                 method=method,budget=budget,cache_hit=hit,logical_executions=1))
        return deepcopy(self.__cache[key])

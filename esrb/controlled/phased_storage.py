"""Explicit finite, phase-batched storage admission; scientific budgets unchanged.

This executor is opt-in through a separately frozen protocol. Historical whole
cohort bounds are retained as planning values, not silently revised. Every batch
gets a locked positive receipt before dispatch. Insufficient capacity checkpoints
the same requests; it never discards samples or kills active episodes.
"""
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import json
import math
import shutil
import time

from .execution import Executor, read, write, sha


class CheckpointReached(RuntimeError):
    pass


class _AdmittedGuard:
    def check(self, projected_bytes=0):
        if projected_bytes:
            raise ValueError('Only the locked batch admission may reserve storage')
        return {'status': 'ALREADY_ADMITTED_FINITE_BATCH'}


class PhaseExecutor(Executor):
    def __init__(self, root, protocol, workers=64, timeout=1800):
        super().__init__(root, protocol, workers, timeout)
        self.policy=protocol['phased_storage']
        self.upper=int(self.policy['upper_bytes_per_episode'])
        self.handoff=Path(self.policy['ledger_directory'])
        self.guard=_AdmittedGuard()
        self.deadline=datetime.fromisoformat(self.policy['deadline_utc'])
        self.exit_marker_name=self.policy.get('exit_marker_name','finite-driver.exit')
        maximum=self.policy['batch_requests'];minimum=self.policy.get('min_batch_requests',maximum)
        if type(maximum) is not int or type(minimum) is not int or not 1<=minimum<=maximum<=4096 or self.upper<=0:
            raise ValueError('finite positive phase batch bounds are required')
        if Path(self.exit_marker_name).name!=self.exit_marker_name or not self.exit_marker_name.endswith('.exit'):
            raise ValueError('resource terminal marker must stay inside its root')

    def plan(self, projected_bytes, phase, episodes):
        return dict(status='PLANNING_ONLY_NOT_DISPATCH_ADMISSION',
                    available_bytes=shutil.disk_usage(self.root).free,
                    projected_bytes=projected_bytes, episodes=episodes,
                    historical_whole_cohort_projection_preserved=True,
                    admission='Each finite batch requires its own locked receipt',
                    phase=phase, policy=self.policy)

    def _wait(self, child):
        # New user authorization requires natural completion, including at the
        # finite coordinator deadline. Do not force-kill an experimental episode.
        try:
            return child.wait()
        finally:
            with self._child_lock:self._children.discard(child)

    def _stop_children(self):
        with self._child_lock:
            self._stopping=True
            children=list(self._children)
        for child in children:child.wait()

    def _reserve(self, phase, index, count):
        h=self.handoff
        with (h/'capacity-ledger.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            registry=read(h/'active-pipeline-reservations.json')
            pointer=read(h/'current-storage-receipt.json')
            assert sha(pointer['path'])==pointer['sha256']
            previous=read(pointer['path'])
            active=[];retired=[];foreign=0
            for item in registry.get('pipelines',[]):
                terminal=Path(item['exit_marker'])
                if terminal.exists():
                    retired.append(item|dict(terminal_sha256=sha(terminal)))
                    continue
                active.append(item)
                if item['root']!=self.root.name:
                    if 'future_bytes_reserved' in item:foreign+=item['future_bytes_reserved']
                    else:foreign+=sum(x.get('projected_bytes',0) for x in previous['items'] if x['root']==item['root'])
            own=count*self.upper
            free=shutil.disk_usage(self.root).free
            projected=foreign+own+5_000_000_000
            workers=sum(x['workers'] for x in active if x['root']!=self.root.name)+self.workers
            allowed=projected<=.8*(free-2_000_000_000) and workers<=128
            directory=self.root/'batch-admissions';directory.mkdir(exist_ok=True)
            receipt=directory/(phase+'-'+str(index)+'-'+str(time.time_ns())+'.json')
            value=dict(status='PASS' if allowed else 'CHECKPOINT_CAPACITY',utc=datetime.now(timezone.utc).isoformat(),
                root=self.root.name,phase=phase,batch_index=index,new_requests=count,
                upper_bytes_per_episode=self.upper,projected_bytes=projected,own_future_bytes=own,
                foreign_future_bytes=foreign,analysis_reserve_bytes=5_000_000_000,margin_bytes=2_000_000_000,
                available_bytes=free,permitted_fraction=.8,global_worker_cap=128,reserved_workers=workers,
                retired=retired,previous_pointer=pointer,previous_registry_sha256=sha(h/'active-pipeline-reservations.json'),
                items=[dict(root=x['root'],projected_bytes=x.get('future_bytes_reserved',0)) for x in active if x['root']!=self.root.name]+[dict(root=self.root.name,projected_bytes=own),dict(root='all-analysis-review-regression-computation',projected_bytes=5_000_000_000)],
                scope='User-authorized phase budget; all samples and original full scientific budgets remain required. No historical upper bound lowered.')
            with receipt.open('x') as f:json.dump(value,f,indent=2)
            if not allowed:raise CheckpointReached(str(receipt))
            active=[x for x in active if x['root']!=self.root.name]
            active.append(dict(root=self.root.name,workers=self.workers,future_bytes_reserved=own,
                               exit_marker=str(self.root/self.exit_marker_name)))
            write(h/'active-pipeline-reservations.json',dict(updated_utc=value['utc'],global_worker_cap=128,pipelines=active))
            write(h/'current-storage-receipt.json',dict(path=str(receipt),sha256=sha(receipt)))

    def run(self, requests, phase):
        requests=list(requests);results=[];start=time.monotonic()
        completed=self.root/'phases'/f'{phase}.json'
        if completed.exists():
            recorded=read(completed)['results']
            if [r['id'] for r in recorded]!=[q['id'] for q in requests]:
                raise ValueError('completed phase request order differs; retain the original phase')
            for q in requests:self.execute(q)
            receipt=self.root/'phase-reuse-receipts'/f'{phase}-{time.time_ns()}.json'
            write(receipt,dict(status='VERIFIED_IMMUTABLE_PHASE_REUSE',phase_sha256=sha(completed),
                requests=len(requests),new_simulations=0,scope='Prior phase bytes, timing and cache flags preserved. Logical query costs remain charged.'))
            return recorded
        batch_size=int(self.policy['batch_requests'])
        minimum=int(self.policy.get('min_batch_requests',batch_size))
        offset=0;index=0
        while offset<len(requests):
            if datetime.now(timezone.utc)>=self.deadline:
                write(self.root/'checkpoint.json',dict(status='FINITE_DEADLINE',phase=phase,completed=len(results),total=len(requests)))
                raise CheckpointReached('Finite deadline reached at a natural batch boundary')
            part=self.root/'phases'/(phase+'-part-'+str(index).zfill(5)+'.json')
            if part.exists():
                rows=read(part)['results'];batch=requests[offset:offset+len(rows)]
                if not rows or [r['id'] for r in rows]!=[q['id'] for q in batch]:
                    raise ValueError('sealed batch request order differs; no overwrite permitted')
                for q in batch:self.execute(q)
                results.extend(rows);offset+=len(batch);index+=1
                continue
            count=min(batch_size,len(requests)-offset)
            while True:
                batch=requests[offset:offset+count]
                fresh=sum(not (Path(q['folder'])/'result.json').exists() for q in batch)
                try:
                    self._reserve(phase,index,fresh)
                    break
                except CheckpointReached:
                    if count<=minimum:raise
                    count=max(minimum,count//2)
            rows=super().run(batch,phase+'-part-'+str(index).zfill(5))
            results.extend(rows)
            for row in rows:
                if row.get('bytes',0)>self.upper:self.upper=math.ceil(row['bytes']*2)
            self._reserve(phase,index,0)
            write(self.root/'progress.json',dict(phase=phase,completed=len(results),total=len(requests),workers=self.workers,
                elapsed_s=time.monotonic()-start,updated_utc=datetime.now(timezone.utc).isoformat(),batch_complete=True))
            offset+=len(batch);index+=1
        write(self.root/'phases'/f'{phase}.json',dict(phase=phase,results=results,wall_s=time.monotonic()-start,
            workers=self.workers,storage_scope='Every complete batch retained with independent admission receipt'))
        return results

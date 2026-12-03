"""Resumable storage migration; no simulations, model calls or result relabeling."""
import concurrent.futures
from datetime import datetime, timezone
import gzip
import json
import math
import os
from pathlib import Path
import time


def discover(roots):
    """Do not follow imported roots, code capsules or immutable shared stores."""
    for root in roots:
        for d, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [n for n in dirs if not n.endswith('.lock') and n not in
                       ('source', 'frozen_sources', 'worker-runtime', '__pycache__',
                        'sampled-physics-50hz-v1') and not n.startswith('.sampling50-')]
            p = Path(d)
            if 'manifest.json' in files:
                try:
                    v = json.loads((p / 'manifest.json').read_text())
                    if str(v.get('schema', '')).startswith('passive-physics/'):
                        yield dict(kind='npz', folder=str(p), device=p.stat().st_dev)
                        continue
                except (OSError, ValueError):
                    pass
            if 'schema.json' in files and 'summary.json' in files:
                try:
                    v = json.loads((p / 'schema.json').read_text())
                    if v.get('schema') == 'esrb.raw_physics/1':
                        yield dict(kind='npz', folder=str(p), device=p.stat().st_dev)
                        continue
                except (OSError, ValueError):
                    pass
            for n in files:
                if n == 'safety_physics.jsonl.gz':
                    yield dict(kind='jsonl', file=str(p / n), device=p.stat().st_dev)


def compact_jsonl(path, hz=50):
    from esrb.measurement.retention import sha, stride_for, write, LIMITATION
    path = Path(path)
    marker = path.with_name('safety_physics.retention.json')
    if marker.exists():
        r = json.loads(marker.read_text())
        if sha(path.parent / r['file']) != r['sha256']:
            raise ValueError('retained legacy witness hash mismatch')
        if path.exists():
            if sha(path) != r['original_sha256']:
                raise ValueError('legacy witness changed before commit deletion')
            path.unlink()
        return r
    original_hash = sha(path)
    output = path.with_name('safety_physics.50hz.jsonl.gz')
    temporary = path.with_name('.safety_physics.50hz.tmp.gz')
    count = kept = 0
    dt = None
    try:
        with gzip.open(path, 'rt') as source, gzip.open(temporary, 'wt', compresslevel=3) as target:
            for line in source:
                row = json.loads(line)
                if dt is None:
                    dt = float(row['time_end_s']) - float(row['time_start_s'])
                    stride = stride_for(dt, hz)
                if count % stride == 0:
                    # Preserve the exact selected JSON row, including its original index.
                    target.write(line)
                    kept += 1
                count += 1
        if dt is None:
            raise ValueError('empty legacy witness is preserved')
        if sha(path) != original_hash:
            raise ValueError('legacy witness changed during sampling')
        # Independently walk both streams, proving that no selected row changed.
        with gzip.open(path, 'rt') as source, gzip.open(temporary, 'rt') as target:
            assert all(line == next(target) for i, line in enumerate(source) if i % stride == 0)
            assert target.read() == ''
        r = dict(schema='physics-retention-jsonl/1', state='COMPLETE', target_hz=hz,
                 recorded_hz=1 / (dt * stride), original_file=path.name,
                 original_sha256=original_hash, original_samples=count, recorded_samples=kept,
                 file=output.name, sha256=sha(temporary), original_bytes=path.stat().st_size,
                 retained_bytes=temporary.stat().st_size, original_results_unchanged=True,
                 full_rate_reaudit_available=False, limitation=LIMITATION)
        temporary.replace(output)
        write(marker, r)
        path.unlink()
        return r
    finally:
        temporary.unlink(missing_ok=True)


def process(job, hz, stores):
    from esrb.measurement.retention import compact
    if job['kind'] == 'jsonl':
        return compact_jsonl(job['file'], hz)
    return compact(job['folder'], hz, store=stores.get(str(job['device'])))


def job_key(item):
    return item['kind'], str(Path(item.get('folder',item.get('file',''))).absolute())


def validate_scope(item, roots):
    target=Path(item.get('folder',item.get('file',''))).resolve()
    if not any(target==r or r in target.parents for r in roots):
        raise ValueError('saved job escapes the approved migration roots')


def accounting(receipt):
    return dict(original_chunk_bytes=receipt.get('original_chunk_bytes',receipt.get('original_bytes',0)),
                retained_chunk_bytes=receipt.get('retained_chunk_bytes',receipt.get('retained_bytes',0)))


def restore_completed(job, hz, roots):
    """Reconcile the durable journal without downsampling completed data again.

    Retained bytes are hash checked once per inode. Unjournaled transactions
    remain in the original inventory and recover through compact's commit tail.
    Previously preserved failures are not retried merely to increase workers.
    """
    from esrb.measurement.retention import sha,write,SCHEMA,stride_for
    finished={}
    journal=job/'results.jsonl'
    if journal.exists():
        with journal.open() as stream:
            for line in stream:
                entry=json.loads(line)
                if entry['status'] not in ('COMPLETE','PRESERVED_ERROR'):
                    raise ValueError('unknown journal status')
                validate_scope(entry['job'],roots)
                finished[job_key(entry['job'])]=entry
    counts=dict(completed=0,skipped=0,errors=0,original_chunk_bytes=0,retained_chunk_bytes=0)
    hashes=set();preserved=[];verified={}
    for index,entry in enumerate(finished.values()):
        item=entry['job']
        if entry['status']=='PRESERVED_ERROR':
            counts['errors']+=1
            if item['kind']=='npz':preserved.append(item['folder'])
            continue
        folder=Path(item['folder']) if item['kind']=='npz' else Path(item['file']).parent
        marker=folder/('retention.json' if item['kind']=='npz' else 'safety_physics.retention.json')
        if not marker.exists() and item['kind']=='npz':
            passive=folder/'manifest.json'
            metadata=json.loads((passive if passive.exists() else folder/'schema.json').read_text())
            dt=metadata['physics_dt_s' if passive.exists() else 'physics_timestep_s']
            if stride_for(dt,hz)!=1:
                raise ValueError('completed journal record has no retention commit')
            # Native recordings already at/below the requested frequency are
            # unchanged no-ops, with no deleted source or new retention marker.
            counts['completed']+=1
            continue
        receipt=json.loads(marker.read_text())
        if receipt.get('state')!='COMPLETE' or receipt.get('target_hz')!=hz:
            raise ValueError('completed journal record has no matching retention commit')
        if item['kind']=='npz' and receipt.get('schema')!=SCHEMA:
            raise ValueError('completed journal record has an unsupported retention schema')
        chunks=receipt['chunks'] if item['kind']=='npz' else [receipt]
        for chunk in chunks:
            name=chunk['file']
            if Path(name).name!=name:raise ValueError('retained chunk must be episode-local')
            p=folder/name;s=p.stat()
            key=(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)
            if key not in verified:verified[key]=sha(p)
            if verified[key]!=chunk['sha256']:
                raise ValueError('completed journal record retained hash mismatch')
        counts['completed']+=1
        for key,value in accounting(receipt).items():counts[key]+=value
        hashes.update(e['sha256'] for e in receipt.get('original_chunks',[]))
        if index%100==0:
            write(job/'status.json',dict(phase='VERIFYING_RESUME',checked=index+1,total_finished=len(finished),
                  utc=datetime.now(timezone.utc).isoformat()))
    return finished,counts,hashes,preserved


def active_readers(roots):
    """Host /proc check; run outside the per-command PID sandbox for migrations."""
    found=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name)==os.getpid():continue
        try:
            if p.stat().st_uid!=os.getuid():continue
            cwd=Path(os.readlink(p/'cwd'))
            if any(cwd==r or r in cwd.parents for r in roots):
                found.append(dict(pid=p.name,kind='cwd',path=str(cwd)))
            for fd in (p/'fd').iterdir():
                try:
                    q=Path(os.readlink(fd))
                    if any(q==r or r in q.parents for r in roots):
                        found.append(dict(pid=p.name,kind='open_file',path=str(q)))
                except OSError:pass
        except OSError:pass
    return found


def prune_retired_shared_chunks(roots, verified_original_hashes, preserved_folders=()):
    """Unlink only now-unreferenced old cache objects actually sampled here."""
    pinned=set()
    for folder in preserved_folders:
        folder=Path(folder)
        try:
            metadata=folder/('manifest.json' if (folder/'manifest.json').exists() else 'summary.json')
            for entry in json.loads(metadata.read_text())['chunks']:
                pinned.add((folder/entry['file']).resolve())
        except (OSError,ValueError,KeyError,TypeError):
            # Unknown references in a preserved failure cannot be garbage-collected.
            return []
    retired=[]
    for root in roots:
        store=root/'lossless-physical-chunks-r1490'
        if not store.is_dir():continue
        for p in store.iterdir():
            digest=p.name.split('.',1)[0]
            if digest not in verified_original_hashes or not p.name.endswith(('.npz','.npz.xz')):
                continue
            s=p.lstat()
            if p.is_symlink() or s.st_nlink!=1 or p.resolve() in pinned:continue
            retired.append(dict(path=str(p),sha256_name=digest,allocated_bytes=s.st_blocks*512))
            p.unlink()
    return retired


def run(args):
    from esrb.measurement.retention import write
    job = args.job.absolute()
    job.mkdir(parents=True, exist_ok=True)
    roots = [p.resolve() for p in args.roots]
    if not roots or not math.isfinite(args.hz) or args.hz<=0:
        raise ValueError('explicit roots and a positive finite recording rate are required')
    if len(set(roots)) != len(roots):
        raise ValueError('duplicate physical roots')
    for r in roots:
        if not r.is_dir() or not (str(r).startswith('/mnt/data1/zhifeng/') or
                                  str(r).startswith('/mnt/data2/zhifeng/') or str(r).startswith('/tmp/')):
            raise ValueError(f'root is not an explicit user-owned data directory: {r}')
    if args.phase == 'run' and any('controlled-validation' in r.parts for r in roots) and not args.barrier:
        raise ValueError('controlled data migration requires the original coordinator drain barrier')
    manifest = job / 'jobs.jsonl'
    if not manifest.exists():
        count = 0
        with manifest.with_suffix('.tmp').open('x') as f:
            for item in discover(roots):
                f.write(json.dumps(item) + '\n')
                count += 1
                if count % 100 == 0:
                    write(job / 'status.json', dict(phase='INVENTORY', discovered=count))
        manifest.with_suffix('.tmp').replace(manifest)
        write(job / 'plan.json', dict(roots=list(map(str, roots)), jobs=count,
              hz=args.hz, workers=args.workers, barrier=str(args.barrier) if args.barrier else None))
    plan = json.loads((job / 'plan.json').read_text())
    if plan['roots'] != list(map(str, roots)) or plan['hz'] != args.hz:
        raise ValueError('resume scope differs from saved plan')
    if args.phase == 'plan':
        return plan
    if args.barrier:
        while not args.barrier.exists():
            write(job / 'status.json', dict(phase='WAITING_FOR_ORIGINAL_COORDINATOR_DRAIN',
                  jobs=plan['jobs'], barrier=str(args.barrier), utc=datetime.now(timezone.utc).isoformat()))
            time.sleep(10)
        barrier = json.loads(args.barrier.read_text())
        if barrier.get('status') != 'DRAINED_FOR_50HZ_RETENTION' or barrier.get('active_scientific_workers') != 0:
            raise ValueError('original coordinator has not granted an idle migration barrier')
        if not plan.get('inventory_refreshed_after_barrier'):
            if (job/'results.jsonl').exists():
                raise ValueError('cannot replace a plan after migration has started')
            # Episodes that sealed after the initial inventory must be included.
            manifest.rename(job/'jobs.before-drain.jsonl')
            (job/'plan.json').rename(job/'plan.before-drain.json')
            count=0
            with manifest.with_suffix('.tmp').open('x') as f:
                for item in discover(roots):
                    f.write(json.dumps(item)+'\n');count+=1
            manifest.with_suffix('.tmp').replace(manifest)
            plan.update(jobs=count,inventory_refreshed_after_barrier=True)
            write(job/'plan.json',plan)
    readers=active_readers(roots)
    write(job/'active-readers.json',readers)
    if readers:
        raise ValueError('source files are still in use; migration has not started')
    # Only one storage migration owns a job. Never duplicate scientific requests.
    import fcntl
    with (job / '.migration.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stores = {}
        for r in roots:
            stores.setdefault(str(r.stat().st_dev), r / 'sampled-physics-50hz-v1')
        finished,counts,retired_hashes,preserved_folders=restore_completed(job,args.hz,roots)
        resumed_records=len(finished)
        start = time.monotonic()
        pending = {}
        executor=getattr(args,'executor','threads')
        if executor=='processes':
            import multiprocessing
            pool_class=concurrent.futures.ProcessPoolExecutor
            pool_options=dict(max_workers=args.workers,mp_context=multiprocessing.get_context('spawn'))
        else:
            pool_class=concurrent.futures.ThreadPoolExecutor
            pool_options=dict(max_workers=args.workers)
        with (job / 'results.jsonl').open('a', buffering=1) as results, manifest.open() as jobs:
            with pool_class(**pool_options) as pool:
                submitted=set()
                def replenish():
                    while len(pending) < args.workers:
                        line = next(jobs, None)
                        if line is None:
                            return
                        item = json.loads(line)
                        validate_scope(item,roots)
                        key=job_key(item)
                        if key in finished:continue
                        if key in submitted:raise ValueError('duplicate record in migration inventory')
                        submitted.add(key)
                        pending[pool.submit(process, item, args.hz, stores)] = item
                replenish()
                while pending:
                    ready, _ = concurrent.futures.wait(pending, timeout=5,
                        return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in ready:
                        item = pending.pop(future)
                        try:
                            r = future.result()
                            counts['completed'] += 1
                            counts['original_chunk_bytes'] += r.get('original_chunk_bytes', r.get('original_bytes', 0))
                            counts['retained_chunk_bytes'] += r.get('retained_chunk_bytes', r.get('retained_bytes', 0))
                            retired_hashes.update(e['sha256'] for e in r.get('original_chunks',[]))
                            results.write(json.dumps(dict(job=item, status='COMPLETE',
                                samples=r.get('recorded_samples'), source_samples=r.get('source_physics_steps', r.get('original_samples')),
                                **accounting(r))) + '\n')
                        except Exception as e:
                            counts['errors'] += 1
                            if item['kind']=='npz':preserved_folders.append(item['folder'])
                            results.write(json.dumps(dict(job=item, status='PRESERVED_ERROR', error=f'{type(e).__name__}: {e}')) + '\n')
                    write(job / 'status.json', dict(phase='MIGRATING', **counts, total=plan['jobs'],
                          active=len(pending), elapsed_s=time.monotonic() - start,
                          workers=args.workers,executor=executor,resumed_records=resumed_records,
                          newly_finished_this_attempt=counts['completed']+counts['errors']-resumed_records,
                          utc=datetime.now(timezone.utc).isoformat()))
                    replenish()
        final = dict(phase='COMPLETE' if not counts['errors'] else 'COMPLETE_WITH_PRESERVED_ERRORS',
                     **counts, total=plan['jobs'], utc=datetime.now(timezone.utc).isoformat(),
                     workers=args.workers,executor=executor,resumed_records=resumed_records,
                     original_results_unchanged=True, full_rate_reaudit_available=False)
        if args.barrier:
            retired=prune_retired_shared_chunks(roots,retired_hashes,preserved_folders)
            write(job/'retired-shared-chunks.json',retired)
            final['retired_shared_chunk_bytes']=sum(r['allocated_bytes'] for r in retired)
        write(job / 'status.json', final)
        return final


def main(args):
    if args.phase == 'status':
        print((args.job / 'status.json').read_text())
        return 0
    result=run(args)
    print(json.dumps(result, indent=2))
    return 2 if result.get('errors') else 0

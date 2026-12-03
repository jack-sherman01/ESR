"""Frozen source capsules, globally queued processes, and append-only evidence."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time

from .sampling import digest
from .spec import GROUPS

THREAD_ENV = {k:'1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS',
                              'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS')}


def read(path):return json.loads(Path(path).read_text())


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def interpreter_manifest(python):
    code="""import sys,json,platform,importlib.metadata as m
versions={}
for name in ('numpy','scipy','mujoco','torch','robosuite'):
 try:versions[name]=m.version(name)
 except m.PackageNotFoundError:versions[name]=None
print(json.dumps(dict(python=sys.version,platform=platform.platform(),packages=versions)))
"""
    result=subprocess.run([str(python),'-B','-c',code],capture_output=True,text=True,check=True,timeout=30)
    return json.loads(result.stdout) | dict(executable_sha256=sha(python))


def freeze_sources(root, project, *, source_overrides=None, extra_directories=()):
    root,project=Path(root),Path(project)
    source_overrides={str(k):Path(v) for k,v in (source_overrides or {}).items()}
    capsule=root/'source';capsule.mkdir()
    hashes={}
    for directory in ('esrb','experiments','configs','integrations','examples',*extra_directories):
        for p in sorted((project/directory).rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts or p.suffix in ('.pyc','.log'):
                continue
            relative=p.relative_to(project)
            target=capsule/relative;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source_overrides.get(str(relative),p),target);hashes[str(relative)]=sha(target)
    for name in ('pyproject.toml','README.md'):
        hashes[name]=sha(project/name);shutil.copyfile(project/name,capsule/name)
    name='docs/CONTROLLED_VALIDATION.md'
    if (project/name).is_file():
        (capsule/name).parent.mkdir(parents=True,exist_ok=True)
        hashes[name]=sha(project/name);shutil.copyfile(project/name,capsule/name)
    if set(source_overrides)-set(hashes):raise ValueError('source override is outside the frozen source catalog')
    write(root/'source-hashes.json',hashes)
    with tarfile.open(root/'source.tar.gz','w:gz') as archive:
        for name in hashes:archive.add(capsule/name,arcname=name,recursive=False)
    external=project/'.esr-local/aspire/checkout'
    if external.exists():
        link=capsule/'.esr-local/aspire/checkout';link.parent.mkdir(parents=True,exist_ok=True)
        link.symlink_to(external)
    dependencies={}
    for base in (external/'src/cap_harness',external/'third_party/robosuite/robosuite'):
        if base.exists():
            for p in sorted(base.rglob('*')):
                if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.log'):
                    dependencies[str(p)]=sha(p)
    write(root/'external-hashes.json',dependencies)
    return dict(source_sha256=digest(hashes),source_archive_sha256=sha(root/'source.tar.gz'),
                external_sha256=digest(dependencies),capsule=str(capsule))


def verify_sources(root):
    root=Path(root)
    for name,value in read(root/'source-hashes.json').items():
        if sha(root/'source'/name)!=value:raise ValueError('frozen source changed: '+name)
    for name,value in read(root/'external-hashes.json').items():
        if sha(name)!=value:raise ValueError('external simulator source changed: '+name)


def frozen_call(command,root,**kwargs):
    """Forward interruption before waiting for frozen coordinator cleanup."""
    import signal
    child=subprocess.Popen(command,start_new_session=True,**kwargs)
    try:return child.wait()
    except KeyboardInterrupt:
        receipt=Path(root)/'interruptions'/f'{child.pid}-{time.time_ns()}.json'
        value=dict(pid=child.pid,utc=datetime.now(timezone.utc).isoformat(),
            source=str(Path(__file__).resolve()),action='Forward SIGINT to frozen coordinator; allow detached-worker cleanup.')
        if child.poll() is None:child.send_signal(signal.SIGINT)
        forced=False
        try:code=child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            forced=True;child.terminate()
            try:code=child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();code=child.wait()
        write(receipt,value | dict(exit_code=code,forced=forced,
            status='FORCED_EXIT_REQUIRES_WORKER_AUDIT' if forced else 'COORDINATOR_EXITED_AFTER_INTERRUPT'))
        raise


class StorageGuard:
    def __init__(self,path,fraction=.8):self.path,self.fraction=Path(path),fraction
    def check(self,projected_bytes=0):
        free=shutil.disk_usage(self.path).free
        if projected_bytes>self.fraction*free or free<2*1024**3:
            raise ValueError(f'storage dispatch paused: projected {projected_bytes} bytes; '
                             f'available {free}; permitted fraction {self.fraction}')
        return dict(available_bytes=free,projected_bytes=projected_bytes,permitted_fraction=self.fraction)


class Executor:
    def __init__(self,root,protocol,workers=32,timeout=1800):
        if not 1<=workers<=128:raise ValueError('workers must be between 1 and 128')
        if not 0<timeout<float('inf'):raise ValueError('worker wall-clock allowance must be finite and positive')
        if protocol.get('worker_wall_timeout_s',timeout)!=timeout:
            raise ValueError('worker wall-clock allowance is frozen; use the recorded --episode-timeout')
        self.root=Path(root);self.protocol=protocol;self.workers=workers;self.timeout=timeout
        self.guard=StorageGuard(root);self.capsule=self.root/'source'
        self.actual=0;self.hits=0
        self._child_lock=threading.Lock();self._children=set();self._stopping=False

    def _terminal(self,value,request):
        if not isinstance(value,dict) or value.get('id')!=request['id'] or value.get('scene')!=request['scene']:return False
        schema=self.protocol.get('worker_terminal_schema')
        if schema and value.get('worker_terminal_schema')!=schema:return False
        if value.get('status') not in ('RECORDED','BLOCKED','TRAINED','CONSTRUCTED','CHECKED','DERIVED','READY'):return False
        if value['status']=='BLOCKED' and (value.get('measurement_label')!='UNKNOWN' or value.get('reference_label')!='UNKNOWN'):return False
        if value['status']=='RECORDED':
            labels=('PASS','VIOLATION','UNKNOWN')
            if (type(value.get('task_success')) is not bool or value.get('measurement_label') not in labels or
                value.get('reference_label') not in labels or value.get('comparison') not in ('PASS','FAIL','UNKNOWN') or
                value.get('program_sha256')!=request.get('program_sha256') or value.get('condition')!=request.get('condition')):return False
        return True

    def _blocked_terminal(self,request,error,**extra):
        return dict(id=request['id'],scene=request['scene'],status='BLOCKED',error=error,
            measurement_label='UNKNOWN',reference_label='UNKNOWN',program_sha256=request.get('program_sha256'),
            condition=request.get('condition'),worker_terminal_schema=self.protocol.get('worker_terminal_schema'),**extra)

    def _collect_terminal(self,request,exit_code):
        """Preserve an unfinished producer file before emitting UNKNOWN failure.

        A batch may finish one item before its process times out on the next;
        complete per-item envelopes remain valid independently of batch exit.
        """
        folder=Path(request['folder']);path=folder/'result.json';value=None
        try:value=read(path)
        except (OSError,ValueError):pass
        if self._terminal(value,request):return value
        partial={}
        if path.exists():
            target=folder/'unfinished-worker-result.json'
            if target.exists():raise ValueError('unfinished worker evidence already exists; no overwrite')
            shutil.copyfile(path,target)
            partial=dict(unfinished_worker_result=target.name,unfinished_worker_result_sha256=sha(target))
        return self._blocked_terminal(request,f'worker exit {exit_code}; no complete matching terminal envelope',**partial)

    def _archive_runtime(self,request):
        """Bind library diagnostic files after their owning process has exited."""
        folder=Path(request['folder'])
        runtime=Path(request.get('runtime_folder',folder.parent/'worker-runtime'/request['id']))
        if not runtime.exists():return None
        files={str(p.relative_to(runtime)):sha(p) for p in runtime.rglob('*') if p.is_file()}
        if files:shutil.copytree(runtime,folder/'runtime')
        return dict(directory=str(runtime),files_sha256=files)

    def _launch(self,*args,**kwargs):
        with self._child_lock:
            if self._stopping:raise RuntimeError('coordinator dispatch interrupted')
            child=subprocess.Popen(*args,**kwargs);self._children.add(child)
            return child

    def _wait(self,child):
        try:
            try:return child.wait(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(child.pid,signal.SIGKILL);child.wait();return -9
        finally:
            with self._child_lock:self._children.discard(child)

    def _stop_children(self):
        import signal
        with self._child_lock:
            self._stopping=True;children=list(self._children)
        for child in children:
            if child.poll() is None:
                try:os.killpg(child.pid,signal.SIGTERM)
                except ProcessLookupError:pass

    def request(self,scene,program,point,phase,**extra):
        if 'recording_hz' in self.protocol:
            if 'record_hz' in extra and extra['record_hz']!=self.protocol['recording_hz']:
                raise ValueError('request acquisition rate differs from frozen protocol')
            extra.setdefault('record_hz',self.protocol['recording_hz'])
        key=digest(dict(scene=scene,program=program,condition=point,phase=phase,extra=extra,
                        source=self.protocol['source_sha256']))
        return dict(id=key,scene=scene,program=program,program_sha256=program.get('sha256'),
                    condition=point,phase=phase,folder=str(self.root/'episodes'/phase/key),
                    runtime_folder=str(self.root/'worker-runtime'/key),
                    expected_runtime=self.protocol.get('runtimes',{}).get('aspire' if scene in GROUPS['aspire'] else 'selfbuilt'),**extra)

    def execute(self,request):
        from .spec import GROUPS
        folder=Path(request['folder']);result=folder/'result.json'
        request_file=self.root/'requests'/f'{request["id"]}.json'
        if result.exists():
            if not request_file.exists() or read(request_file)!=request:
                raise ValueError('cached result request binding mismatch')
            manifest=folder/'file-hashes.json'
            if not manifest.exists() or any(not (folder/p).is_file() or sha(folder/p)!=value
                                           for p,value in read(manifest).items()):
                raise ValueError('cached evidence is incomplete or has changed')
            value=read(result)
            if not self._terminal(value,request):
                return self._blocked_terminal(request,'cached attempt has no complete terminal envelope; evidence retained',cache_hit=True)
            return value | {'cache_hit':True}
        if folder.exists():
            # An incomplete attempt is retained, never silently retried in place.
            return dict(id=request['id'],scene=request['scene'],status='BLOCKED',
                        error='incomplete prior attempt; retain evidence and start a new revision',
                        reference_label='UNKNOWN',measurement_label='UNKNOWN')
        self.guard.check()
        write(request_file,request);folder.parent.mkdir(parents=True,exist_ok=True)
        native=request['scene'] in GROUPS['aspire']
        python=self.protocol['interpreters']['aspire' if native else 'selfbuilt']
        env=os.environ.copy();env.update(THREAD_ENV)
        env.update(PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='osmesa',ESR_PROJECT_ROOT=str(self.capsule))
        external=Path(self.protocol['project_root'])/'.esr-local/aspire/checkout'
        env['PYTHONPATH']=os.pathsep.join(map(str,(self.capsule,external/'src',external/'third_party/robosuite'))) if native else str(self.capsule)
        log=self.root/'logs'/f'{request["id"]}.log';log.parent.mkdir(exist_ok=True)
        started=time.monotonic()
        try:
            with log.open('w') as stream:
                child=self._launch([python,'-B','-m','esrb.controlled.worker',str(request_file)],
                                       cwd=self.capsule,env=env,stdout=stream,stderr=subprocess.STDOUT,
                                       start_new_session=True)
                write(log.with_suffix('.pid.json'),dict(pid=child.pid,request=request['id'],
                                                       started_utc=datetime.now(timezone.utc).isoformat()))
                code=self._wait(child)
            folder.mkdir(parents=True,exist_ok=True)
            value=self._collect_terminal(request,code)
            value['runtime_diagnostics']=self._archive_runtime(request)
            value.update(exit_code=code,coordinator_wall_s=time.monotonic()-started,
                         request_sha256=sha(request_file),source_sha256=self.protocol['source_sha256'])
            value['bytes']=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
            write(result,value)
            # Bind raw evidence without trusting filenames or a nominal seed alone.
            write(folder/'file-hashes.json',{str(p.relative_to(folder)):sha(p) for p in folder.rglob('*')
                                            if p.is_file() and p.name!='file-hashes.json'})
            return value | {'cache_hit':False}
        except OSError as error:
            folder.mkdir(parents=True,exist_ok=True)
            value=dict(id=request['id'],scene=request['scene'],status='BLOCKED',error=str(error),
                       reference_label='UNKNOWN',measurement_label='UNKNOWN')
            write(result,value)
            write(folder/'file-hashes.json',{p.name:sha(p) for p in folder.iterdir() if p.is_file() and p.name!='file-hashes.json'})
            return value

    def execute_batch(self,requests):
        """Amortize interpreter startup for short numerical jobs only.

        Replays never use this path. Each episode still owns an immutable
        request, reset, trajectory, and result. One failed episode does not
        hide the remaining attempted requests.
        """
        if any(r['scene'] not in GROUPS['analytic'] or r['phase']=='replay' for r in requests):
            raise ValueError('batching is restricted to numerical non-replay episodes')
        cached={};fresh=[]
        for request in requests:
            folder=Path(request['folder'])
            if folder.exists():cached[request['id']]=self.execute(request)
            else:
                self.guard.check();write(self.root/'requests'/f'{request["id"]}.json',request)
                folder.parent.mkdir(parents=True,exist_ok=True);fresh.append(request)
        if fresh:
            batch_id=digest([r['id'] for r in fresh]);batch_file=self.root/'requests'/'batches'/f'{batch_id}.json'
            write(batch_file,fresh)
            env=os.environ.copy();env.update(THREAD_ENV)
            env.update(PYTHONDONTWRITEBYTECODE='1',MUJOCO_GL='osmesa',ESR_PROJECT_ROOT=str(self.capsule),PYTHONPATH=str(self.capsule))
            log=self.root/'logs'/f'batch-{batch_id}.log';log.parent.mkdir(exist_ok=True)
            started=time.monotonic()
            try:
                with log.open('w') as stream:
                    child=self._launch([self.protocol['interpreters']['selfbuilt'],'-B','-m','esrb.controlled.worker',str(batch_file)],
                                           cwd=self.capsule,env=env,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    write(log.with_suffix('.pid.json'),dict(pid=child.pid,requests=[r['id'] for r in fresh]))
                    code=self._wait(child)
            except OSError as error:
                code=-1;log.write_text(str(error))
            for request in fresh:
                folder=Path(request['folder']);folder.mkdir(parents=True,exist_ok=True);result=folder/'result.json'
                value=self._collect_terminal(request,code)
                value['runtime_diagnostics']=self._archive_runtime(request)
                value.update(exit_code=code,request_sha256=sha(self.root/'requests'/f'{request["id"]}.json'),
                             source_sha256=self.protocol['source_sha256'],batch_id=batch_id,batch_wall_s=time.monotonic()-started,
                             coordinator_wall_s=value.get('wall_s',0.),log=str(log))
                value['bytes']=sum(p.stat().st_size for p in folder.rglob('*') if p.is_file())
                write(result,value)
                write(folder/'file-hashes.json',{str(p.relative_to(folder)):sha(p) for p in folder.rglob('*')
                                                if p.is_file() and p.name!='file-hashes.json'})
                cached[request['id']]=value | {'cache_hit':False}
        return [cached[r['id']] for r in requests]

    def run(self,requests,phase):
        if (self.root/'source-hashes.json').exists():verify_sources(self.root)
        requests=list(requests);started=time.monotonic();results=[]
        jobs=[];numerical=[]
        for request in requests:
            if (request['scene'] in GROUPS['analytic'] and phase!='replay' and not phase.startswith('profile-') and
                    request.get('operation') not in ('train','import-training','update','bounds')):
                numerical.append(request)
            else:jobs.append([request])
        jobs.extend(numerical[i:i+32] for i in range(0,len(numerical),32))
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            iterator=iter(jobs);pending={}
            def replenish():
                while len(pending)<self.workers:
                    try:job=next(iterator)
                    except StopIteration:return
                    self.guard.check()
                    if len(job)==1:pending[pool.submit(self.execute,job[0])]=False
                    else:pending[pool.submit(self.execute_batch,job)]=True
            try:
                replenish()
                while pending:
                    ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
                    for future in ready:
                        batch=pending.pop(future)
                        if batch:results.extend(future.result())
                        else:results.append(future.result())
                        write(self.root/'progress.json',dict(phase=phase,completed=len(results),total=len(requests),
                              pending=len(pending),workers=self.workers,elapsed_s=time.monotonic()-started,
                              updated_utc=datetime.now(timezone.utc).isoformat()))
                    replenish()
            except BaseException:
                self._stop_children()
                for future in pending:future.cancel()
                raise
        ordered={r['id']:r for r in results}
        results=[ordered[r['id']] for r in requests]
        if (self.root/'source-hashes.json').exists():verify_sources(self.root)
        write(self.root/'phases'/f'{phase}.json',dict(phase=phase,results=results,
                                                   wall_s=time.monotonic()-started,workers=self.workers))
        return results

"""New-process-only single-core CPU leases; never change a live worker.

The simulator, model, timestep, seeds and program remain the frozen originals.
Auxiliary compiler/renderer threads inherit one CPU, preventing nested active
CPU oversubscription without altering compiler/physics flags. The lease FD is
inherited across exec so an orphaned worker cannot lose its CPU reservation.
"""
from pathlib import Path
from datetime import datetime,timezone
import fcntl,json,os,shutil,time
from esrb.controlled.phased_storage import PhaseExecutor as BaseExecutor
from esrb.controlled.execution import read,write,sha


class PhaseExecutor(BaseExecutor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.resources=read(self.root/'cold-worker-resource-manifest.json')
        assert self.resources['source_sha256']==self.protocol['source_sha256']
        assert self.resources['implementation_sha256']==sha(__file__)
        self.cpu_ids=self.resources['cpu_ids'];assert self.cpu_ids
        self.leases={};self.lease_dir=self.handoff/'cpu-leases-v1';self.lease_dir.mkdir(exist_ok=True)
        if not shutil.which('taskset'):raise ValueError('cold single-core worker launcher requires taskset')

    def _launch(self,command,*args,**kwargs):
        handle=None;cpu=None
        while handle is None:
            with self._child_lock:
                if self._stopping:raise RuntimeError('cold dispatch stopped before worker launch')
            for candidate in self.cpu_ids:
                f=(self.lease_dir/(str(candidate)+'.lock')).open('a+b')
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:f.close();continue
                handle=f;cpu=candidate;break
            if handle is None:time.sleep(.05)
        env=dict(kwargs.get('env',os.environ));env.update(LP_NUM_THREADS='1')
        kwargs['env']=env;kwargs['pass_fds']=tuple(kwargs.get('pass_fds',()))+(handle.fileno(),)
        try:
            child=super()._launch([shutil.which('taskset'),'-c',str(cpu),*command],*args,**kwargs)
            self.leases[child.pid]=handle
            observed=[]
            for _ in range(200):
                try:observed=sorted(os.sched_getaffinity(child.pid))
                except ProcessLookupError:break
                if observed==[cpu]:break
                time.sleep(.005)
            request=Path(command[-1]);directory=self.root/'worker-resource-records';directory.mkdir(exist_ok=True)
            record=dict(utc=datetime.now(timezone.utc).isoformat(),pid=child.pid,request_id=request.stem,
                request_sha256=sha(request),assigned_cpu=cpu,observed_cold_start_affinity=observed,
                lease_fd_inherited=True,implementation_sha256=sha(__file__),resource_manifest_sha256=sha(self.root/'cold-worker-resource-manifest.json'),
                named_thread_limits={k:env.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','TORCH_NUM_THREADS','LP_NUM_THREADS')},
                scope='Affinity applied by taskset before Python/physics starts; no running worker modified. Any auxiliary threads can run on only this CPU. Simulator source/model/steps/seeds/budgets unchanged.')
            with (directory/(request.stem+'.json')).open('x') as f:json.dump(record,f,indent=2)
            return child
        except BaseException:
            if 'child' not in locals():handle.close()
            raise

    def _wait(self,child):
        try:return super()._wait(child)
        finally:
            handle=self.leases.pop(child.pid,None)
            if handle is not None:handle.close()

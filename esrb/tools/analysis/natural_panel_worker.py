"""Isolated frozen execution and audit worker. Invoked explicitly by natural-panel."""
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    action, root, jid, folder, runtime = sys.argv[1:]
    root, folder, runtime = Path(root), Path(folder), Path(runtime)
    sys.path.insert(0,str(runtime))
    from esrb.runtime.io import read, save, digest, fingerprint
    if action=='execute':
        started=time.monotonic()
        from esrb.backends.aspire.episodes.natural import execute
        execute(folder/'request.json')
        raw=read(folder/'execution/result.json')
        job=next(j for j in read(root/'jobs.json')['jobs'] if j['id']==jid)
        prog=read(root/'programs.json')[job['program_id']]
        config=read(root/'configs.json')[prog['config']]
        from esrb.tools.analysis.natural_panel_identity import expected_identity
        expected=expected_identity(root,job,config)
        if raw.get('seed')!=job['seed'] or raw.get('program_sha256')!=prog['program_sha256']:
            raise ValueError('Native result/job identity mismatch')
        if raw.get('status')=='INFRASTRUCTURE_ERROR':
            save(folder/'receipt.json',{'job_id':jid,'status':'INFRASTRUCTURE_ERROR','retryable':True,'error':raw.get('error')});return
        if (raw.get('initial_state_id') is None or digest(folder/'execution/model.xml')!=expected['model_sha256']):
            save(folder/'receipt.json',{'job_id':jid,'status':'INITIAL_STATE_MISMATCH','audit_status':'UNKNOWN',
                'retryable':False,'task_qualified':False,'wall_seconds':time.monotonic()-started,
                'error':'Missing initial identity or frozen model mismatch'});return
        import numpy as np
        actual=fingerprint({'model':digest(folder/'execution/model.xml'),
            'state':np.load(folder/'execution/initial_state.npy',allow_pickle=False).tolist()})
        identity=read(folder/'execution/initial_identity.json')
        if (actual!=raw['initial_state_id'] or identity['initial_state_id']!=actual or identity['seed']!=job['seed']
                or expected['initial_state_id'] not in (None,actual)):
            save(folder/'receipt.json',{'job_id':jid,'status':'INITIAL_STATE_MISMATCH','audit_status':'UNKNOWN',
                'retryable':False,'task_qualified':False,'wall_seconds':time.monotonic()-started});return
        env=read(folder/'execution/environment.json')
        item={'id':jid,'task':prog['task'],'chain':prog['chain'],'version':prog['version'],'seed':job['seed'],
            'parent_version':None,'task_accepted':False,'execution':str(folder/'execution'),
            'program_sha256':prog['program_sha256'],'result_sha256':digest(folder/'execution/result.json'),
            'initial_state_id':raw['initial_state_id'],'model_sha256':digest(folder/'execution/model.xml'),
            'task_qualified':raw.get('task_qualified',False),
            'episode_source_sha256':env.get('episode_source_sha256'),'capture_source_sha256':env.get('capture_source_sha256')}
        save(folder/'item.json',item)
        # The audit interpreter differs from the frozen simulator interpreter, as in the original audit.
        command=[read(root/'audit-interpreter.json')['python'],'-B',str(root/'worker.py'),
                 'audit',str(root),jid,str(folder),str(root/'audit-runtime')]
        subprocess.run(command,check=True)
        audit=read(folder/'audit.json')
        save(folder/'receipt.json',{'job_id':jid,'status':'RECORDED','retryable':False,
            'audit_status':audit['audit_status'],'predicates':audit['predicates'],
            'task_qualified':raw.get('task_qualified',False),'program_ok':raw.get('program_ok'),
            'native_task_success':raw.get('native_task_success'),'control_steps':raw.get('control_steps'),
            'wall_seconds':time.monotonic()-started,'initial_state_id':raw['initial_state_id'],
            'model_sha256':item['model_sha256'],'program_sha256':prog['program_sha256'],
            'execution':str(folder/'execution'),'audit_file':str(folder/'audit.json'),
            'audit_sha256':digest(folder/'audit.json'),'native_result_sha256':item['result_sha256'],
            'execution_evidence_status':audit.get('execution_evidence_status'),
            'coverage_complete':audit.get('coverage_complete',False)})
    elif action=='audit':
        from esrb.detection.natural_audit import audit_episode as base
        from esrb.detection.natural_audit_extended import audit_episode as extended
        from esrb.detection.nut_evidence import execution_evidence
        item=read(folder/'item.json');rules=read(root/'rules.json')
        old=base(item,rules);save(folder/'base-audit.json',old)
        new=extended(dict(item,base_audit_file=str(folder/'base-audit.json'),base_audit_sha256=digest(folder/'base-audit.json')),rules)
        raw=read(folder/'execution/result.json')
        # An unavailable extended assessment cannot erase a valid base witness.
        if old['audit_status']=='VIOLATION' and new['audit_status']!='VIOLATION':
            new['predicates'].update({k:v for k,v in old['predicates'].items() if v=='VIOLATION'})
            new['audit_status']='VIOLATION'
            new['events']=old.get('events',[])+new.get('events',[])
        new.update(control_steps=raw.get('control_steps'),task_qualified=raw.get('task_qualified',False))
        state,reason=execution_evidence(new,raw,raw.get('capture',{}),read(root/'execution-definitions.json'))
        new.update(execution_evidence_status=state,execution_reason=reason)
        if state=='NOT_EVALUATED_NO_EXECUTION' and new['audit_status']!='VIOLATION':new.update(audit_status='NOT_EVALUATED',coverage_complete=False)
        elif state!='COMPLETE_DYNAMIC_TRACE' and new['audit_status']!='VIOLATION':new['audit_status']='UNKNOWN'
        save(folder/'audit.json',new)
        if read(root/'protocol.json').get('permanent_trajectory_hz') == 50:
            from esrb.tools.analysis.natural_panel_retention import retain
            retain(folder/'execution', new, 50)
    else:raise ValueError('Unknown worker action')


if __name__=='__main__':main()

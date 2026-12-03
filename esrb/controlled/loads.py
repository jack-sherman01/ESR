"""Apply declared physical load strengths when a recorder callback is attached."""


def scaled_recorder(recorder_type, program, model_store=None, *, record_hz=None):
    class LoadRecorder(recorder_type):
        def __init__(self,*args,**kwargs):
            if model_store is not None:kwargs['model_store']=model_store
            kwargs.setdefault('record_hz',record_hz)
            super().__init__(*args,**kwargs)

        @property
        def forcing(self):
            return self._controlled_forcing

        @forcing.setter
        def forcing(self, callback):
            # Collectors attach their callback inside the recording context.
            # Wrapping __enter__ misses it and silently leaves the base 20 N.
            if callback is None or program['case'] not in ('overload','eccentric_torque'):
                self._controlled_forcing=callback
                return
            scale=float(program.get('fixture_force_n',20.))/20.
            def apply(model,data):
                objects=self.roles['objects']
                # A multi-part collector can switch the active body. Remove
                # only this fixture's old object loads before applying its
                # current input, so old strengths cannot compound each step.
                data.xfrc_applied[objects]=0.
                callback(model,data)
                data.xfrc_applied[objects]*=scale
            self._controlled_forcing=apply
    return LoadRecorder


def receipt(folder, program):
    import json
    from pathlib import Path
    import numpy as np
    from esrb.measurement.evidence import ObservationGrid
    raw=Path(folder)/'raw'
    bodies=json.loads((raw/'geometry.json').read_text())['roles']['objects']
    actions=json.loads((Path(folder)/'actions.json').read_text())
    active={a['step']:bool(a['intervention']) for a in actions}
    expected=float(program.get('fixture_force_n',20.))
    lever=np.asarray(program.get('fixture_lever_arm_m',[.05,0.,0.]),dtype=float)
    if lever.shape!=(3,) or not np.isfinite(lever).all():raise ValueError('invalid declared fixture lever arm')
    expected_torque=float(np.linalg.norm(np.cross(lever,[0.,0.,-expected]))) if program['case']=='eccentric_torque' else 0.
    force=torque=0.;active_steps=0;invalid_steps=0
    grid=ObservationGrid(raw)
    for batch in grid.chunks():
        loads=batch['start_xfrc_applied'][:,bodies]
        forces=np.linalg.norm(loads[:,:,:3],axis=2).sum(axis=1)
        torques=np.linalg.norm(loads[:,:,3:],axis=2).sum(axis=1)
        declared=np.array([active.get(int(c),False) for c in batch['control']])
        active_steps+=int(declared.sum())
        invalid_steps+=int(np.count_nonzero((abs(forces-declared*expected)>1e-9)|
            (abs(torques-declared*expected_torque)>1e-9)))
        force=max(force,float(forces.max()));torque=max(torque,float(torques.max()))
    valid=active_steps>0 and invalid_steps==0
    return dict(schema='controlled-applied-wrench-receipt/1',status='PASS' if valid else 'FAIL',bodies=bodies,expected_force_n=expected,
        actual_force_n=force,expected_torque_nm=expected_torque,actual_torque_nm=torque,
        declared_lever_arm_m=lever.tolist(),
        active_physics_steps=active_steps,invalid_physics_steps=invalid_steps,
        active_observed_samples=active_steps,invalid_observed_samples=invalid_steps,
        complete_integration_coverage=not grid.sampled,
        observation=grid.metadata(),
        source='Recorded observation-grid applied world wrench; no event labels consumed.')

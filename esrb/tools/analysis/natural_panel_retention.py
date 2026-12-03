"""Keep 50 Hz trajectories after frozen full-rate audit, plus event witnesses."""
from pathlib import Path
import numpy as np

from esrb.runtime.io import read, save, digest
from esrb.measurement.retention import compact
from esrb.measurement.npz_storage import save_solid_npz


def retain(execution, audit, hz=50):
    execution = Path(execution)
    physics = execution / 'physics'
    marker = physics / 'retention.json'
    if marker.exists():
        return compact(physics, hz)
    summary = read(physics / 'summary.json')
    events = audit.get('events', [])
    # Full-rate samples at witnessed events survive separately from the regular
    # trajectory. They are selected evidence, not a second 500 Hz trajectory.
    wanted = set()
    for event in events:
        for key in ['physics_index', 'loss_physics_index', 'peak_physics_index',
                    'peak_moment_physics_index', 'start_physics_index']:
            if isinstance(event.get(key), int):
                wanted.add(event[key])
        if isinstance(event.get('end_physics_index_exclusive'), int):
            wanted.add(event['end_physics_index_exclusive'] - 1)
    arrays, provenance, offset = [], [], 0
    for entry in summary['chunks']:
        indices = sorted(i - offset for i in wanted if offset <= i < offset + entry['steps'])
        if indices:
            path = physics / entry['file']
            with np.load(path, allow_pickle=False) as chunk:
                for i in indices:
                    a, b = chunk['contact_offsets'][i:i+2]
                    arrays.append({k: chunk[k][i].copy() for k in chunk.files
                                   if k not in ['contacts', 'contact_offsets']})
                    arrays[-1]['contacts'] = chunk['contacts'][a:b].copy()
                    provenance.append(dict(source_chunk=entry['file'], source_chunk_sha256=digest(path),
                                           local_sample=i, source_physics_index=offset+i))
        offset += entry['steps']
    witness = execution / 'event-witnesses.npz.xz'
    if arrays:
        values = {k: np.stack([a[k] for a in arrays]) for k in arrays[0] if k != 'contacts'}
        values['contacts'] = np.concatenate([a['contacts'] for a in arrays])
        values['contact_offsets'] = np.r_[0, np.cumsum([len(a['contacts']) for a in arrays])].astype(np.int64)
        save_solid_npz(witness, **values)
    save(execution / 'event-witnesses.json', dict(schema='natural-panel-event-witnesses/1',
         events=events, samples=provenance, arrays_file=witness.name if arrays else None,
         arrays_sha256=digest(witness) if arrays else None,
         scope='Selected full-rate event samples; 50 Hz regular trajectory; not a complete full-rate replay'))
    return compact(physics, hz)

"""Explicit, lossy 50 Hz retention of previously audited physical evidence.

Simulation timesteps, actions, original results and decisions are not changed.
Sparse records are never presented as continuous integration-step evidence.
"""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

SCHEMA = 'physics-retention/1'
LIMITATION = ('Point samples omit intervening integration states and contacts. '
              'Original full-rate audit results are retained historical results, '
              'not revalidated from this reduced trajectory.')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def stride_for(dt, hz):
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(hz) or hz <= 0:
        raise ValueError('positive finite timestep and retention frequency required')
    if dt * hz >= 1 - 1e-9:
        return 1
    stride = round(1 / (dt * hz))
    if not math.isclose(stride * dt * hz, 1, rel_tol=1e-7):
        raise ValueError('retention period must be an integer number of physical steps')
    return stride


def decode(path):
    import numpy as np
    from .npz_storage import load_npz
    with load_npz(path) as data:
        encoding = json.loads(str(data['_encoding'])) if '_encoding' in data else {}
        arrays = {k: data[k] for k in data.files if k != '_encoding'}
    for key, shape in encoding.items():
        bits = np.bitwise_xor.accumulate(arrays[key].T, axis=0)
        arrays[key] = np.ascontiguousarray(bits).view(np.float64).reshape(shape)
    return arrays


def encode(path, arrays):
    import numpy as np
    from .npz_storage import save_solid_npz
    packed = dict(arrays)
    encoding = {}
    for key, a in arrays.items():
        if a.dtype == np.float64 and a.size:
            bits = np.ascontiguousarray(a).view(np.uint64).reshape(len(a), -1)
            delta = bits.copy()
            delta[1:] = bits[1:] ^ bits[:-1]
            packed[key] = np.ascontiguousarray(delta.T)
            encoding[key] = list(a.shape)
    packed['_encoding'] = np.array(json.dumps(encoding))
    save_solid_npz(path, **packed)


def select(arrays, offset, stride):
    """Select on the global integration grid, rebuilding ragged contact offsets."""
    import numpy as np
    n = len(arrays['time'])
    indices = np.arange(n)[(np.arange(n) + offset) % stride == 0]
    result = {}
    for key, a in arrays.items():
        if key in ('contacts', 'contact_range', 'contact_offsets', 'source_physics_index'):
            continue
        if a.ndim == 0 or len(a) != n:
            raise ValueError(f'inconsistent frame count for {key}; defective fixture is preserved')
        result[key] = a[indices]
    contacts = arrays['contacts']
    if 'contact_range' in arrays:
        ranges = arrays['contact_range']
        if ranges.shape != (n, 2):
            raise ValueError('invalid contact ranges')
    elif 'contact_offsets' in arrays:
        offsets = arrays['contact_offsets']
        if offsets.shape != (n + 1,):
            raise ValueError('invalid contact offsets')
        ranges = np.stack((offsets[:-1], offsets[1:]), axis=1)
    else:
        raise ValueError('contact-frame mapping is unavailable')
    if np.any(ranges < 0) or np.any(ranges[:, 1] < ranges[:, 0]) or np.any(ranges > len(contacts)):
        raise ValueError('contact range exceeds recorded contacts')
    pieces = [contacts[int(ranges[i, 0]):int(ranges[i, 1])] for i in indices]
    result['contacts'] = np.concatenate(pieces) if pieces else contacts[:0]
    sizes = np.array([len(a) for a in pieces], dtype=np.int64)
    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    if 'contact_range' in arrays:
        result['contact_range'] = np.stack((offsets[:-1], offsets[1:]), axis=1)
    else:
        result['contact_offsets'] = offsets
    result['source_physics_index'] = (indices + offset).astype(np.int64)
    return result


def same_arrays(expected, actual):
    import numpy as np
    return expected.keys() == actual.keys() and all(
        expected[k].dtype == actual[k].dtype and expected[k].shape == actual[k].shape
        and np.ascontiguousarray(expected[k]).tobytes() == np.ascontiguousarray(actual[k]).tobytes()
        for k in expected)


def sampled_chunks(folder, verify=True):
    """Read sparse trajectories explicitly; never use them as 500 Hz evidence."""
    folder = Path(folder)
    marker = json.loads((folder / 'retention.json').read_text())
    if marker.get('schema') != SCHEMA or marker.get('state') != 'COMPLETE':
        raise ValueError('retention transaction is incomplete')
    for entry in marker['chunks']:
        p = folder / entry['file']
        if verify and sha(p) != entry['sha256']:
            raise ValueError('sampled chunk hash mismatch')
        yield decode(p)


def _finish_deletion(folder, receipt):
    """Idempotent commit tail; never delete a changed or unlisted source file."""
    for entry in receipt['chunks']:
        if sha(folder / entry['file']) != entry['sha256']:
            raise ValueError('retained chunk failed commit verification')
    for name, update in receipt['metadata_updates'].items():
        p = folder / name
        current = json.loads(p.read_text())
        if current != update['value']:
            if sha(p) != update['original_sha256']:
                raise ValueError('sampling metadata changed concurrently')
            write(p, update['value'])
    for entry in receipt['original_chunks']:
        p = folder / entry['file']
        if p.exists():
            if sha(p) != entry['sha256']:
                raise ValueError(f'original changed during retention: {p}')
            p.unlink()
    receipt['state'] = 'COMPLETE'
    write(folder / 'retention.json', receipt)
    return receipt


def compact(folder, hz=50, *, store=None):
    """Verify a whole episode before atomically committing and deleting originals.

    The caller must own a quiescence barrier for any old readers/coordinators.
    Result files and their original seals are preserved, not silently rewritten.
    """
    folder = Path(folder)
    marker = folder / 'retention.json'
    if marker.exists():
        receipt = json.loads(marker.read_text())
        if receipt.get('schema') != SCHEMA or receipt['target_hz'] != hz:
            raise ValueError('different retention operation already exists')
        if receipt['state'] == 'COMPLETE':
            # A retry verifies the live retained files rather than trusting a flag.
            for _ in sampled_chunks(folder):
                pass
            return receipt
        if receipt['state'] == 'COMMITTED':
            for e in receipt['chunks']:
                if sha(folder / e['file']) != e['sha256']:
                    raise ValueError('unverified retained chunk')
            return _finish_deletion(folder, receipt)
        raise ValueError('unknown retention transaction state')
    manifest_path = folder / 'manifest.json'
    natural = not manifest_path.exists()
    metadata = json.loads((folder / ('schema.json' if natural else 'manifest.json')).read_text())
    if natural:
        if metadata.get('schema') != 'esrb.raw_physics/1':
            raise ValueError('unsupported native physics schema')
        summary = json.loads((folder / 'summary.json').read_text())
        entries = summary['chunks']
        dt = metadata['physics_timestep_s']
    else:
        if not str(metadata.get('schema', '')).startswith('passive-physics/'):
            raise ValueError('unsupported passive physics schema')
        summary = None
        entries = metadata['chunks']
        dt = metadata['physics_dt_s']
    stride = stride_for(dt, hz)
    if stride == 1:
        return dict(state='ALREADY_AT_OR_BELOW_TARGET', target_hz=hz, physics_dt_s=dt)
    store = Path(store) if store else None
    if store:
        store.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.sampling50-', dir=folder))
    original = []
    output = []
    frames = samples = before_bytes = after_bytes = 0
    try:
        for index, entry in enumerate(entries):
            name = entry['file']
            if Path(name).name != name:
                raise ValueError('source chunk must be an episode-local filename')
            p = folder / name
            digest = sha(p)
            if entry.get('sha256') and digest != entry['sha256']:
                raise ValueError('source chunk hash mismatch')
            arrays = decode(p)
            n = len(arrays['time'])
            if n != entry['steps']:
                raise ValueError('source frame count mismatch')
            subset = select(arrays, frames, stride)
            original.append(dict(file=name, sha256=digest, steps=n, bytes=p.stat().st_size))
            before_bytes += p.stat().st_size
            if len(subset['time']):
                target = temporary / f'sampled-{index:05d}.npz.xz'
                encode(target, subset)
                if not same_arrays(subset, decode(target)):
                    raise ValueError('sampled values or contact mapping changed')
                h = sha(target)
                output.append(dict(file=target.name, sha256=h, steps=len(subset['time']), bytes=target.stat().st_size))
                samples += len(subset['time'])
                after_bytes += target.stat().st_size
            frames += n
        expected = summary['steps'] if natural else metadata['physics_steps']
        if frames != expected:
            raise ValueError('episode frame coverage mismatch; original is preserved')
        receipt = dict(schema=SCHEMA, state='COMMITTED', target_hz=hz,
                       recorded_hz=1 / (dt * stride), physics_dt_s=dt,
                       stride=stride, source_physics_steps=frames, recorded_samples=samples,
                       selection='First physical interval of each global sampling window; no interpolation.',
                       old_schema=metadata['schema'], original_chunks=original, chunks=output,
                       original_chunk_bytes=before_bytes, retained_chunk_bytes=after_bytes,
                       original_results_unchanged=True, full_rate_reaudit_available=False,
                       limitation=LIMITATION)
        updated = metadata | dict(schema=metadata['schema'].split('/')[0] + '-sampled/1',
                                  recording_hz=receipt['recorded_hz'], recorded_samples=samples,
                                  original_physics_steps=frames, full_rate_reaudit_available=False,
                                  retention_manifest='retention.json', chunks=output)
        metadata_name = 'schema.json' if natural else 'manifest.json'
        receipt['metadata_updates'] = {metadata_name: dict(original_sha256=sha(folder / metadata_name), value=updated)}
        if natural:
            receipt['metadata_updates']['summary.json'] = dict(original_sha256=sha(folder / 'summary.json'),
                value=summary | dict(schema='esrb.raw_capture_summary-sampled/1',
                    steps=samples, original_physics_steps=frames, recording_hz=receipt['recorded_hz'],
                    original_coverage_complete=summary.get('coverage_complete'),
                    coverage_complete=False, sampling_complete=True,
                    full_rate_reaudit_available=False, chunks=output))
        # Archive the exact old sampling metadata before committing new paths.
        old = dict(metadata=metadata, summary=summary)
        with gzip.open(temporary / 'original-sampling-metadata.json.gz', 'wt') as stream:
            json.dump(old, stream, allow_nan=False)
        if (folder.parent / 'file-hashes.json').exists():
            receipt['original_episode_seal_sha256'] = sha(folder.parent / 'file-hashes.json')
        for e in output:
            p = temporary / e['file']
            if store:
                shared = store / (e['sha256'] + '.npz.xz')
                try:
                    os.link(p, shared)
                except FileExistsError:
                    if sha(shared) != e['sha256']:
                        raise ValueError('shared sampled chunk identity mismatch')
                p.unlink()
                os.link(shared, p)
            p.replace(folder / e['file'])
        (temporary / 'original-sampling-metadata.json.gz').replace(folder / 'original-sampling-metadata.json.gz')
        # Presence of this marker makes new full-rate readers reject the sparse view.
        write(marker, receipt)
        return _finish_deletion(folder, receipt)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)

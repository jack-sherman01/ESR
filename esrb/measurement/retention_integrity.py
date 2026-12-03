"""Verify original sealed results alongside explicitly reduced raw retention.

This verifies integrity and lineage, not missing full-rate physical events.
Unlisted missing or changed files remain errors, including original results.
"""
import gzip
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def local(folder, name):
    """Evidence paths cannot escape their owning directory."""
    p = Path(name)
    if p.is_absolute() or '..' in p.parts:
        raise ValueError('nonlocal evidence path')
    return folder / p


def verify_episode(folder):
    folder = Path(folder)
    seal = folder / 'file-hashes.json'
    original = read(seal)
    replacements = {}
    removed = {}
    retained = []
    # Only a declared raw retention transaction may amend the original layout.
    for marker in folder.glob('**/retention.json'):
        raw = marker.parent
        receipt = read(marker)
        if (receipt.get('schema') != 'physics-retention/1'
                or receipt.get('state') != 'COMPLETE'
                or receipt.get('target_hz') != 50
                or receipt.get('original_episode_seal_sha256') != sha(seal)
                or receipt.get('original_results_unchanged') is not True
                or receipt.get('full_rate_reaudit_available') is not False):
            raise ValueError('invalid retention/seal binding: ' + str(marker))
        prefix = raw.relative_to(folder)
        for item in receipt['original_chunks']:
            name = str(prefix / item['file'])
            local(raw, item['file'])
            if original.get(name) != item['sha256']:
                raise ValueError('original chunk identity differs: ' + name)
            removed[name] = item['sha256']
        for name, update in receipt['metadata_updates'].items():
            key = str(prefix / name)
            if original.get(key) != update['original_sha256']:
                raise ValueError('original metadata identity differs: ' + key)
            if read(local(raw, name)) != update['value']:
                raise ValueError('retained metadata differs: ' + key)
            replacements[key] = update['original_sha256']
        with gzip.open(raw / 'original-sampling-metadata.json.gz', 'rt') as f:
            archived = json.load(f)
        old = archived['metadata']
        # Passive metadata was originally emitted by recording.write: indent=2.
        # The receipt binds the old serialized SHA; the archive also binds the
        # old chunk order and frame count without claiming raw re-observation.
        entries = old['chunks'] if 'chunks' in old else archived['summary']['chunks']
        if [(x['file'], x['sha256'], x['steps']) for x in entries] != [
                (x['file'], x['sha256'], x['steps']) for x in receipt['original_chunks']]:
            raise ValueError('archived source chunk map differs')
        if sum(x['steps'] for x in entries) != receipt['source_physics_steps']:
            raise ValueError('source frame coverage differs')
        if sum(x['steps'] for x in receipt['chunks']) != receipt['recorded_samples']:
            raise ValueError('retained frame coverage differs')
        for item in receipt['chunks']:
            p = local(raw, item['file'])
            if p.stat().st_size != item['bytes'] or sha(p) != item['sha256']:
                raise ValueError('retained chunk differs: ' + str(p))
        metadata = receipt['metadata_updates'].get('manifest.json', {}).get('value')
        if metadata is not None and metadata['chunks'] != receipt['chunks']:
            raise ValueError('retained chunk map differs')
        retained.append(str(marker.relative_to(folder)))
    for name, expected in original.items():
        p = local(folder, name)
        if name in replacements:
            continue
        if name in removed and not p.exists():
            continue
        if not p.is_file() or sha(p) != expected:
            raise ValueError('sealed evidence missing or changed: ' + str(p))
    return dict(status='PASS', original_seal_sha256=sha(seal),
                integrity_kind='RETAINED50_WITH_HISTORICAL_AUDIT' if retained else 'ORIGINAL_SEALED_RECORD',
                retention_manifests=retained, full_rate_reaudit_available=not bool(retained))

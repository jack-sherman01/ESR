"""Exact-byte hardlink sharing for sealed NEW-format physical chunks only.

This storage operation never changes file contents, result manifests, decoded
frames, actions or query charges. Callers supply an explicit authorized root;
there is no scan of historical study evidence or remote storage.
"""
from pathlib import Path
import json
from .model_storage import _canonical, _link, _digest


def authorized_sealed_records(root):
    """Do not follow imported qualification symlinks out of a new batch."""
    root=Path(root).resolve()
    episodes=root/'episodes'
    if episodes.is_symlink() or not episodes.resolve().is_relative_to(root):
        return
    for seal in episodes.glob('*/*/file-hashes.json'):
        folder=seal.parent
        if folder.is_symlink() or not folder.resolve().is_relative_to(episodes.resolve()):
            continue
        yield seal


def share_sealed_chunks(folder, store):
    folder,store=Path(folder),Path(store)
    seal=folder/'file-hashes.json'
    if not seal.is_file():return dict(status='SKIP_UNSEALED')
    hashes=json.loads(seal.read_text())
    result=folder/'result.json';manifest=folder/'raw/manifest.json';actions=folder/'actions.json'
    for path in (result,manifest,actions):
        key=str(path.relative_to(folder))
        if not path.is_file() or hashes.get(key)!=_digest(path):
            raise ValueError('sealed record binding differs: '+key)
    raw=json.loads(manifest.read_text());record=json.loads(result.read_text())
    receipts=[];saved=0
    for chunk in raw['chunks']:
        path=folder/'raw'/chunk['file'];expected=chunk['sha256']
        if hashes.get(str(path.relative_to(folder)))!=expected or _digest(path)!=expected:
            raise ValueError('sealed chunk binding differs')
        before=path.stat()
        with _canonical(path,store,'.npz') as (canonical,digest):
            if digest!=expected:raise ValueError('content store key differs')
            if (before.st_dev,before.st_ino)!=(canonical.stat().st_dev,canonical.stat().st_ino):
                already=canonical.stat().st_nlink>1
                _link(canonical,path,replace=True)
                if already and before.st_nlink==1:saved+=before.st_blocks*512
            if _digest(path)!=expected:raise ValueError('linked chunk identity differs')
            receipts.append(dict(file=chunk['file'],sha256=expected,steps=chunk['steps'],canonical=str(canonical)))
    return dict(status='PASS_EXACT_BYTES',record_id=record['id'],record_seal_sha256=_digest(seal),
        raw_manifest_sha256=_digest(manifest),actions_sha256=_digest(actions),
        decoded_physical_trajectory_sha256=record.get('actual_trajectory_sha256'),
        physical_frames=raw['physics_steps'],control_steps=raw['control_steps'],
        chunks=receipts,allocated_bytes_saved=saved,
        scope='Same original NPZ bytes and complete frame/control/action hash bindings. All simulated/query costs remain charged; no raw sample or derivative content removed.')

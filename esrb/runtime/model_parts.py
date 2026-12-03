"""Lossless compiled-model binary parts, with self-contained hardlink evidence.

Each recording retains a complete index and every compressed part as a regular
file. The original compiled binary SHA256 is verified after reconstruction.
No model parameter, asset, float bit or simulator engine is changed.
"""
from contextlib import contextmanager
from pathlib import Path
import gzip
import hashlib
import json
import os
import shutil
import tempfile

from .model_storage import _canonical, _link, _digest, model_store_for

SCHEMA='compiled-model-binary-parts/1'
INDEX='model.mjb.parts.json'
PART_BYTES=1024*1024


def _sha_bytes(data):return hashlib.sha256(data).hexdigest()


def pack_model(binary, raw, requested_store=None):
    """Package only a producer's newly saved model; never modify the input."""
    binary,raw=Path(binary),Path(raw)
    directory=raw/'model-parts';directory.mkdir(exist_ok=False)
    base=model_store_for(raw,requested_store)
    store=base.parent/'compiled-model-parts-v1' if base is not None else None
    rows=[];full=hashlib.sha256();size=0
    with binary.open('rb') as original:
        while True:
            block=original.read(PART_BYTES)
            if not block:break
            full.update(block);size+=len(block);digest=_sha_bytes(block)
            path=directory/(digest+'.gz')
            if not path.exists():
                with path.open('xb') as destination:
                    with gzip.GzipFile(filename='',mode='wb',fileobj=destination,compresslevel=3,mtime=0) as archive:
                        archive.write(block)
                path.chmod(0o444)
                if store is not None:
                    with _canonical(path,store,'.part.gz') as (canonical,key):
                        _link(canonical,path,replace=True)
            rows.append(dict(file=str(path.relative_to(raw)),binary_sha256=digest,
                binary_bytes=len(block),archive_sha256=_digest(path),archive_bytes=path.stat().st_size))
    if not rows:raise ValueError('empty compiled model binary')
    value=dict(schema=SCHEMA,part_bytes=PART_BYTES,binary_bytes=size,
               model_sha256=full.hexdigest(),parts=rows,
               scope='Exact compiled binary bytes; repeated raw blocks share immutable compressed content. No physics/model approximation.')
    index=raw/INDEX
    with index.open('x') as stream:json.dump(value,stream,indent=2);stream.write('\n')
    return dict(index=INDEX,index_sha256=_digest(index),model_sha256=full.hexdigest(),
                binary_bytes=size,part_count=len(rows),storage_schema=SCHEMA)


def verify_parts(raw, *, model_sha256=None,index_sha256=None):
    raw=Path(raw);index=raw/INDEX
    if index_sha256 is not None and _digest(index)!=index_sha256:
        raise ValueError('model part index identity mismatch')
    value=json.loads(index.read_text())
    if value.get('schema')!=SCHEMA or value.get('part_bytes')!=PART_BYTES or not value.get('parts'):
        raise ValueError('unsupported or incomplete model part index')
    if model_sha256 is not None and value['model_sha256']!=model_sha256:
        raise ValueError('model binary identity mismatch')
    total=0
    for i,row in enumerate(value['parts']):
        digest=row['binary_sha256'];expected='model-parts/'+digest+'.gz'
        if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest) or row['file']!=expected:
            raise ValueError('model part path/key mismatch')
        n=row['binary_bytes']
        if type(n) is not int or not 0<n<=PART_BYTES or i<len(value['parts'])-1 and n!=PART_BYTES:
            raise ValueError('model part length mismatch')
        path=raw/row['file']
        if path.is_symlink() or not path.is_file() or path.stat().st_size!=row['archive_bytes'] or _digest(path)!=row['archive_sha256']:
            raise ValueError('missing or corrupt compiled model part')
        total+=n
    if total!=value['binary_bytes']:raise ValueError('model part coverage mismatch')
    return value


def restore_model(raw, destination):
    """Reconstruct every original byte, verifying per-part and whole hashes."""
    raw,destination=Path(raw),Path(destination);value=verify_parts(raw);full=hashlib.sha256()
    with destination.open('xb') as target:
        for row in value['parts']:
            with gzip.open(raw/row['file'],'rb') as part:block=part.read(row['binary_bytes']+1)
            if len(block)!=row['binary_bytes'] or _sha_bytes(block)!=row['binary_sha256']:
                raise ValueError('decompressed compiled model part mismatch')
            target.write(block);full.update(block)
    if full.hexdigest()!=value['model_sha256'] or destination.stat().st_size!=value['binary_bytes']:
        raise ValueError('reconstructed compiled model identity mismatch')
    return value


@contextmanager
def materialized_model(raw):
    with tempfile.TemporaryDirectory(prefix='esrb-exact-model-parts-') as temporary:
        destination=Path(temporary)/'model.mjb';restore_model(raw,destination)
        yield destination


def copy_model_parts(source,target):
    """Share unchanged model evidence in a NEW computational derivative."""
    source,target=Path(source),Path(target);value=verify_parts(source)
    (target/'model-parts').mkdir(exist_ok=False)
    shutil.copyfile(source/INDEX,target/INDEX)
    for name in {row['file'] for row in value['parts']}:
        path=source/name
        if path.stat().st_mode&0o222:raise ValueError('compiled model part is writable')
        link_part_evidence(path,target/name)
    verify_parts(target,model_sha256=value['model_sha256'],index_sha256=_digest(source/INDEX))
    return value


def link_part_evidence(source,target):
    source,target=Path(source),Path(target)
    if source.stat().st_mode&0o222:raise ValueError('compiled model part is writable')
    base=model_store_for(target.parent)
    if base is None:os.link(source,target)
    else:
        with _canonical(source,base.parent/'compiled-model-parts-v1','.part.gz') as (canonical,key):
            _link(canonical,target)

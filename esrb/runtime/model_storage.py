"""Content-addressed, immutable model evidence shared on a single filesystem.

The recording paths remain regular files (hardlinks), so a moved recording or
an ordinary tar export stays self contained. Stores and deliberate corruption
use atomic publication; no existing shared inode is ever opened for writing.
"""
from contextlib import contextmanager
import errno
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import stat
import tempfile

MAX_MODEL_LINKS = 60000
DATASET_NAMES = frozenset(('controlled-validation', 'measurement-validation'))


def model_store_for(path, requested=None):
    """Share across runs of one dataset, without a machine-specific global path."""
    folder = Path(path).resolve()
    for parent in (folder, *folder.parents):
        if parent.name in DATASET_NAMES:
            return parent / 'compiled-models'
    return Path(requested) if requested is not None else None


def _digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _signature(path):
    s = Path(path).lstat()
    if not stat.S_ISREG(s.st_mode):
        raise ValueError('model evidence must be a regular file')
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def _suffix(path):
    name = Path(path).name
    for suffix in ('.mjb.gz', '.xml.gz', '.mjb', '.xml'):
        if name.endswith(suffix):
            return suffix
    raise ValueError('unsupported model evidence filename: ' + name)


@contextmanager
def _canonical(source, store, suffix):
    source, store = Path(source), Path(store)
    signature = _signature(source)
    digest = _digest(source)
    if _signature(source) != signature:
        raise ValueError('model changed while hashing')
    store.mkdir(parents=True, exist_ok=True)
    # A process lock serializes publication and link-count checks for this exact
    # content. No simulator state, seed or measurement label enters the key.
    with (store / ('.' + digest + '.lock')).open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        shard = 0
        while True:
            name = digest + (f'.{shard}' if shard else '') + suffix
            canonical = store / name
            if canonical.exists() or canonical.is_symlink():
                _signature(canonical)
                if canonical.stat().st_mode & 0o222 or _digest(canonical) != digest:
                    raise ValueError('shared model archive changed: ' + str(canonical))
                if canonical.stat().st_nlink >= MAX_MODEL_LINKS:
                    shard += 1
                    continue
            else:
                # Existing writable evidence is never chmod'ed or mutated.
                # Make just one immutable store object in that case, or when
                # the filesystem's per-inode link limit requires a new shard.
                s = source.stat()
                if not s.st_mode & 0o222 and s.st_nlink < MAX_MODEL_LINKS - 1:
                    try:
                        os.link(source, canonical)
                    except OSError as exc:
                        if exc.errno != errno.EXDEV:
                            raise
                        _copy_immutable(source, canonical)
                else:
                    _copy_immutable(source, canonical)
                if _digest(canonical) != digest:
                    raise ValueError('published model does not match its content key')
            if _signature(source) != signature:
                raise ValueError('model changed before publication')
            yield canonical, digest
            break


def _copy_immutable(source, canonical):
    fd, name = tempfile.mkstemp(prefix='.model-publish-', dir=canonical.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as target, Path(source).open('rb') as original:
            shutil.copyfileobj(original, target)
            target.flush()
            os.fsync(target.fileno())
        temporary.chmod(0o444)
        os.link(temporary, canonical)
    finally:
        temporary.unlink(missing_ok=True)


def _link(canonical, destination, replace=False):
    destination = Path(destination)
    if canonical.stat().st_dev != destination.parent.stat().st_dev:
        raise OSError(errno.EXDEV, 'model store and recording must use the same filesystem')
    if not replace:
        os.link(canonical, destination)
        return
    fd, name = tempfile.mkstemp(prefix='.model-link-', dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    temporary.unlink()
    try:
        os.link(canonical, temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def publish_model_archive(path, requested_store=None):
    """Publish a newly created archive; return whether it uses a shared store."""
    path = Path(path)
    store = model_store_for(path.parent, requested_store)
    if store is None:
        return False
    # Only the caller's new, unshared temporary archive may be made read-only.
    if path.stat().st_nlink != 1:
        raise ValueError('new model archive unexpectedly shares an inode')
    path.chmod(0o444)
    with _canonical(path, store, _suffix(path)) as (canonical, digest):
        _link(canonical, path, replace=True)
    return True


def link_model_evidence(source, destination):
    """Reference immutable model bytes in review or a computational derivative."""
    source, destination = Path(source), Path(destination)
    store = model_store_for(destination.parent)
    if store is None:
        if source.stat().st_mode & 0o222:
            # Outside a study dataset, do not change the original recording.
            _copy_immutable(source, destination)
        else:
            _link(source, destination)
    else:
        with _canonical(source, store, _suffix(destination)) as (canonical, digest):
            _link(canonical, destination)


def replace_model_bytes(path, payload):
    """Deliberately corrupt only this path, never the model inode it references."""
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix='.model-corruption-', dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(0o444)
        store = model_store_for(path.parent)
        if store is None:
            os.replace(temporary, path)
        else:
            with _canonical(temporary, store, _suffix(path)) as (canonical, digest):
                _link(canonical, path, replace=True)
    finally:
        temporary.unlink(missing_ok=True)

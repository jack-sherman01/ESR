"""Serialize operational capacity-pointer updates without lost reservations."""
import fcntl
import json
from pathlib import Path
from .execution import read,write


def write_receipt(path,value):
    """A reused revision number must never replace an earlier snapshot."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    text=json.dumps(value,indent=2,allow_nan=False)+'\n'
    with path.open('x') as stream:stream.write(text)


def replace_pointer(path,expected,replacement):
    path=Path(path)
    with path.with_name('capacity-ledger.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if read(path)!=expected:
            raise ValueError('capacity pointer changed during calculation; retain receipt and reconcile before dispatch')
        write(path,replacement)

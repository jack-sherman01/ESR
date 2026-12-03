"""Explicitly nullable native diagnostic export, never a task predicate repair."""
import math
import numpy as np


def task_info_snapshot(values):
    """Preserve native grasp flags and expose an undefined derived height as null.

    The original native success predicate is evaluated separately, unchanged.
    This function does not repair state, reward, task feedback or measurements.
    """
    if len(values)!=4 or not all(isinstance(value,(bool,np.bool_)) for value in values[:2]):
        raise ValueError('Invalid native grasp diagnostics')
    height=float(values[2]);table=float(values[3])
    if not math.isfinite(table):raise ValueError('Nonfinite native table diagnostic')
    unavailable=not math.isfinite(height)
    return [bool(values[0]),bool(values[1]),None if unavailable else height,table],dict(
        schema='native-task-info-export/1',status='UNAVAILABLE_NATIVE_DERIVED_HEIGHT' if unavailable else 'KNOWN',
        unavailable_fields=['hammer_height'] if unavailable else [],
        original_nonfinite_text=repr(height) if unavailable else None,
        scope='Diagnostic export only. Original native success predicate, all raw states/actions and measurement rules unchanged; no height or success is inferred.')

"""Validate acquisition grids without presenting point samples as full physics."""
import json
import math
from pathlib import Path

import numpy as np


class ObservationGrid:
    """A full-rate grid or a newly acquired, explicitly sampled observation grid.

    Historical post-hoc retention remains read-only provenance: it cannot be
    silently substituted for a newly acquired measurement protocol.
    """
    def __init__(self, raw):
        self.raw = Path(raw)
        self.manifest = json.loads((self.raw/'manifest.json').read_text())
        m = self.manifest
        self.physics_dt = float(m['physics_dt_s'])
        self.sampled = '-sampled/' in m.get('schema', '')
        self.stride = int(m.get('record_stride', 1)) if self.sampled else 1
        self.offset = int(m.get('record_offset', 0)) if self.sampled else 0
        if not math.isfinite(self.physics_dt) or self.physics_dt <= 0 or self.stride < 1 or not 0 <= self.offset < self.stride:
            raise ValueError('invalid observation timestep')
        if self.sampled:
            if m.get('acquisition_mode') != 'direct-sampled/1':
                raise ValueError('historical sparse retention is not a new sampled acquisition')
            marker = json.loads((self.raw/'retention.json').read_text())
            if (marker.get('producer') != 'direct sampled recorder' or marker.get('state') != 'COMPLETE'
                    or marker.get('stride') != self.stride or marker.get('chunks') != m['chunks']
                    or marker.get('offset',0) != self.offset
                    or marker.get('source_physics_steps') != m['physics_steps']
                    or marker.get('recorded_samples') != m['recorded_samples']):
                raise ValueError('sampled acquisition metadata mismatch')
            if self.stride != m.get('record_stride') or not math.isclose(
                    m['recording_hz'] * self.physics_dt * self.stride, 1., rel_tol=1e-8):
                raise ValueError('sampled acquisition rate mismatch')
            if (not isinstance(m['physics_steps'],int) or m['physics_steps']<0
                    or not isinstance(m['physics_steps_per_control'],int) or m['physics_steps_per_control']<=0
                    or marker.get('recorded_hz') != m['recording_hz'] or marker.get('target_hz') != m['recording_hz']):
                raise ValueError('invalid sampled acquisition metadata')
        self.dt = self.physics_dt * self.stride
        self.count = max(0, (int(m['physics_steps']) - self.offset + self.stride - 1)//self.stride)
        if self.sampled and self.count != m['recorded_samples']:
            raise ValueError('sampled acquisition frame count mismatch')

    def metadata(self):
        return dict(acquisition_mode='direct-sampled/1' if self.sampled else 'full-rate',
                    recording_hz=1/self.dt, observation_interval_s=self.dt,
                    physics_dt_s=self.physics_dt, source_physics_steps=self.manifest['physics_steps'],
                    observed_samples=self.count, full_rate_reaudit_available=not self.sampled,
                    duration_basis='consecutive_observation_intervals' if self.sampled else 'integration_intervals',
                    scope=('Point-sample detection; events and peaks between samples are unobserved.'
                           if self.sampled else 'Continuous integration-step evidence.'))

    def source_step(self, sample_index):
        return int(sample_index)*self.stride+self.offset

    def expected_controls(self):
        substeps = self.manifest.get('physics_steps_per_control')
        if not substeps:
            raise ValueError('sampled acquisition lacks control/physics mapping')
        indices = np.arange(self.offset, self.manifest['physics_steps'], self.stride)
        return dict(zip(*np.unique(indices//substeps, return_counts=True)))

    def chunks(self):
        from .recording import chunks
        if not self.sampled:
            yield from chunks(self.raw)
            return
        from .retention import sampled_chunks
        from .recording import verify_identity
        verify_identity(self.raw, self.manifest)
        previous = 0
        start_time = float(self.manifest['recording_start_time_s'])
        if not math.isfinite(start_time):
            raise ValueError('nonfinite recording start timestamp')
        substeps = self.manifest['physics_steps_per_control']
        for batch in sampled_chunks(self.raw):
            n = len(batch['time'])
            if batch['time'].shape != (n, 2):
                raise ValueError('invalid sampled timestamps')
            for key, array in batch.items():
                if key != 'contacts' and (array.ndim == 0 or len(array) != n):
                    raise ValueError(f'missing state frames in {key}')
                if np.issubdtype(array.dtype, np.number) and not np.isfinite(array).all():
                    raise ValueError(f'nonfinite {key}')
            expected = np.arange(previous, previous+n, dtype=np.int64)*self.stride+self.offset
            indices = batch['source_physics_index']
            if indices.dtype.kind not in 'iu' or not np.array_equal(indices, expected):
                raise ValueError('sampled physics index discontinuity')
            if (not np.allclose(batch['time'][:, 0], start_time+expected*self.physics_dt, rtol=0, atol=self.physics_dt*1e-5)
                    or not np.allclose(np.diff(batch['time'], axis=1), self.physics_dt, rtol=0, atol=self.physics_dt*1e-5)):
                raise ValueError('sampled physics time discontinuity')
            if not np.array_equal(batch['control'], expected//substeps):
                raise ValueError('sampled control/physics mapping mismatch')
            ranges = batch['contact_range']
            if (ranges.shape != (n, 2) or ranges.dtype.kind not in 'iu' or np.any(ranges < 0)
                    or np.any(ranges[:, 1] < ranges[:, 0]) or np.any(ranges > len(batch['contacts']))
                    or batch['contacts'].ndim != 2 or batch['contacts'].shape[1] != 21):
                raise ValueError('invalid sampled contact range')
            if n and (ranges[0, 0] != 0 or ranges[-1, 1] != len(batch['contacts'])
                      or not np.array_equal(ranges[1:, 0], ranges[:-1, 1])):
                raise ValueError('sampled contact range discontinuity')
            previous += n
            yield batch
        if previous != self.count or not self.manifest['complete']:
            raise ValueError('incomplete sampled acquisition')


def observation_chunks(raw):
    yield from ObservationGrid(raw).chunks()

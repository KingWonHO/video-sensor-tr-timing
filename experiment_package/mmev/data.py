from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps
from .io import read_table


# Read normalized experiment caches without importing the legacy workspace.
class CachedDataset(torch.utils.data.Dataset):
    # Bind one table and split to lazy sensor and RGB arrays.
    def __init__(self, cache, table, split, channels=None, rgb=False, max_samples=None, experiments=None):
        self.cache, self.prefix = Path(cache), Path(cache) / f'{table}_{split}'
        self.meta = pd.read_parquet(f'{self.prefix}_meta.parquet')
        self.rows = np.arange(len(self.meta))
        if experiments is not None:
            self.rows = self.rows[self.meta.experiment_id.isin(experiments).to_numpy()]
        if max_samples is not None:
            self.rows = self.rows[:max_samples]
        self.channels, self.rgb = channels, rgb
        self.arrays = {}
        for name in ('long', 'short', 'long_mask', 'short_mask', 'rgb_rows'):
            self.arrays[name] = np.load(f'{self.prefix}_{name}.npy', mmap_mode='r')
            if len(self.arrays[name]) != len(self.meta):
                raise ValueError(f'Cache row mismatch: {name}')
        self.frames = np.load(self.cache / 'rgb224.npy', mmap_mode='r') if rgb else None
        self.selected_meta = self.meta.iloc[self.rows].reset_index(drop=True)

    # Return the selected sample count.
    def __len__(self):
        return len(self.rows)

    # Materialize only one sample and its observed RGB slots.
    def __getitem__(self, index):
        row = int(self.rows[index])
        meta = self.meta.iloc[row]
        item = {'index': index}
        for key in ('long', 'short'):
            values = self.arrays[key][row]
            if self.channels is not None:
                values = values[:, self.channels]
            item[key] = np.array(values, dtype=np.float32, copy=True)
            item[f'{key}_mask'] = np.array(self.arrays[f'{key}_mask'][row], dtype=bool, copy=True)
        item.update(forecast=np.float32(max(meta.vent_within_30s, 0)), forecast_mask=bool(meta.forecast_loss_mask),
                    stage=np.int64(max(meta.event_stage_id, 0)), stage_mask=bool(meta.stage_loss_mask))
        if self.rgb:
            indices = self.arrays['rgb_rows'][row]
            valid = indices >= 0
            if valid.any() and indices[valid].max() >= len(self.frames):
                raise ValueError('RGB index exceeds frame cache')
            item['rgb'] = np.zeros((len(indices), *self.frames.shape[1:]), np.uint8)
            item['rgb'][valid] = self.frames[indices[valid]]
            item['rgb_mask'] = valid
        return item

    # Expose the concrete cache files for provenance recording.
    def source_files(self):
        files = [Path(f'{self.prefix}_{name}.npy') for name in self.arrays]
        files.append(Path(f'{self.prefix}_meta.parquet'))
        if self.rgb:
            files.append(self.cache / 'rgb224.npy')
        return files


# Convert physical sensor grids into training-normalized complete-bin histories.
class SensorWindows:
    # Validate the grid and restore missing integer bins explicitly.
    def __init__(self, grid, normalizer):
        self.names = list(normalizer['channels'])
        values = [name for name in self.names if not name.startswith('has_')]
        if self.names != values + [f'has_{name}' for name in values]:
            raise ValueError('Expected value channels followed by availability flags')
        times = grid.time_s.to_numpy(float)
        if not len(times) or not np.isfinite(times).all() or not np.allclose(times, np.round(times)):
            raise ValueError('Sensor grid requires finite integer-second endpoints')
        if np.any(np.diff(times) <= 0):
            raise ValueError('Sensor timestamps must be unique and increasing')
        self.first = int(times[0])
        grid = grid.set_index(np.round(times).astype(int)).reindex(range(self.first, int(times[-1]) + 1))
        raw = grid[values].to_numpy(float)
        finite = np.isfinite(raw)
        count = len(values)
        mean, scale = np.asarray(normalizer['mean'][:count]), np.asarray(normalizer['std'][:count])
        if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError('Normalizer must have finite positive scales')
        z = np.where(finite, (np.where(finite, raw, 0) - mean) / scale, 0)
        self.features = np.concatenate([z, finite], 1).astype(np.float32)
        self.observed = grid.samples.fillna(0).to_numpy() > 0

    # Select only bins completed at each decision time.
    def window(self, times, steps):
        times = np.asarray(times, float)
        if steps < 1 or not np.isfinite(times).all():
            raise ValueError('Window length and decision times are invalid')
        last = np.floor(times + 1e-9).astype(np.int64)
        bins = last[:, None] - np.arange(steps - 1, -1, -1)
        rows = np.clip(bins - self.first, 0, len(self.features) - 1)
        mask = (bins >= self.first) & (bins < self.first + len(self.features)) & self.observed[rows]
        return self.features[rows] * mask[..., None], mask


# Gate predictions using configured observation masks and channel flags.
class InputValidity:
    # Bind each required modality to its mask and optional feature flags.
    def __init__(self, requirements):
        self.requirements = requirements

    # Reject incomplete sensor windows and unavailable image histories.
    def __call__(self, batch):
        valid = None
        for rule in self.requirements:
            mask = batch[rule['mask']].bool()
            current = mask.all(1) if rule.get('complete', True) else mask.any(1)
            if rule.get('values'):
                flags = batch[rule['values']][..., rule['flag_start']:]
                current &= (flags * mask[..., None]).flatten(1).any(1)
            valid = current if valid is None else valid & current
        if valid is None:
            raise ValueError('At least one observation requirement is needed')
        return valid


# Derive stage and forecast labels from published event boundaries.
class EventLabels:
    # Preserve unknown vent times and explicitly annotated non-TR records.
    def __init__(self, events, records, horizon_s=30):
        self.events, self.records = read_table(events), read_table(records).set_index('experiment_id')
        self.horizon = float(horizon_s)
        if self.horizon <= 0 or self.records.index.duplicated().any():
            raise ValueError('Invalid forecast horizon or duplicate record IDs')
        if self.events.duplicated(['experiment_id', 'event_type']).any():
            raise ValueError('Duplicate event boundary')

    # Retrieve one optional event on the sensor clock.
    def time(self, experiment, event):
        rows = self.events[(self.events.experiment_id == experiment) & (self.events.event_type == event)]
        return float(rows.time_s.iloc[0]) if len(rows) and pd.notna(rows.time_s.iloc[0]) else None

    # Label decisions without treating unknown events as negative examples.
    def at(self, experiment, times):
        times = np.asarray(times, float)
        vent, tr = self.time(experiment, 'first_vent'), self.time(experiment, 'thermal_runaway')
        stage = np.full(len(times), -1, np.int64)
        forecast = np.full(len(times), -1, np.int64)
        if vent is not None:
            stage[:] = (times >= vent).astype(np.int64)
            forecast[times < vent - self.horizon] = 0
            forecast[(times >= vent - self.horizon) & (times < vent)] = 1
        if tr is not None:
            stage[times >= tr] = 2
        return {'event_stage_id': stage, 'stage_loss_mask': stage >= 0, 'vent_within_30s': forecast,
                'forecast_loss_mask': forecast >= 0}


# Redact overlays and preserve aspect ratio before RGB feature extraction.
class FrameProcessor:
    # Store the configured input size and normalized overlay boxes.
    def __init__(self, size=224, boxes=()):
        self.size, self.boxes = int(size), boxes

    # Decode an RGB frame into a black letterbox canvas.
    def __call__(self, path):
        with Image.open(path) as source:
            image = source.convert('RGB')
            draw = ImageDraw.Draw(image)
            for x0, y0, x1, y1 in self.boxes:
                draw.rectangle((int(np.floor(x0 * image.width)), int(np.floor(y0 * image.height)),
                                int(np.ceil(x1 * image.width)) - 1, int(np.ceil(y1 * image.height)) - 1), fill=0)
            resized = ImageOps.contain(image, (self.size, self.size), Image.Resampling.LANCZOS)
            canvas = Image.new('RGB', (self.size, self.size))
            canvas.paste(resized, ((self.size - resized.width) // 2, (self.size - resized.height) // 2))
            return np.asarray(canvas, np.uint8)

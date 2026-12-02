import json
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from .config import instantiate
from .data import EventLabels, SensorWindows
from .io import fresh_directory, read_table, write_json, provenance


# Import timestamped sensor columns through configurable reduction rules.
class SensorPreparationExperiment:
    # Store local source files and per-channel column mappings.
    def __init__(self, output, sources, channels, pressure_origin='none', bin_tolerance_s=1e-6):
        self.output, self.sources, self.channels, self.pressure_origin = output, sources, channels, pressure_origin
        self.bin_tolerance = bin_tolerance_s
        if pressure_origin not in ('none', 'first_observed', 'first_60s_median'):
            raise ValueError('Unknown pressure origin')

    # Aggregate native samples into completed one-second bins without interpolation.
    def run(self):
        output = fresh_directory(self.output)
        paths, counts = [], {}
        for experiment, settings in self.sources.items():
            reader = instantiate(settings['reader']) if settings.get('reader') else read_table
            native = reader(settings['path'])
            paths.append(settings['path'])
            t = native[settings.get('time_column', 'time_s')].to_numpy(float)
            t = t * settings.get('time_scale', 1) + settings.get('time_offset', 0)
            if settings.get('time_origin') == 'first':
                t -= t[0]
            if not np.isfinite(t).all() or np.any(np.diff(t) < 0):
                raise ValueError(f'Invalid native timebase: {experiment}')
            values = {}
            for channel in self.channels:
                mapping = settings.get('columns', {}).get(channel)
                if mapping is None:
                    values[channel] = np.full(len(native), np.nan)
                    continue
                source = native[mapping['names']].apply(pd.to_numeric, errors='coerce')
                if mapping.get('invalid_ge') is not None:
                    source = source.mask(source >= mapping['invalid_ge'])
                reduction = instantiate(mapping.get('reduction', {'_target_': 'numpy.nanmax', '_partial_': True}))
                values[channel] = reduction(source.to_numpy(float), axis=1) * mapping.get('scale', 1) + mapping.get('offset', 0)
            table = pd.DataFrame(values)
            if 'dP_kPa' in table and self.pressure_origin != 'none':
                finite = table.dP_kPa.notna()
                origin = table.loc[finite, 'dP_kPa'].iloc[0] if self.pressure_origin == 'first_observed' and finite.any() else table.loc[t < t[0] + 60, 'dP_kPa'].median()
                table['dP_kPa'] -= origin
            table = table.loc[t >= 0].copy()
            table['bin'] = np.ceil(t[t >= 0] - self.bin_tolerance).astype(np.int64)
            bins = range(0, int(table.bin.max()) + 1)
            grid = table.groupby('bin')[self.channels].mean().reindex(bins)
            grid['samples'] = table.groupby('bin').size().reindex(bins, fill_value=0)
            grid.index.name = 'time_s'
            grid.reset_index().to_parquet(output / f'{experiment}.parquet', index=False)
            counts[experiment] = len(grid)
        write_json(output / 'provenance.json', {'source': provenance(paths), 'pressure_origin': self.pressure_origin,
                    'bin_definition': 'k-1 < native_time <= k', 'source_settings': self.sources})
        return {'output': str(output), 'rows': counts}


# Extract decoded frames with native presentation timestamps retained.
class VideoExtractionExperiment:
    # Bind the public clip table to a local directory of original videos.
    def __init__(self, clips, source_root, output, ffmpeg='ffmpeg', ffprobe='ffprobe', experiments=None):
        self.clips, self.source_root, self.output = clips, Path(source_root), output
        self.ffmpeg, self.ffprobe, self.experiments = ffmpeg, ffprobe, experiments

    # Preserve clip boundaries and fail if decoded frames disagree with timestamps.
    def run(self):
        output = fresh_directory(self.output)
        clips, records = read_table(self.clips), []
        for row in clips.itertuples(index=False):
            if not row.usable or (self.experiments is not None and row.experiment_id not in self.experiments):
                continue
            if pd.isna(row.source_video):
                raise ValueError(f'Local source_video mapping required: {row.experiment_id}/{row.clip_id}')
            video = self.source_root / row.source_video
            probe = subprocess.check_output([self.ffprobe, '-v', 'error', '-select_streams', 'v:0', '-show_frames', '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(video)])
            timestamps = np.array([float(frame['best_effort_timestamp_time']) for frame in json.loads(probe)['frames']])
            if not len(timestamps) or np.any(np.diff(timestamps) <= 0):
                raise ValueError('Video PTS must be nonempty and strictly increasing')
            local = timestamps - timestamps[0]
            folder = output / row.experiment_id / row.camera_id / row.clip_id
            folder.mkdir(parents=True)
            subprocess.run([self.ffmpeg, '-v', 'error', '-i', str(video), '-map', '0:v:0', '-vsync', '0', '-start_number', '0', '-q:v', '2', str(folder / 'frame_%09d.jpg')], check=True)
            paths = sorted(folder.glob('frame_*.jpg'))
            if len(paths) != len(timestamps):
                raise ValueError(f'Decoder/PTS count mismatch: {video}')
            for index, (path, time) in enumerate(zip(paths, local)):
                records.append({'experiment_id': row.experiment_id, 'camera_id': row.camera_id, 'clip_id': row.clip_id,
                    'frame_id': f'{row.experiment_id}_{row.camera_id}_{row.clip_id}_{index:09d}', 'video_time_s': time,
                    'source_pts_s': timestamps[index], 'image_path': str(path.resolve())})
        pd.DataFrame(records).to_parquet(output / 'frames.parquet', index=False)
        write_json(output / 'provenance.json', provenance([self.clips]))
        return {'output': str(output), 'frames': len(records)}


# Build labeled sensor/RGB caches from physical grids and reviewed clip offsets.
class CachePreparationExperiment:
    # Configure paths, sampling windows, splits and frame processing.
    def __init__(self, output, sensor_root, events, records, clips, splits, channels, frame_processor,
                 frames=None, image_root='.', normalizer=None, long_steps=60, short_steps=30, rgb_frames=8,
                 spacing_s=.25, decision_rate_hz=5, std_floor=1e-6, grid_pattern='{experiment}.parquet', decision_labels=None):
        self.output, self.sensor_root = output, Path(sensor_root)
        self.events, self.records, self.clips, self.splits = events, records, clips, splits
        self.channels, self.processor = channels, frame_processor
        self.frames, self.image_root, self.normalizer = frames, Path(image_root), normalizer
        self.decision_labels = decision_labels
        self.steps = {'long': long_steps, 'short': short_steps}
        self.rgb_frames, self.spacing, self.rate, self.floor, self.pattern = rgb_frames, spacing_s, decision_rate_hz, std_floor, grid_pattern

    # Fit normalization on training records and keep RGB histories within each clip.
    def run(self):
        output = fresh_directory(self.output)
        identifiers = [experiment for experiments in self.splits.values() for experiment in experiments]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError('Experiment splits must be disjoint')
        grids = {experiment: read_table(self.sensor_root / self.pattern.format(experiment=experiment)) for experiment in identifiers}
        if self.normalizer:
            norm = json.loads(Path(self.normalizer).read_text(encoding='utf-8'))
        else:
            if not self.splits.get('train'):
                raise ValueError('Supply a training-fitted normalizer for evaluation-only preparation')
            values = np.concatenate([grids[experiment][self.channels].to_numpy(float) for experiment in self.splits['train']])
            mean, scale = np.nanmean(values, 0), np.nanstd(values, 0)
            if not np.isfinite(mean).all():
                raise ValueError('Every configured channel needs training observations')
            norm = {'channels': self.channels + [f'has_{name}' for name in self.channels], 'mean': [*mean, *([0.] * len(mean))],
                    'std': [*np.maximum(scale, self.floor), *([1.] * len(scale))], 'experiments': self.splits['train']}
        write_json(output / 'normalizer.json', norm)
        labeler = EventLabels(self.events, self.records)
        frozen = read_table(self.decision_labels) if self.decision_labels else None
        windows = {experiment: SensorWindows(grid, norm) for experiment, grid in grids.items()}
        offsets = read_table(self.clips).set_index(['experiment_id', 'camera_id', 'clip_id'])
        if offsets.index.duplicated().any():
            raise ValueError('Duplicate clip offset keys')
        frames = read_table(self.frames) if self.frames else pd.DataFrame()
        paired, indexed = [], []
        if len(frames):
            frames = frames[frames.experiment_id.isin(identifiers)].copy()
            for key, group in frames.groupby(['experiment_id', 'camera_id', 'clip_id'], sort=False):
                info = offsets.loc[key]
                if not bool(info.usable):
                    continue
                group = group.sort_values('video_time_s', kind='stable')
                local = group.video_time_s.to_numpy(float)
                if np.any(np.diff(local) <= 0):
                    raise ValueError(f'Nonunique frame times: {key}')
                selected = None
                if frozen is not None:
                    selected = frozen[(frozen.experiment_id == key[0]) & (frozen.camera_id == key[1]) & (frozen.clip_id == key[2])].reset_index(drop=True)
                    if selected.empty:
                        continue
                    anchors = selected.decision_time_s.to_numpy(float) - float(info.offset_s)
                    if np.any(anchors < local[0] - 1e-6) or np.any(anchors > local[-1] + 1e-6):
                        raise ValueError(f'Frozen decisions outside supplied clip: {key}')
                    decisions = np.searchsorted(local, anchors + 1e-8, side='right') - 1
                else:
                    query = np.arange(int(np.floor(local[-1] * self.rate)) + 1) / self.rate
                    decisions = np.unique(np.searchsorted(local, query, side='right') - 1)
                    decisions = decisions[decisions >= 0]
                    anchors = local[decisions]
                history = np.searchsorted(local, anchors[:, None] - np.arange(self.rgb_frames - 1, -1, -1) * self.spacing + 1e-8, side='right') - 1
                used = np.unique(history[history >= 0])
                lookup = {int(row): len(indexed) + index for index, row in enumerate(used)}
                indexed.extend(group.iloc[used].image_path.tolist())
                mapped = np.array([[lookup.get(int(row), -1) for row in rows] for rows in history], np.int64)
                times = selected.decision_time_s.to_numpy(float) if selected is not None else anchors + float(info.offset_s)
                long, long_mask = windows[key[0]].window(times, self.steps['long'])
                short, short_mask = windows[key[0]].window(times, self.steps['short'])
                valid = np.ones(len(times), bool) if selected is not None else short_mask.all(1) & short[..., len(self.channels):].any((1, 2))
                for index in np.flatnonzero(valid):
                    item = selected.iloc[index].to_dict() if selected is not None else {}
                    item.update(experiment_id=key[0], camera_id=key[1], clip_id=key[2], decision_time_s=times[index],
                        video_time_s=anchors[index], frame_id=group.iloc[decisions[index]].frame_id, rgb_rows=mapped[index])
                    paired.append(item)
        if indexed:
            pixels = np.lib.format.open_memmap(output / 'rgb224.npy', mode='w+', dtype=np.uint8, shape=(len(indexed), self.processor.size, self.processor.size, 3))
            for index, path in enumerate(indexed):
                pixels[index] = self.processor(self.image_root / path)
            pixels.flush()
            del pixels
            pd.DataFrame({'image_path': indexed}).to_parquet(output / 'rgb224_index.parquet', index=False)
        counts = {}
        for split, experiments in self.splits.items():
            full = []
            for experiment in experiments:
                times = np.arange(int(np.floor(grids[experiment].time_s.iloc[-1] * self.rate)) + 1) / self.rate
                _, long_mask = windows[experiment].window(times, self.steps['long'])
                _, short_mask = windows[experiment].window(times, self.steps['short'])
                full.extend({'experiment_id': experiment, 'camera_id': '', 'clip_id': '', 'decision_time_s': time} for time in times)
            metadata = pd.DataFrame(full)
            if metadata.empty:
                raise ValueError(f'No complete sensor windows: {split}')
            tables = {'sensor_all': metadata, 'sensor_forecast': metadata.copy()}
            if frozen is not None:
                tables['sensor_forecast'] = frozen[frozen.experiment_id.isin(experiments) & frozen.sample_kind.eq('sensor_forecast')].copy()
            if paired:
                tables['paired'] = pd.DataFrame([row for row in paired if row['experiment_id'] in experiments])
            for table, meta in tables.items():
                if meta.empty:
                    continue
                for experiment, rows in meta.groupby('experiment_id'):
                    labels = labeler.at(experiment, rows.decision_time_s.to_numpy(float))
                    for column, values in labels.items():
                        if frozen is None or table == 'sensor_all':
                            meta.loc[rows.index, column] = values
                if table == 'sensor_forecast':
                    meta = meta[meta.forecast_loss_mask.astype(bool)]
                if meta.empty:
                    continue
                meta = meta.reset_index(drop=True)
                for column in ('stage_loss_mask', 'forecast_loss_mask'):
                    meta[column] = meta[column].astype(bool)
                for column in ('event_stage_id', 'vent_within_30s'):
                    meta[column] = meta[column].astype(int)
                meta['split'] = split
                if 'sample_id' not in meta:
                    meta['sample_id'] = [f'{table}:{split}:{index}' for index in range(len(meta))]
                prefix = output / f'{table}_{split}'
                for kind, steps in self.steps.items():
                    values = np.lib.format.open_memmap(f'{prefix}_{kind}.npy', mode='w+', dtype=np.float32, shape=(len(meta), steps, 2 * len(self.channels)))
                    masks = np.zeros((len(meta), steps), bool)
                    for experiment, rows in meta.groupby('experiment_id'):
                        values[rows.index], masks[rows.index] = windows[experiment].window(rows.decision_time_s.to_numpy(float), steps)
                    values.flush()
                    del values
                    np.save(f'{prefix}_{kind}_mask.npy', masks)
                rgb_rows = np.stack(meta.pop('rgb_rows')) if 'rgb_rows' in meta and len(meta) else np.full((len(meta), self.rgb_frames), -1, np.int64)
                np.save(f'{prefix}_rgb_rows.npy', rgb_rows)
                meta.to_parquet(f'{prefix}_meta.parquet', index=False)
                counts[f'{table}_{split}'] = len(meta)
        paths = [self.events, self.records, self.clips, *[self.sensor_root / self.pattern.format(experiment=e) for e in identifiers]]
        if self.frames:
            paths.append(self.frames)
        if self.decision_labels:
            paths.append(self.decision_labels)
        write_json(output / 'provenance.json', provenance(paths))
        return {'output': str(output), 'tables': counts, 'rgb_frames': len(indexed)}

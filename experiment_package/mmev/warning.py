import numpy as np
import pandas as pd
from .io import fresh_directory, read_table, write_json, provenance


# Select the latest finite-time observation without borrowing future samples.
def as_of(grid, times, values, max_age):
    grid, times, values = np.asarray(grid, float), np.asarray(times, float), np.asarray(values, float)
    output = np.full(len(grid), np.nan)
    if not len(times):
        return output
    if not np.isfinite(times).all() or len(times) != len(values):
        raise ValueError('Invalid observation times or values')
    order = np.argsort(times, kind='stable')
    times, values = times[order], values[order]
    rows = np.searchsorted(times, grid, side='right') - 1
    valid = (rows >= 0) & (grid - times[np.maximum(rows, 0)] <= max_age + 1e-12)
    output[valid] = values[rows[valid]]
    return output


# Merge valid camera probabilities with a configurable reduction function.
class CameraAggregator:
    # Store score expiry and the injected camera reduction.
    def __init__(self, reduction, max_age_s=.25):
        self.reduction, self.max_age_s = reduction, max_age_s

    # Aggregate on the decision grid while retaining missing coverage.
    def __call__(self, grid, cameras, columns):
        if cameras.empty or any(column not in cameras for column in columns):
            return np.full(len(grid), np.nan)
        values = [as_of(grid, rows.decision_time_s, rows[columns].sum(axis=1, min_count=len(columns)), self.max_age_s)
                  for _, rows in cameras.groupby('camera_id', dropna=False)]
        if not values:
            return np.full(len(grid), np.nan)
        stacked = np.stack(values)
        present = np.isfinite(stacked).any(0)
        output = np.full(len(grid), np.nan)
        output[present] = self.reduction(stacked[:, present], axis=0)
        return output


# Apply independent caution and TR timers with persistent confirmed states.
class WarningPolicy:
    # Configure the threshold, three holds and expected decision spacing.
    def __init__(self, threshold=.5, forecast_hold_s=1., stage_hold_s=1., tr_hold_s=1., step_s=.2):
        self.threshold, self.holds, self.step = threshold, (forecast_hold_s, stage_hold_s, tr_hold_s), step_s
        if not 0 <= threshold <= 1 or step_s <= 0 or min(self.holds) < 0:
            raise ValueError('Invalid warning policy settings')

    # Reset incomplete evidence at gaps while keeping confirmed warnings latched.
    def __call__(self, times, forecast, stage, tr):
        times = np.asarray(times, float)
        if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError('Decision times must be finite and increasing')
        evidence = np.stack([np.asarray(values, float) for values in (forecast, stage, tr)], 1)
        if evidence.shape != (len(times), 3):
            raise ValueError('Warning evidence must match the decision grid')
        above = np.isfinite(evidence) & (evidence >= self.threshold)
        started = [None, None, None]
        events = {'caution_s': None, 'caution_onset_s': None, 'caution_trigger': None, 'tr_onset_s': None, 'confirmed_tr_s': None}
        states = np.zeros(len(times), np.int8)
        for index, now in enumerate(times):
            if index and now - times[index - 1] > self.step + 1e-8:
                started = [None, None, None]
            for branch in range(3):
                started[branch] = (now if started[branch] is None else started[branch]) if above[index, branch] else None
            if events['caution_s'] is None:
                for branch, trigger in ((0, 'forecast'), (1, 'stage')):
                    if started[branch] is not None and now - started[branch] >= self.holds[branch] - 1e-9:
                        events.update(caution_s=float(now), caution_onset_s=float(started[branch]), caution_trigger=trigger)
                        break
            if events['confirmed_tr_s'] is None and started[2] is not None and now - started[2] >= self.holds[2] - 1e-9:
                events.update(tr_onset_s=float(started[2]), confirmed_tr_s=float(now))
            states[index] = 3 if events['confirmed_tr_s'] is not None else 2 if started[2] is not None else 1 if events['caution_s'] is not None else 0
        return states, events


# Route one system's probabilities to the shared warning policy.
class MonitoringSystem:
    # Bind available heads, fallback behavior and evidence processors.
    def __init__(self, policy, aggregator, camera_head=None, sensor_head=None, forecast_head=None, stage_caution=True, sensor_max_age_s=.2):
        self.policy, self.aggregator = policy, aggregator
        self.camera_head, self.sensor_head, self.forecast_head = camera_head, sensor_head, forecast_head
        self.stage_caution, self.sensor_max_age = stage_caution, sensor_max_age_s

    # Keep this system's state independent of every comparison system.
    def run(self, grid, predictions):
        sensors = predictions[predictions.camera_id.fillna('').eq('')]
        cameras = predictions[~predictions.camera_id.fillna('').eq('')]
        forecast = np.full(len(grid), np.nan)
        stage = np.full(len(grid), np.nan)
        tr = np.full(len(grid), np.nan)
        if self.forecast_head is not None:
            forecast = as_of(grid, sensors.decision_time_s, sensors[self.forecast_head], self.sensor_max_age)
        if self.camera_head is not None:
            tr = self.aggregator(grid, cameras, [f'{self.camera_head}_2'])
            stage = self.aggregator(grid, cameras, [f'{self.camera_head}_1', f'{self.camera_head}_2'])
        if self.sensor_head is not None:
            sensor_tr = as_of(grid, sensors.decision_time_s, sensors[f'{self.sensor_head}_2'], self.sensor_max_age)
            sensor_stage = as_of(grid, sensors.decision_time_s, sensors[[f'{self.sensor_head}_1', f'{self.sensor_head}_2']].sum(axis=1, min_count=2), self.sensor_max_age)
            tr = np.where(np.isfinite(tr), tr, sensor_tr)
            stage = np.where(np.isfinite(stage), stage, sensor_stage)
        if not self.stage_caution:
            stage[:] = np.nan
        states, events = self.policy(grid, forecast, stage, tr)
        return pd.DataFrame({'time_s': grid, 'forecast': forecast, 'stage': stage, 'tr': tr, 'state': states}), events


# Classify warning time relative to the documented vent and TR events.
def timing_category(warning, vent, tr, is_tr, window_s):
    if not is_tr:
        return 'nonTR_warning' if warning is not None else 'quiet'
    if warning is None:
        return 'miss'
    if tr is None or not np.isfinite(tr):
        return 'unknown_reference'
    if warning < tr:
        return 'preTR_vent_unknown' if vent is None or not np.isfinite(vent) else 'before_vent' if warning < vent else 'vent_to_TR'
    return 'within_window' if warning - tr <= window_s + 1e-9 else 'after_window'


# Evaluate warning systems from aligned per-head probability tables.
class WarningEvaluationExperiment:
    # Store public event metadata and dynamically constructed systems.
    def __init__(self, predictions, records, events, systems, output, step_s=.2, window_s=20):
        self.predictions, self.records, self.events = predictions, records, events
        self.systems, self.output, self.step, self.window = systems, output, step_s, window_s

    # Write independent record-level outcomes and complete warning timelines.
    def run(self):
        output = fresh_directory(self.output)
        predictions = read_table(self.predictions)
        records, events = read_table(self.records).set_index('experiment_id'), read_table(self.events)
        results = []
        for experiment, rows in predictions.groupby('experiment_id', sort=False):
            record = records.loc[experiment]
            grid = np.arange(int(np.floor(float(record.duration_s) / self.step)) + 1) * self.step
            references = events[events.experiment_id == experiment].set_index('event_type').time_s.to_dict()
            vent, tr = references.get('first_vent'), references.get('thermal_runaway')
            for name, system in self.systems.items():
                timeline, warnings = system.run(grid, rows)
                warning = warnings['confirmed_tr_s']
                category = timing_category(warning, vent, tr, bool(record.has_tr), self.window)
                results.append({'experiment_id': experiment, 'system': name, **warnings, 'timing_class': category,
                                'delay_s': warning - tr if warning is not None and tr is not None else None})
                timeline.to_parquet(output / f'{experiment}_{name}.parquet', index=False)
        pd.DataFrame(results).to_csv(output / 'outcomes.csv', index=False)
        write_json(output / 'provenance.json', provenance([self.predictions, self.records, self.events]))
        return {'output': str(output), 'outcomes': len(results)}

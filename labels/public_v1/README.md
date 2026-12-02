# Labels for event-timing evaluation

These annotations link RGB clips, sensor timelines and battery-failure events for vent forecasting, stage classification and warning-timing evaluation. They combine source event definitions with reviewed temporal mappings and experiment-level splits.

## Files

| File | Contents |
|---|---|
| `sources.csv` | Access links for five public datasets |
| `records.csv` | 44 records with source, available channels and evaluation role |
| `events.csv` | 65 event references with definitions, attribution and sensor-clock times |
| `clips.csv` | 84 clips with filenames, reviewed offsets and usability; 71 usable |
| `decision_labels.csv` | 71,751 reactor decision labels with identifiers and task masks |

## Temporal mapping

For each clip, `sensor_time = video_time + offset_s`. Video time starts at the first decoded presentation timestamp; `source_video` is relative to the configured data root. `usable` selects eligible clips. `physical_sync_verified` records the status of independent synchronization verification, with current values set to false. Blank uncertainty bounds indicate unspecified uncertainty; `review_budget_s` gives the offset range used for sensitivity analysis.

## Learning targets

- **Stage 0:** before the first-vent reference.
- **Stage 1:** from first vent to the thermal-runaway reference.
- **Stage 2:** from the thermal-runaway reference onward.
- **Venting forecast:** positive when `0 < vent_time - decision_time <= horizon`, negative earlier, and -1 for an undefined target. The primary horizon is 30 s; 10 s and 60 s targets are also provided.

The reactor thermal-runaway reference is the pressure-defined start of main gas release. Each external source retains its documented event definition. Task masks specify eligible training targets for each sample; sensor-forecast rows activate the forecast task. Event stages and 30 s targets match all 71,751 stored decisions.

## Evaluation roles

A/C/D/E are training records and B/F support development. G/H provide source-rig follow-up after earlier examination of their results. Their historical `split=test` value is retained for traceability, with the current role recorded in `evaluation_role`. The external records support exploratory comparisons across test conditions.

Event provenance is recorded in `definition` and `source`, including the upstream temperature-rate definition used for Kwak records. Refer to each dataset's source for access, attribution and terms. Use the [experiment guide](../../experiment_package/README.md) to assemble model inputs and evaluate warning timing.

# Derived labels and correspondence metadata

This release contains author-assembled labels and alignment metadata for public source measurements. No new battery experiments were collected. Original recordings and sensor measurements remain at the cited sources; source rights and attribution still apply. No new licence is asserted for third-party material.

| File | Contents |
|---|---|
| `sources.csv` | Five source collections or papers with source-access links |
| `records.csv` | 44 records, source, observation channels and evaluation role |
| `events.csv` | 65 event references, definitions, source attribution and sensor-clock times |
| `clips.csv` | 84 clips, source filenames, offsets and usability; 71 usable |
| `decision_labels.csv` | 71,751 reactor decision labels, identifiers and task masks; no measurements |

For each clip, `sensor_time = video_time + offset_s`; video time starts at the clip's first decoded presentation timestamp. `source_video` is relative to the original local data root, not a bundled video. `physical_sync_verified=false` distinguishes reviewed association from independent hardware synchronization. Blank uncertainty bounds mean unknown, not zero. `review_budget_s` is a sensitivity range, not a measured confidence interval.

Stages are 0 before first vent, 1 from vent to the TR reference, and 2 from that reference onward. Reactor TR refers to pressure-defined main gas release, not visible ignition. Other rigs retain their source-specific definitions. A forecast is positive for `0 < vent_time - decision_time <= horizon`; post-vent or unknown targets are -1. The primary horizon is 30 s; 10/60-s labels are also retained. Task masks additionally encode eligibility from the original sample construction and must not be inferred solely from stage boundaries. Sensor-forecast samples do not train the stage head.

A/C/D/E are training records and B/F support development. G/H retain `split=test` in the historical decision table for traceability, but `evaluation_role` explicitly marks them as previously examined follow-up records. The external pool is exploratory. Event times include report-derived and reviewed references; the Kwak temperature-rate onset retains its upstream corpus attribution. These are not independent gold annotations or frame-by-frame severity ratings.

The files export the existing harmonized record/event tables, reviewed clip mappings and task-v3 sample labels. Event stages and 30-s targets match all 71,751 stored decisions. IDs and masks are preserved. Use [`../../experiment_package/`](../../experiment_package/) for input preparation, training and warning evaluation. Generated measurements, frames, caches, checkpoints and model results are excluded from this label release.

# Experiment guide

Run video–sensor alignment, vent forecasting, stage classification and warning-timing evaluation through `main.py` and YAML configurations.

## Structure

```text
main.py                 experiment entry point
config/                 preparation, training, inference and evaluation settings
config/models/          encoder inputs and classifier connections
mmev/                   data, model, training and warning-policy classes
tests/                  configuration and temporal-behaviour checks
../labels/public_v1/    event times, clip offsets, splits and decision labels
../runs/package/        generated experiment outputs
```

## Setup

Use Python 3.11 and install PyTorch for the intended CPU/CUDA environment, then:

```bash
python -m pip install numpy==2.3.5 pandas==2.3.3 pyarrow==25.0.1 PyYAML==6.0.3 Pillow==12.3.0
```

[`config/environment.yaml`](config/environment.yaml) records the tested environment, including PyTorch 2.11.0+cu128 and RTX 5080. Video extraction uses `ffmpeg` and `ffprobe` on PATH. Run the following commands inside `experiment_package/`.

## Prepare inputs

Access the datasets through [`sources.csv`](../labels/public_v1/sources.csv). Set local paths in `config/base.yaml` and sensor columns, time units and channel reductions in `config/prepare_sensors.yaml`. The supplied mapping uses the reactor native-table schema. CSV/Parquet readers are built in; other readers can be configured through `_target_`, such as `pandas.read_excel` with `_partial_: true` and a sheet name.

```bash
python main.py --config config/prepare_sensors.yaml
python main.py --config config/extract_frames.yaml
python main.py --config config/prepare.yaml
```

Preparation applies reviewed clip offsets, builds sensor histories from completed 1 s bins and selects eight RGB frames at 0.25 s spacing within each clip. The default cache uses the released decision times and task masks. Normalization is fitted on training records A/C/D/E.

An existing frame manifest can be supplied through `experiment.frames`; its columns are `experiment_id,camera_id,clip_id,frame_id,video_time_s,image_path`. Sensor grids contain `time_s,samples` and the configured physical channels, with NaN marking unavailable channels. Video filenames in `clips.csv` are resolved against `source_root`.

For a new evaluation split, configure its records, sensor grids and frame manifest; set `experiment.decision_labels=null` to derive decisions from the event table, and point `experiment.normalizer` to the training cache's `normalizer.json`. The default pressure reference uses the first 60 s of the record; `experiment.pressure_origin=first_observed` selects the first observed value. Retain the same cached images for exact comparisons of archived runs.

## Train and evaluate

```bash
python main.py --config config/train_matched.yaml
python main.py --config config/infer.yaml
python main.py --config config/evaluate.yaml
python main.py --config config/infer_separate.yaml
python main.py --config config/evaluate_separate.yaml
```

Matched training pairs initialization, batches and augmentation across three seeds, checks forecast-branch equality and saves final-epoch checkpoints. Standalone configurations cover forecasting, RGB classification, sensor classification, fusion classification, separate models and joint training. Select the saved checkpoints in the inference YAML.

Inference averages seed probabilities before camera aggregation. Each monitoring system applies its own threshold, confirmation timers and warning state. Compare fusion-system rows from the joint and separate evaluations using the generated `outcomes.csv` and per-record timelines. A/C/D/E support training, B/F development, and previously examined G/H source-rig follow-up.

## Customize

```bash
python main.py --config config/smoke_train.yaml
python main.py --config config/train_sensor.yaml --set experiment.device=cpu --set experiment.precision=float32 --dry-run
python -m unittest discover -s tests -v
```

Each experiment class exposes `run()`. `_target_` selects classes/functions, encoder `inputs` bind batch fields, and head `routes` define feature sharing. Use `include` for configuration inheritance, `_replace_: true` for mapping replacement, `${...}` for references, and repeatable `--set` for overrides. Select a new or empty output directory for each run. `convert_reference.yaml` supports importing local reference checkpoints through explicit parameter mappings.

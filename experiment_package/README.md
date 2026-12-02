# MMEV experiments

Configurable RGB/sensor preparation, separate and shared-encoder training, inference and warning evaluation. The implementation is self-contained; it does not import the original local training package. Original measurements must be obtained from the sources in [`../labels/public_v1/sources.csv`](../labels/public_v1/sources.csv). Author-derived labels are in [`../labels/public_v1/`](../labels/public_v1/).

## Layout

```text
main.py                 one experiment entry point
config/                 paths, models, training, inference, evaluation
config/models/          encoder inputs and head dependencies
mmev/                   data, models, losses, training, inference, warnings
tests/                  temporal, configuration and model contracts
../labels/public_v1/    event times, clip offsets, splits, decision labels
../runs/package/        generated local artifacts (excluded from Git)
```

## Environment

Use Python 3.11 and install PyTorch for the intended CPU/CUDA environment, then:

```bash
python -m pip install numpy==2.3.5 pandas==2.3.3 pyarrow==25.0.1 PyYAML==6.0.3 Pillow==12.3.0
```

`config/environment.yaml` records the tested versions, including PyTorch 2.11.0+cu128 on RTX 5080. Frame extraction requires `ffmpeg` and `ffprobe` on PATH. An Excel reader additionally requires its pandas engine. Run commands below inside `experiment_package/`.

## Inputs and preparation

Edit `config/base.yaml` and `prepare_sensors.yaml` for local paths. Native sensor tables need an elapsed-seconds column and the physical source columns listed in YAML. CSV and Parquet are supported directly. A source-specific reader can be injected, e.g. `_target_: pandas.read_excel`, `_partial_: true`, `sheet_name: ...`, with `time_scale`, `time_origin: first`, column mappings and units set explicitly. The package does not download data or infer undocumented source clocks. The supplied sensor mapping targets the reactor's previously imported native schema.

```bash
python main.py --config config/prepare_sensors.yaml
python main.py --config config/extract_frames.yaml
python main.py --config config/prepare.yaml
```

Video paths in `clips.csv` are relative to `extract_frames.yaml`'s `source_root`. Decoded frame timestamps are retained, reviewed per-clip offsets are applied, and RGB histories remain inside one clip. The manifest columns are `experiment_id,camera_id,clip_id,frame_id,video_time_s,image_path`. An existing manifest with these columns can replace extraction. Sensor grids have `time_s,samples` and configured physical channels; NaN denotes unavailable channels.

The default cache builder retains published reactor decision times and task masks. Set `experiment.decision_labels=null` to derive new decision rows from the event table. This creates a new sampling protocol; do not silently substitute it for the published sample selection. Normalization uses A/C/D/E only. For external preparation, set the desired splits, `decision_labels=null`, and `normalizer` to the training cache's `normalizer.json`; supply the corresponding sensor grids and frame manifest.

The historical pressure origin is the first-60-s median; it is not prospective before 60 s. `experiment.pressure_origin=first_observed` is available as an explicitly different preprocessing choice. Re-decoding/re-encoding images can change pixels: keep original cached inputs when comparing exact archived runs.

## Training and evaluation

```bash
python main.py --config config/train_matched.yaml
python main.py --config config/infer.yaml
python main.py --config config/evaluate.yaml
python main.py --config config/infer_separate.yaml
python main.py --config config/evaluate_separate.yaml
```

Matched training pairs initialization, batches and augmentation across three seeds, checks the unchanged forecast branch, and saves the final epoch. Standalone `train_forecast`, `train_rgb`, `train_sensor`, `train_fusion`, `train_separate` and `train_joint` YAMLs are also supplied. Their runs use different output directories; point inference at the intended checkpoints. B/F are development records; G/H are previously examined follow-up records, not an untouched test.

Inference averages seed probabilities before camera aggregation. Each evaluation system maintains its own warning state. Camera expiry, missing-input gates, fallback, threshold and confirmation holds are configurable. `outcomes.csv` and per-record timelines are written locally, separately from the source package and labels. `infer.yaml` defaults to the joint ensemble; `infer_separate.yaml` evaluates the independent models. Compare the fusion-system rows across these outputs for the matched training comparison.

## Overrides and extension

```bash
python main.py --config config/smoke_train.yaml --set paths.cache=../analysis/harmonized_v3/cache
python main.py --config config/train_sensor.yaml --set experiment.device=cpu --set experiment.precision=float32 --dry-run
python -m unittest discover -s tests -v
```

Every experiment class exposes `run()`. YAML `_target_` imports a class/function by its module path; add an implementation and configure it without changing `main.py`. Encoder `inputs` bind batch keys, and head `routes` specify shared or independent features. `include` merges settings, `_replace_: true` replaces a mapping, `${...}` resolves typed references, and repeatable `--set` changes individual values. Outputs require a new or empty directory.

`convert_reference.yaml` imports existing local checkpoints through explicit state-prefix mappings; it is optional and no weights are distributed. Validation covered reference-checkpoint output parity, sensor-window parity and a short real-data training/inference/evaluation run. This release covers the core pipeline and is not a fresh execution of every experiment reported in the paper. Historical auxiliary analyses and results reports are managed separately from this package.

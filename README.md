# Video–sensor TR timing

Code and annotations for evaluating **when video–sensor monitoring produces warnings relative to battery venting and thermal runaway**.

**Paper:** *An exploratory evaluation of event timing in video–sensor monitoring for lithium-ion battery thermal runaway.*

The study aligns RGB clips with sensor histories, constructs event-based labels, and compares separate and joint model training. Evaluation relates warnings to venting and thermal-runaway references while accounting for observation availability, alignment and temporal confirmation.

| Directory | Purpose |
|---|---|
| [`experiment_package/`](experiment_package/) | YAML-configured preprocessing, training, inference and warning evaluation |
| [`labels/public_v1/`](labels/public_v1/) | Event references, clip offsets, experiment splits and decision labels for model training and evaluation |

The annotations describe 44 records across five public datasets and include 71,751 reactor decision labels. Tasks cover venting within the next 30 s, three-stage classification and event-level warning timing.

Start with the [execution guide](experiment_package/README.md). The [label guide](labels/public_v1/README.md) defines the annotations and their evaluation roles; [source links](labels/public_v1/sources.csv) provide access to the underlying datasets.

# MMEV code and derived labels

Public experiment code and author-derived labels for RGB/sensor thermal-runaway warning evaluation using existing public datasets. No original battery measurements were collected for this work.

- [`experiment_package/`](experiment_package/): a single Python entry point, YAML configurations, modular data/model/training/inference/warning implementations and tests. See its README for setup and execution.
- [`labels/public_v1/`](labels/public_v1/): event references, clip offsets, record roles and 71,751 reactor decision labels, with source links and annotation definitions.

Raw recordings, sensor measurements, decoded frames, caches, model weights and experiment result files are not included. Obtain original data from the sources listed in the label directory. This repository contains only the code/label release; manuscript and report history is kept separately.

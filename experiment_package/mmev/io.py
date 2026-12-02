import hashlib
import json
from pathlib import Path
import platform
import importlib.metadata
import numpy as np
import pandas as pd


# Load a local table by its declared file format.
def read_table(path):
    path = Path(path)
    readers = {'.csv': pd.read_csv, '.parquet': pd.read_parquet}
    if path.suffix not in readers:
        raise ValueError(f'Unsupported table: {path.suffix}')
    return pd.read_csv(path, float_precision='round_trip', low_memory=False) if path.suffix == '.csv' else readers[path.suffix](path)


# Serialize JSON without nonstandard NaN values.
def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Convert array scalars and undefined metrics into portable JSON values.
    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple, np.ndarray)):
            return [clean(v) for v in item]
        if isinstance(item, np.generic):
            return clean(item.item())
        if isinstance(item, float) and not np.isfinite(item):
            return None
        return str(item) if isinstance(item, Path) else item

    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False), encoding='utf-8')


# Hash local inputs without loading large arrays into memory.
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


# Record the environment and immutable input identities for an experiment.
def provenance(paths=()):
    packages = {}
    for name in ('torch', 'numpy', 'pandas', 'pyarrow', 'PyYAML', 'Pillow', 'scikit-learn'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {'python': platform.python_version(), 'platform': platform.platform(), 'packages': packages,
            'inputs': {str(Path(path).resolve()): sha256(path) for path in sorted(set(map(str, paths)))}}


# Create a fresh output folder without overwriting another experiment.
def fresh_directory(path):
    path = Path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Output must be empty: {path}')
    path.mkdir(parents=True, exist_ok=True)
    return path

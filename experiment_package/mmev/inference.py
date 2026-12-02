from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .config import instantiate
from .io import fresh_directory, provenance, write_json
from .training import to_device


# Convert explicit legacy module mappings into a portable graph checkpoint.
class CheckpointConversionExperiment:
    # Store model recipes and source-to-target state prefixes.
    def __init__(self, output, models):
        self.output, self.models = output, models

    # Require every target parameter and buffer to be supplied exactly once.
    def run(self):
        output = fresh_directory(self.output)
        files, summaries = [], {}
        for name, settings in self.models.items():
            model = instantiate(settings['model'])
            converted = {}
            for mapping in settings['mappings']:
                path = Path(mapping['checkpoint'])
                files.append(path)
                source = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
                prefix = mapping['source'] + '.'
                values = {mapping['target'] + '.' + key[len(prefix):]: value for key, value in source.items() if key.startswith(prefix)}
                if not values or set(values) & set(converted):
                    raise ValueError(f'Empty or overlapping checkpoint mapping: {mapping}')
                converted.update(values)
            model.load_state_dict(converted, strict=True)
            torch.save({'model_spec': settings['model'], 'state_dict': model.state_dict()}, output / f'{name}.pt')
            summaries[name] = sum(parameter.numel() for parameter in model.parameters())
        write_json(output / 'provenance.json', provenance(files))
        return {'output': str(output), 'parameters': summaries}


# Run probability ensembles before any camera aggregation or warning policy.
class InferenceExperiment:
    # Bind checkpoints, configurable input streams and output precision.
    def __init__(self, output, checkpoints, streams, batch_size=32, workers=0, device='cuda', precision='bfloat16', threads=8):
        self.output, self.checkpoints, self.streams = output, checkpoints, streams
        self.batch, self.workers, self.device = batch_size, workers, torch.device(device)
        self.precision, self.threads = precision, threads

    # Evaluate each stream and retain metadata separately from model inputs.
    def run(self):
        output = fresh_directory(self.output)
        torch.set_num_threads(self.threads)
        models = []
        for path in self.checkpoints:
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            model = instantiate(checkpoint['model_spec'])
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            models.append(model.to(self.device).eval())
        if not models:
            raise ValueError('At least one checkpoint is required')
        frames, summary = [], {}
        for name, settings in self.streams.items():
            dataset = instantiate(settings['dataset'])
            loader = DataLoader(dataset, batch_size=self.batch, shuffle=False, num_workers=self.workers)
            predictions = {head: [] for head in settings['heads']}
            validity = {head: instantiate(rule) for head, rule in settings.get('validity', {}).items()}
            with torch.inference_mode():
                for batch in loader:
                    batch = to_device(batch, self.device)
                    scores = {head: [] for head in settings['heads']}
                    for model in models:
                        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.precision == 'bfloat16'):
                            logits = model(batch, settings['heads'])
                        for head, values in logits.items():
                            probability = torch.sigmoid(values.float()) if head in model.scalar_heads else torch.softmax(values.float(), 1)
                            scores[head].append(probability)
                    for head in predictions:
                        mean = torch.stack(scores[head]).mean(0)
                        if head in validity:
                            mean[~validity[head](batch)] = torch.nan
                        predictions[head].append(mean.cpu().numpy())
            meta = dataset.selected_meta.copy()
            if not len(meta):
                raise ValueError(f'Empty inference stream: {name}')
            columns = [column for column in ('sample_id', 'experiment_id', 'camera_id', 'clip_id', 'decision_time_s') if column in meta]
            table = meta[columns].copy()
            for field in ('camera_id', 'clip_id'):
                if field not in table:
                    table[field] = ''
            for head, chunks in predictions.items():
                values = np.concatenate(chunks)
                if values.ndim == 1:
                    table[head] = values
                else:
                    for label in range(values.shape[1]):
                        table[f'{head}_{label}'] = values[:, label]
            frames.append(table)
            summary[name] = len(table)
        pd.concat(frames, ignore_index=True).to_parquet(output / 'predictions.parquet', index=False)
        write_json(output / 'provenance.json', provenance(self.checkpoints))
        write_json(output / 'inputs.json', self.streams)
        return {'output': str(output), 'streams': summary, 'ensemble_size': len(models)}

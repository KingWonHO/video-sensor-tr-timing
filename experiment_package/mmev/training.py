import copy
import itertools
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from .config import instantiate
from .io import fresh_directory, provenance, write_json


# Move tensors to the configured device while retaining metadata values.
def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}


# Resolve a registered submodule through its configured dotted name.
def module_at(model, path):
    return model.get_submodule(path)


# Train arbitrary model graphs on configured task streams and paired batches.
class TrainingExperiment:
    # Keep construction recipes until the seed and device are initialized.
    def __init__(self, output, models, streams, optimizer, seeds=(0,), epochs=6, batch_size=32, workers=0,
                 device='cuda', precision='bfloat16', primary_stream='stage', scheduler=None,
                 initialization=(), equality_controls=(), allowed_train=(), max_steps=None, hash_inputs=True, threads=8):
        self.output, self.models, self.streams = output, models, streams
        self.optimizer, self.scheduler = optimizer, scheduler
        self.seeds, self.epochs, self.batch_size, self.workers = seeds, epochs, batch_size, workers
        self.device, self.precision, self.primary_stream = torch.device(device), precision, primary_stream
        self.initialization, self.controls = initialization, equality_controls
        self.allowed_train, self.max_steps, self.hash_inputs, self.threads = set(allowed_train), max_steps, hash_inputs, threads
        if epochs < 1 or batch_size < 1 or (max_steps is not None and max_steps < 1):
            raise ValueError('Training lengths must be positive')
        if self.primary_stream not in streams:
            raise ValueError('Primary stream is not configured')

    # Execute each seed once without replacing an existing run.
    def run(self):
        root = fresh_directory(self.output)
        datasets = {key: instantiate(value['dataset']) for key, value in self.streams.items()}
        files = []
        for dataset in datasets.values():
            actual = set(dataset.selected_meta.experiment_id)
            if not self.allowed_train or not actual <= self.allowed_train:
                raise ValueError(f'Training records outside explicit allowlist: {actual - self.allowed_train}')
            if hasattr(dataset, 'source_files'):
                files.extend(dataset.source_files())
        write_json(root / 'environment.json', provenance(files if self.hash_inputs else ()))
        write_json(root / 'protocol.json', {'seeds': self.seeds, 'epochs': self.epochs, 'batch_size': self.batch_size,
                    'allowed_train': sorted(self.allowed_train), 'models': self.models, 'streams': self.streams,
                    'optimizer': self.optimizer, 'scheduler': self.scheduler, 'max_steps': self.max_steps,
                    'checkpoint_selection': 'final epoch only', 'input_hashing': self.hash_inputs})
        results = [self._seed(root, datasets, seed) for seed in self.seeds]
        write_json(root / 'summary.json', results)
        return {'output': str(root), 'runs': results}

    # Pair initialization and stochastic operations for one training seed.
    def _seed(self, root, datasets, seed):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(self.threads)
        torch.use_deterministic_algorithms(True)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.benchmark = False
        generator = torch.Generator().manual_seed(seed)
        models = {name: instantiate(spec) for name, spec in self.models.items()}
        for mapping in self.initialization:
            source = module_at(models[mapping['source_model']], mapping['source'])
            target = module_at(models[mapping['target_model']], mapping['target'])
            target.load_state_dict(copy.deepcopy(source.state_dict()), strict=True)
        for model in models.values():
            model.to(self.device).train()
        loaders = {name: DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=True,
                    num_workers=self.workers, persistent_workers=self.workers > 0,
                    pin_memory=self.device.type == 'cuda', generator=torch.Generator().manual_seed(seed))
                   for name, dataset in datasets.items()}
        if any(len(loader) == 0 for loader in loaders.values()):
            raise ValueError('Each training stream needs at least one complete batch')
        steps = len(loaders[self.primary_stream])
        if self.max_steps is not None:
            steps = min(steps, self.max_steps)
        optimizers = {name: instantiate(self.optimizer, params=model.parameters()) for name, model in models.items()}
        schedules = {name: instantiate(self.scheduler, optimizer=optimizer, total_steps=self.epochs * steps)
                     for name, optimizer in optimizers.items()} if self.scheduler else {}
        losses, transforms = {}, {}
        for name, settings in self.streams.items():
            losses[name] = {head: instantiate(spec) for head, spec in settings['losses'].items()}
            for loss in losses[name].values():
                loss.fit(datasets[name], self.device)
            transforms[name] = instantiate(settings['transform']) if settings.get('transform') else None
        history, started = [], time.monotonic()
        for epoch in range(self.epochs):
            iterators = {name: iter(loader) if name == self.primary_stream else itertools.cycle(loader) for name, loader in loaders.items()}
            totals = {name: 0.0 for name in models}
            for step in range(steps):
                batches = {}
                for name in self.streams:
                    batch = to_device(next(iterators[name]), self.device)
                    if transforms[name]:
                        transforms[name](batch, generator)
                    batches[name] = batch
                cpu_rng = torch.get_rng_state()
                cuda_rng = torch.cuda.get_rng_state_all() if self.device.type == 'cuda' else None
                for name, model in models.items():
                    torch.set_rng_state(cpu_rng)
                    if cuda_rng is not None:
                        torch.cuda.set_rng_state_all(cuda_rng)
                    optimizers[name].zero_grad(set_to_none=True)
                    for stream, settings in self.streams.items():
                        heads = [head for head in settings['losses'] if head in model.heads]
                        if not heads:
                            continue
                        enabled = self.precision != 'float32'
                        dtype = {'bfloat16': torch.bfloat16, 'float32': torch.float32}[self.precision]
                        with torch.autocast(self.device.type, dtype=dtype, enabled=enabled):
                            outputs = model(batches[stream], heads)
                            loss = sum(losses[stream][head](outputs[head], batches[stream]) * settings.get('weights', {}).get(head, 1) for head in heads)
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f'Nonfinite loss: {name}/{stream}')
                        loss.backward()
                        totals[name] += float(loss.detach())
                    optimizers[name].step()
                    if name in schedules:
                        schedules[name].step()
                if step % 100 == 0:
                    print(f'seed={seed} epoch={epoch + 1}/{self.epochs} step={step + 1}/{steps}', flush=True)
            controls = []
            for control in self.controls:
                left = module_at(models[control['left_model']], control['left']).state_dict()
                right = module_at(models[control['right_model']], control['right']).state_dict()
                if left.keys() != right.keys() or any(not torch.equal(left[key], right[key]) for key in left):
                    raise AssertionError(f'Paired equality control failed: {control}')
                controls.append(True)
            history.append({'epoch': epoch + 1, 'loss': {key: value / steps for key, value in totals.items()}, 'equality_controls': controls})
            write_json(root / f'seed{seed}' / 'progress.json', history)
        folder = root / f'seed{seed}'
        folder.mkdir(exist_ok=True)
        for name, model in models.items():
            torch.save({'model_spec': self.models[name], 'state_dict': model.cpu().state_dict(),
                        'seed': seed, 'epochs': self.epochs, 'steps': self.epochs * steps}, folder / f'{name}.pt')
        return {'seed': seed, 'steps': self.epochs * steps, 'seconds': time.monotonic() - started, 'history': history,
                'parameters': {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}}

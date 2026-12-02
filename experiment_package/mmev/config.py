import copy
import functools
import importlib
import os
from pathlib import Path
import re
import yaml


# Merge inherited settings while allowing explicit subtree replacement.
def merge(left, right):
    if not isinstance(right, dict):
        return copy.deepcopy(right)
    if right.get('_replace_', False):
        left = {}
    result = copy.deepcopy(left) if isinstance(left, dict) else {}
    for key, value in right.items():
        if key != '_replace_':
            result[key] = merge(result.get(key), value)
    return result


# Instantiate a configured class or function without a model-name switch.
def instantiate(spec, **overrides):
    if isinstance(spec, list):
        return [instantiate(item) for item in spec]
    if not isinstance(spec, dict):
        return spec
    if '_target_' not in spec:
        return {key: instantiate(value) for key, value in spec.items()}
    module, name = spec['_target_'].rsplit('.', 1)
    target = getattr(importlib.import_module(module), name)
    kwargs = {key: value for key, value in spec.items() if not key.startswith('_')}
    if spec.get('_recursive_', True):
        kwargs = {key: instantiate(value) for key, value in kwargs.items()}
    kwargs.update(overrides)
    if spec.get('_partial_', False):
        return functools.partial(target, **kwargs)
    return target(**kwargs)


# Resolve YAML inheritance, typed references and command-line overrides.
class Configuration:
    @classmethod
    # Read YAML safely and reject cyclic inheritance.
    def _read(cls, path, stack=()):
        path = Path(path).resolve()
        if path in stack:
            raise ValueError(f'Cyclic include: {path}')
        document = yaml.safe_load(path.read_text(encoding='utf-8'))
        if not isinstance(document, dict):
            raise ValueError(f'Expected a mapping: {path}')
        parents = document.pop('include', [])
        if isinstance(parents, str):
            parents = [parents]
        result = {}
        for parent in parents:
            result = merge(result, cls._read(path.parent / parent, (*stack, path)))
        return merge(result, document)

    @classmethod
    # Resolve all references against the final merged configuration.
    def load(cls, path, overrides=()):
        path = Path(path).resolve()
        document = cls._read(path)
        document['config_dir'] = str(path.parent)
        for override in overrides:
            key, separator, value = override.partition('=')
            if not separator:
                raise ValueError('Override must be dotted.key=value')
            cursor = document
            parts = key.split('.')
            for part in parts[:-1]:
                cursor = cursor.setdefault(part, {})
            cursor[parts[-1]] = yaml.safe_load(value)
        pattern = re.compile(r'\$\{([^}]+)\}')

        # Look up one value and detect recursive references.
        def lookup(key, stack):
            if key in stack:
                raise ValueError(f'Cyclic reference: {key}')
            if key.startswith('env:'):
                return os.environ[key[4:]]
            value = document
            for part in key.split('.'):
                value = value[part]
            return resolve(value, (*stack, key))

        # Preserve YAML types when a value consists of one reference.
        def resolve(value, stack=()):
            if isinstance(value, dict):
                return {key: resolve(item, stack) for key, item in value.items()}
            if isinstance(value, list):
                return [resolve(item, stack) for item in value]
            if not isinstance(value, str):
                return value
            match = pattern.fullmatch(value)
            if match:
                return copy.deepcopy(lookup(match[1], stack))
            return pattern.sub(lambda m: str(lookup(m[1], stack)), value)

        return resolve(document)

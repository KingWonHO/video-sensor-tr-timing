import torch
from torch import nn
from torch.nn import functional as F


# Encode masked sensor histories with configurable temporal convolutions.
class SensorEncoder(nn.Module):
    # Build temporal filters and the mean/latest projection.
    def __init__(self, channels, widths=(32, 64, 64, 128, 128), kernels=(5, 5, 5, 3, 3), strides=(1, 2, 2, 2, 1), features=128):
        super().__init__()
        if not len(widths) == len(kernels) == len(strides) or not widths:
            raise ValueError('Convolution specifications must have equal nonzero lengths')
        blocks, previous = [], channels + 1
        for width, kernel, stride in zip(widths, kernels, strides):
            blocks.append(nn.Sequential(nn.Conv1d(previous, width, kernel, stride, kernel // 2, bias=False), nn.BatchNorm1d(width), nn.GELU()))
            previous = width
        self.net = nn.Sequential(*blocks)
        self.proj = nn.Sequential(nn.Linear(2 * widths[-1], features), nn.GELU())

    # Pool only observed steps while retaining the latest feature.
    def forward(self, values, mask):
        mask = mask.float()
        hidden = self.net(torch.cat([values * mask[..., None], mask[..., None]], 2).transpose(1, 2))
        observed = F.adaptive_max_pool1d(mask[:, None], hidden.shape[-1]).squeeze(1)
        mean = (hidden * observed[:, None]).sum(-1) / observed.sum(-1, keepdim=True).clamp_min(1)
        return self.proj(torch.cat([mean, hidden[..., -1]], 1))


# Encode RGB clips with shared spatial filters and temporal summaries.
class RGBEncoder(nn.Module):
    # Build the configurable frame encoder and temporal projection.
    def __init__(self, widths=(32, 64, 96, 128), stem=24, features=128, center=.5, scale=.25):
        super().__init__()
        if not widths or scale <= 0:
            raise ValueError('RGB widths must be nonempty and scale positive')
        layers = [nn.Conv2d(3, stem, 5, 2, 2, bias=False), nn.BatchNorm2d(stem), nn.ReLU(inplace=True)]
        previous = stem
        for width in widths:
            layers.append(nn.Sequential(nn.Conv2d(previous, width, 3, 2, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True), nn.Conv2d(width, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(inplace=True)))
            previous = width
        self.frame = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.proj = nn.Sequential(nn.Linear(3 * widths[-1], features), nn.GELU())
        self.center, self.scale = center, scale

    # Combine the masked mean, latest frame and first-to-latest change.
    def forward(self, frames, mask):
        count, steps = frames.shape[:2]
        pixels = frames.reshape(count * steps, *frames.shape[2:]).permute(0, 3, 1, 2).float().div(255).sub(self.center).div(self.scale)
        features = self.frame(pixels).reshape(count, steps, -1)
        observed = mask.float()
        mean = (features * observed[..., None]).sum(1) / observed.sum(1, keepdim=True).clamp_min(1)
        first = features[torch.arange(count, device=features.device), observed.argmax(1)]
        last = features[:, -1]
        return self.proj(torch.cat([mean, last, last - first], 1))


# Connect configurable encoders and heads through named feature dependencies.
class FeatureGraph(nn.Module):
    # Retain shared module instances through encoder names in each head route.
    def __init__(self, encoders, heads, inputs, routes, scalar_heads=()):
        super().__init__()
        self.encoders, self.heads = nn.ModuleDict(encoders), nn.ModuleDict(heads)
        self.inputs, self.routes, self.scalar_heads = inputs, routes, set(scalar_heads)
        if set(heads) != set(routes) or set(encoders) != set(inputs):
            raise ValueError('Every head and encoder requires a route or input binding')
        for route in routes.values():
            if not route or any(name not in encoders for name in route):
                raise ValueError(f'Unknown encoder route: {route}')

    # Compute shared features once for the requested heads.
    def forward(self, batch, heads=None):
        features, outputs = {}, {}
        for name in self.heads if heads is None else heads:
            route = self.routes[name]
            for encoder in route:
                if encoder not in features:
                    features[encoder] = self.encoders[encoder](*(batch[key] for key in self.inputs[encoder]))
            hidden = torch.cat([features[encoder] for encoder in route], 1)
            output = self.heads[name](hidden)
            outputs[name] = output.squeeze(-1) if name in self.scalar_heads else output
        return outputs


# Create an ordinary classifier head with optional hidden projection.
class ClassificationHead(nn.Sequential):
    # Keep layer ordering compatible with the reference checkpoints.
    def __init__(self, inputs, outputs, hidden=None, dropout=.2):
        layers = [nn.Dropout(dropout), nn.Linear(inputs if hidden is None else hidden, outputs)]
        super().__init__(*(layers if hidden is None else [nn.Linear(inputs, hidden), nn.GELU(), nn.Sequential(*layers)]))

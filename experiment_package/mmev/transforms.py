import torch


# Apply configured sample transforms in order with a reproducible generator.
class Compose:
    # Retain an arbitrary list of transform instances.
    def __init__(self, transforms=()):
        self.transforms = transforms

    # Modify one batch through the configured transform sequence.
    def __call__(self, batch, generator):
        for transform in self.transforms:
            transform(batch, generator)


# Drop sensor values and their availability flags together.
class ChannelDropout:
    # Configure the drop probability, channel groups and affected histories.
    def __init__(self, probability, groups, keys=('long', 'short')):
        self.probability, self.groups, self.keys = probability, groups, keys
        if not 0 <= probability <= 1 or not groups:
            raise ValueError('Invalid channel dropout settings')

    # Share each sample's channel mask across both sensor histories.
    def __call__(self, batch, generator):
        keys = [key for key in self.keys if key in batch]
        count, channels = batch[keys[0]].shape[0], batch[keys[0]].shape[-1]
        keep = torch.ones(count, channels)
        picked = torch.randint(0, len(self.groups), (count,), generator=generator)
        hit = torch.rand(count, generator=generator) < self.probability
        for group, columns in enumerate(self.groups):
            rows = torch.nonzero(hit & (picked == group)).squeeze(1)
            keep[rows[:, None], torch.tensor(columns)[None, :]] = 0
        for key in keys:
            batch[key] = batch[key] * keep.to(batch[key].device, batch[key].dtype)[:, None]


# Apply identical spatial augmentation to every frame in a clip history.
class RGBAugmentation:
    # Configure the horizontal flip and circular translation range.
    def __init__(self, max_shift=8, flip_probability=.5):
        self.max_shift, self.flip_probability = max_shift, flip_probability

    # Transform RGB pixels without changing their temporal order.
    def __call__(self, batch, generator):
        rgb = batch['rgb']
        flip = (torch.rand(rgb.shape[0], generator=generator) < self.flip_probability).to(rgb.device)
        rgb[flip] = rgb[flip].flip(3)
        dy, dx = (int(v) for v in torch.randint(-self.max_shift, self.max_shift + 1, (2,), generator=generator))
        batch['rgb'] = torch.roll(rgb, (dy, dx), (2, 3))

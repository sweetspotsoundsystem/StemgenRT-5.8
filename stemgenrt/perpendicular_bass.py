"""A bounded Bass-to-Other correction with a per-block test on the actual samples."""
import copy

import torch
from torch import nn

from .rhythm_sum import pack

BLOCK = 2048
EDGE = 128
ARMS = ("level", "acoustic")
CONTROLS = ("unchanged", "quarter", "full")
FEATURES = 17 + 6 * 4
WIDTH = 32


def _blocks(x):
    return x[..., :x.size(-1) // BLOCK * BLOCK].unflatten(-1, (-1, BLOCK)).transpose(-2, -3)


def _energy(z):
    return z.double().square().sum((-2, -1))


def _inner(a, b):
    return (a * b).sum((-2, -1), keepdim=True)


def geometry(dry, stems):
    """Return the transferable component as [batch, block, stereo, sample] in float64."""
    if (dry.ndim != 3 or dry.shape[1] != 2 or not dry.size(0) or dry.size(-1) < BLOCK
            or stems.shape != (dry.size(0), 4, 2, dry.size(-1)) or dry.device != stems.device
            or dry.dtype != torch.float32 or stems.dtype != torch.float32):
        raise ValueError("Need aligned stereo float32 input and four source images")
    if not torch.isfinite(dry).all() or not torch.isfinite(stems).all():
        raise ValueError("Nonfinite separator output")
    d, bass, v, other = stems.unbind(1)
    if not torch.equal(other, dry - ((d + bass) + v)):
        raise ValueError("The fourth input must be the exact residual")
    t = torch.arange(BLOCK, dtype=torch.float64, device=dry.device)
    fade = (torch.minimum(t, BLOCK - 1 - t) / EDGE).clamp(max=1.)
    w = (.5 - .5 * torch.cos(torch.pi * fade))
    x, b, o = (_blocks(a).double() for a in (dry, bass, other))
    first = x / _inner(w * x, x).clamp_min(1.e-250).sqrt()
    total = b + o
    rem = total - _inner(w * first, total) * first
    norm = _inner(w * rem, rem)
    second = torch.where(norm > 1.e-20 * _inner(w * total, total),
                         rem / norm.clamp_min(1.e-250).sqrt(), 0.)
    independent = b - _inner(w * first, b) * first - _inner(w * second, b) * second
    return -w * independent


def _features(dry, stems, change):
    """Use only the dry stereo signal and predicted outputs, without true-source labels."""
    x = torch.cat((_blocks(dry)[:, None].double(), _blocks(stems).double(), change[:, None]), 1)
    batch, _, blocks = x.shape[:3]
    e = _energy(x) / (2 * BLOCK)
    levels = torch.log((e + 1.e-10) / (e[:, :1] + 1.e-10)).clamp(-16., 8.)
    absolute = (.1 * torch.log(e[:, :1] + 1.e-10))
    norm = x[:, :5] / (_energy(x[:, :5]) + 1.e-20).sqrt()[..., None, None]
    corr = torch.stack([(norm[:, i] * norm[:, j]).sum((-2, -1))
                        for i in range(5) for j in range(i + 1, 5)], 1)
    side = .5 * (x[..., 0, :] - x[..., 1, :]).square().sum(-1) / (_energy(x) + 1.e-20)
    hann = torch.hann_window(BLOCK, dtype=torch.float64, device=x.device)
    z = torch.fft.rfft(x * hann)
    energy = z.abs().square().sum(-2)
    energy[..., 1:-1] *= 2
    total = energy.sum(-1).clamp_min(1.e-20)
    bands = [energy[..., :((hz * BLOCK + 44099) // 44100)].sum(-1) / total
             for hz in (150, 250, 1000)]
    raw = torch.cat((absolute, levels, corr, side, *bands), 1)
    if raw.shape != (batch, FEATURES, blocks) or not torch.isfinite(raw).all():
        raise ArithmeticError("Unexpected feature matrix")
    return raw.transpose(1, 2).float().contiguous()


def analyze(dry, stems):
    change = geometry(dry, stems)
    return _features(dry, stems, change), change


class Head(nn.Module):
    """One bounded coefficient per block using the nine-block acoustic neighborhood."""
    def __init__(self, arm, *, device):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("Unknown correction model")
        self.arm = arm
        self.net = nn.Sequential(nn.Linear(2 * FEATURES, WIDTH, device=device), nn.SiLU(),
                                 nn.Linear(WIDTH, 16, device=device), nn.SiLU(),
                                 nn.Linear(16, 1, device=device))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -2.4)

    def forward(self, features):
        if (features.ndim != 3 or features.size(2) != FEATURES or not features.size(1)
                or not features.size(0) or features.dtype != torch.float32
                or not torch.isfinite(features).all()):
            raise ValueError("Invalid feature tensor")
        if self.arm == "level":
            features = torch.cat((features[..., :17], torch.zeros_like(features[..., 17:])), -1)
        # Divide by the actual count to average only available blocks at the ends.
        neighborhood = torch.nn.functional.pad(features, (0, 0, 4, 4)).unfold(1, 9, 1)
        t = torch.arange(features.size(1), device=features.device)
        left, right = (t - 4).clamp_min(0), (t + 5).clamp_max(features.size(1))
        context = neighborhood.sum(-1) / (right - left)[None, :, None]
        return torch.sigmoid(self.net(torch.cat((features, context), -1)).squeeze(-1))

    def specification(self):
        return dict(arm=self.arm, block=BLOCK, edge=EDGE, features=FEATURES, neighborhood=9,
                    parameters=sum(t.numel() for t in self.parameters()))


def heads(device):
    reference = Head(ARMS[0], device=device)
    candidate = copy.deepcopy(reference)
    candidate.arm = ARMS[1]
    return nn.ModuleDict({ARMS[0]:reference, ARMS[1]:candidate})


def distances(dry, values):
    """Squared distances of both images to silence and to the dry waveform."""
    a = _blocks(values[:, (1, 3)]).double()
    return torch.stack((_energy(a), _energy(a - _blocks(dry)[:, None].double())), -1)


def correct(dry, stems, change, gain):
    """Commit a transfer only if all four endpoint distances pass after reconstruction."""
    count = dry.size(-1) // BLOCK
    if (change.shape != (dry.size(0), count, 2, BLOCK) or change.dtype != torch.float64
            or not torch.isfinite(change).all() or change.device != dry.device
            or gain.shape != (dry.size(0), count) or gain.device != dry.device
            or gain.dtype != torch.float32 or not torch.isfinite(gain).all()
            or (gain < 0.).any() or (gain > 1.).any()):
        raise ValueError("Unexpected block direction or transfer strength")
    d, b, v, _ = stems.unbind(1)
    origin = distances(dry, stems)
    proposed = (_blocks(b).double() + gain[..., None, None].double() * change).float()

    def output(blocks):
        joined = blocks.transpose(-2, -3).flatten(-2)
        bass = torch.cat((joined, b[..., count * BLOCK:]), -1)
        return pack(dry, d, bass, v)

    trial = output(proposed)
    safe = (distances(dry, trial) <= origin).all(dim=(1, 3))
    result = output(torch.where(safe[..., None, None], proposed, _blocks(b)))
    if (not torch.isfinite(result).all() or not (distances(dry, result) <= origin).all()
            or not torch.equal(result[:, 0], d) or not torch.equal(result[:, 2], v)
            or not torch.equal(result[..., count * BLOCK:], stems[..., count * BLOCK:])
            or not torch.equal(result[:, 3], dry - ((d + result[:, 1]) + v))):
        raise ArithmeticError("A returned block failed the protection test")
    return result, safe


def alternatives(dry, stems, learned):
    """Compare two frozen strengths and both models on the same input."""
    if tuple(learned) != ARMS:
        raise ValueError("Require both matched models")
    features, change = analyze(dry, stems)
    for name, strength in (("quarter", .25), ("full", 1.)):
        a = features.new_full(features.shape[:2], strength)
        yield name, a, *correct(dry, stems, change, a)
    for name, net in learned.items():
        a = net(features)
        yield name, a, *correct(dry, stems, change, a)


@torch.inference_mode()
def apply_offline(dry, stems, head, *, blocks_per_call=128):
    """Bound scratch space with four context blocks on either side of each output chunk."""
    if (not isinstance(head, Head) or head.training or head.arm not in ARMS
            or next(head.parameters()).device != dry.device or type(blocks_per_call) is not int
            or blocks_per_call < 1 or dry.ndim != 3 or dry.size(1) != 2 or not dry.size(0)
            or dry.shape[-1] < 1 or dry.dtype != torch.float32 or stems.dtype != torch.float32
            or stems.shape != (dry.size(0), 4, 2, dry.size(-1)) or dry.device != stems.device):
        raise ValueError("Expected a frozen correction network and aligned stereo input")
    n = dry.shape[-1] // BLOCK
    out = stems.clone()
    for start in range(0, n, blocks_per_call):
        stop = min(n, start + blocks_per_call)
        lo, hi = max(start - 4, 0), min(stop + 4, n)
        pad = slice(lo*BLOCK, hi*BLOCK)
        features, delta = analyze(dry[..., pad], stems[..., pad])
        center = slice(start - lo, stop - lo)
        gain = head(features)[:, center]
        interval = slice(start*BLOCK, stop*BLOCK)
        out[..., interval], _ = correct(dry[..., interval], stems[..., interval], delta[:, center], gain)
    tail = slice(n*BLOCK, None)
    d, b, v, o = stems[..., tail].unbind(1)
    if (not torch.isfinite(stems[..., tail]).all() or not torch.isfinite(dry[..., tail]).all()
            or not torch.equal(o, dry[..., tail] - ((d + b) + v))):
        raise ValueError("Invalid terminal partial block")
    return out

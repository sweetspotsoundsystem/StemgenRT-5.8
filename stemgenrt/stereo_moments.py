"""Two cosine analyses on samples already available to the streaming separator."""
import math
import torch
from torch import nn
from torch.nn import functional as F

HOP, SHORT, STRIDE, LOW = 128, 32, 16, 64
WINDOWS = HOP // STRIDE + 1
SLOTS = LOW + SHORT * WINDOWS
NORM, FLOOR = .01, 1.e-12
FEATURES, WIDTH, EDGE = 11, 16, 8
LIMIT = .20


def cosine(length, count):
    """Rows of the orthonormal DCT-II, stored in FP32."""
    if type(length) is not int or type(count) is not int or not 0 < count <= length:
        raise ValueError("Invalid basis size")
    return torch.tensor([[math.sqrt((1. if k == 0 else 2.) / length)
                          * math.cos(math.pi * (j + .5) * k / length)
                          for j in range(length)] for k in range(count)], dtype=torch.float32)


def constants():
    sine = torch.tensor([math.sin(math.pi * (j + .5) / SHORT) for j in range(SHORT)], dtype=torch.float32)
    pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    edge = [.5 - .5 * math.cos(j * math.pi / EDGE) for j in range(EDGE)]
    return dict(long_basis=cosine(2 * HOP, LOW), short_basis=cosine(SHORT, SHORT) * sine,
                envelope=torch.tensor(edge + [1.] * (HOP - 2 * EDGE) + edge[::-1], dtype=torch.float32),
                triangle=torch.tensor(pairs, dtype=torch.long).t().contiguous(),
                bins=torch.tensor(list(range(LOW)) + list(range(LOW, LOW + SHORT)) * WINDOWS,
                                  dtype=torch.long))


def analysis(past, current, long_basis, short_basis):
    """Map [N,source,2,128] to [N,352,source,2]. No samples outside these two blocks."""
    bass = F.linear(torch.cat((past, current), -1), long_basis)
    cells = current.reshape(current.size(0), current.size(1), 2, HOP // STRIDE, STRIDE)
    zero = torch.zeros_like(cells[..., :1, :])
    left, right = torch.cat((zero, cells), -2), torch.cat((cells, zero), -2)
    fast = F.linear(torch.cat((left, right), -1), short_basis)
    return torch.cat((bass, fast.flatten(-2)), -1).permute(0, 3, 1, 2)


def synthesis(x, long_basis, short_basis):
    """Return the current half of the long signal plus the overlapped short signal."""
    y = x.permute(0, 2, 3, 1)
    slow = torch.matmul(y[..., :LOW], long_basis[:, HOP:])
    short = y[..., LOW:].reshape(y.size(0), y.size(1), 2, WINDOWS, SHORT)
    fast = torch.matmul(short, short_basis)
    added = fast[..., :-1, STRIDE:] + fast[..., 1:, :STRIDE]
    return slow + added.flatten(-2)


def moments(x, dry, triangle, pooled):
    channels = x.permute(0, 3, 2, 1)
    rows, columns = triangle.unbind(0)
    left, right = (channels.index_select(2, rows) * channels.index_select(2, columns)).unbind(1)
    values = (left + right).transpose(1, 2)
    power = values[..., 0:1] + values[..., 4:5] + values[..., 7:8] + values[..., 9:10]
    ref = dry.square().mean((-1, -2), keepdim=True) + FLOOR
    features = torch.cat((values / (power + NORM * ref), torch.log1p(power / ref)), -1)
    if pooled:
        low, fast = features[:, :LOW], features[:, LOW:]
        features = torch.cat((low.mean(1, keepdim=True).expand_as(low),
                              fast.mean(1, keepdim=True).expand_as(fast)), 1)
    return features


def dense(context):
    # Analysis and synthesis of the four input and three output images.
    slow = (8 * 2 * HOP + 6 * HOP) * LOW
    fast = 14 * WINDOWS * SHORT * SHORT
    # Upper triangles of the Gram matrices, context, token projections, readouts and stereo transfers.
    read = SLOTS * (10 * 2 + FEATURES * WIDTH + 3 * WIDTH * 4 + 3 * 4 * 2)
    return slow + fast + read + 3 * context * WIDTH


class Exchange(nn.Module):
    """A transfer matrix shared by both ears at each of the 352 positions."""
    def __init__(self, context):
        super().__init__()
        for k, v in constants().items():
            self.register_buffer(k, v)
        self.location = nn.Parameter(torch.zeros(LOW + SHORT, WIDTH))
        self.evidence = nn.Linear(FEATURES, WIDTH)
        self.context = nn.ModuleList(nn.Linear(context, WIDTH) for _ in range(3))
        self.out = nn.ModuleList(nn.Linear(WIDTH, 4) for _ in range(3))
        for layer in self.out:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def inspect(self, context):
        if (any(not torch.equal(getattr(self, k).cpu(), v) or getattr(self, k).dtype != v.dtype
                for k, v in constants().items()) or self.location.shape != (LOW + SHORT, WIDTH)
                or len(self.context) != 3 or len(self.out) != 3 or self.evidence.in_features != FEATURES
                or self.evidence.out_features != WIDTH
                or any(m.in_features != context or m.out_features != WIDTH for m in self.context)
                or any(m.in_features != WIDTH or m.out_features != 4 for m in self.out)):
            raise ValueError("Changed local waveform transform")

    def forward(self, past, current, dry, hidden, gate, pooled):
        z = analysis(past, current, self.long_basis, self.short_basis)
        x = moments(z, dry, self.triangle, pooled)
        common = self.evidence(x) + torch.index_select(self.location, 0, self.bins)
        rows = []
        for h, send, read in zip(hidden, self.context, self.out, strict=True):
            rows.append(read(F.silu(common + send(h).unsqueeze(1))))
        weights = LIMIT * torch.tanh(torch.stack(rows, dim=2))
        change = synthesis(weights @ z, self.long_basis, self.short_basis)
        return change * gate[:, :, None, None] * self.envelope

"""Causal transfer between Bass and physical Other using their low-band covariance."""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .filtered_bass import TAPS, filter_impulse

SCHEMA = "bass-other-coherence-v1"
HOP = 128
MOMENT_HOPS = 8
CAP = .075
WEIGHT_COLUMNS = {"magnitude": (0, 1, 2, 3), "signed": (0, 1, 2, 4)}
STATE_NAMES = ("filter_history", "moment_history", "previous_features")


class CoherenceFeatures(nn.Module):
    """Build the same two carriers and five observables for both fitted arms."""
    def __init__(self):
        super().__init__()
        self.register_buffer("kernel", filter_impulse().flip(0).reshape(1, 1, TAPS))
        self.register_buffer("transition", .5 * (1 - torch.cos(torch.arange(HOP, dtype=torch.float32) * (math.pi / (HOP-1)))))

    def initial_state(self, batch, device=None):
        return (torch.zeros(batch, 2, 2, TAPS-1, device=device, dtype=torch.float32),
                torch.zeros(batch, 3, MOMENT_HOPS-1, device=device, dtype=torch.float32),
                torch.zeros(batch, 1, 5, device=device, dtype=torch.float32))

    def forward(self, mixture, dbv, filter_history, moment_history, previous_features):
        drums, bass, vocals = dbv.unbind(dim=1)
        other = mixture - ((drums + bass) + vocals)
        pair = torch.stack((bass, other), dim=1)
        batch = pair.shape[0]
        raw = torch.cat((filter_history, pair), dim=-1)
        filtered = F.conv1d(raw.reshape(batch * 4, 1, -1), self.kernel).reshape_as(pair)
        blocks = filtered.reshape(batch, 2, 2, -1, HOP)
        b, o = blocks.unbind(dim=1)
        moments = torch.stack((b.square().mean((1, 3)), o.square().mean((1, 3)), (b * o).mean((1, 3))), dim=1)
        history = torch.cat((moment_history, moments), dim=-1)
        # The explicit slices also export when the graph input is exactly one hop.
        pooled = sum(history[..., j:j+moments.shape[-1]] for j in range(MOMENT_HOPS)) / MOMENT_HOPS
        bp, op, cross = pooled.unbind(dim=1)
        geometric_power = torch.sqrt((bp * op).clamp_min(0))
        overlap = 2 * geometric_power / (bp + op + 1e-8)
        balance = (bp - op) / (bp + op + 1e-8)
        rho = (cross / (geometric_power + 1e-8)).clamp(-1, 1)
        features = torch.stack((overlap, overlap * balance, overlap * rho.abs(),
                                overlap * rho.square(), overlap * rho), dim=-1)
        previous = torch.cat((previous_features, features[:, :-1]), dim=1)
        ramps = previous[:, :, None] + (features - previous)[:, :, None] * self.transition[None, None, :, None]
        return (filtered, ramps.reshape(batch, -1, 5), raw[..., -(TAPS-1):],
                history[..., -(MOMENT_HOPS-1):], features[:, -1:])


def design(carriers, curves, arm):
    phi = curves[..., list(WEIGHT_COLUMNS[arm])]
    # [batch, stereo, time, two carriers, four features], in stored weight order.
    return (carriers.permute(0, 2, 3, 1)[..., None] * phi[:, None, :, None]).flatten(-2)


class CoherenceReadout(nn.Module):
    """Process aligned stereo mixture and three estimates. Carry the three states across calls."""
    def __init__(self, arm, weights):
        super().__init__()
        values = torch.as_tensor(weights, dtype=torch.float32)
        if (arm not in WEIGHT_COLUMNS or values.shape != (8,) or not torch.isfinite(values).all()
                or values.abs().max() > CAP + 1e-7):
            raise ValueError("Supply eight finite, bounded coefficients for a fitted coherence arm")
        self.arm = arm
        self.features = CoherenceFeatures()
        self.register_buffer("weights", values.clone())

    def initial_state(self, batch, device=None):
        return self.features.initial_state(batch, device)

    def forward(self, mixture, dbv, filter_history, moment_history, previous_features):
        carriers, curves, *state = self.features(mixture, dbv, filter_history, moment_history, previous_features)
        # The two scalar gains suffice at inference without a time-by-eight design matrix.
        gains = curves[..., list(WEIGHT_COLUMNS[self.arm])] @ self.weights.reshape(2, 4).T
        correction = (carriers * gains.permute(0, 2, 1)[:, :, None]).sum(1)
        drums, bass, vocals = dbv.unbind(dim=1)
        bass = bass + correction
        other = mixture - ((drums + bass) + vocals)
        return torch.stack((drums, bass, vocals, other), dim=1), *state


def solve_box(gram, cross):
    """Fit the strictly convex ridge objective by bounded coordinate minimization."""
    gram, cross = np.asarray(gram, dtype=np.float64), np.asarray(cross, dtype=np.float64)
    if (gram.shape != (8, 8) or cross.shape != (8,) or not np.isfinite(gram).all()
            or not np.isfinite(cross).all() or not np.allclose(gram, gram.T, atol=1e-10)):
        raise ValueError("Malformed coherence normal equations")
    ridge = max(.01 * gram.trace() / 8, 1e-12)
    matrix = (gram + gram.T) * .5 + ridge * np.eye(8)
    if np.linalg.eigvalsh(matrix)[0] <= 0:
        raise ValueError("Expected a positive-definite regularized fit")
    w = np.zeros(8)
    for _ in range(10000):
        before = w.copy()
        for j in range(8):
            gradient = matrix[j] @ w + cross[j]
            w[j] = np.clip(w[j] - gradient / matrix[j, j], -CAP, CAP)
        if np.max(np.abs(w-before)) < 1e-12:
            break
    residual = np.max(np.abs(w - np.clip(w - (matrix @ w + cross) / matrix.diagonal(), -CAP, CAP)))
    if residual > 1e-9:
        raise RuntimeError("The bounded fit did not reach its stationarity tolerance")
    return {"coefficients": w.tolist(), "ridge": float(ridge), "stationarity": float(residual),
            "objective_change": float(w @ matrix @ w + 2 * cross @ w)}


def load_readout(path, digest, arm, child_states):
    from .peer_readout_training import read, sha
    if sha(path) != digest:
        raise ValueError("The trained weights differ from the supplied checksum")
    row = read(path)
    if row["schema"] != SCHEMA or row["child_state_sha256"] != child_states:
        raise ValueError("Supply the same three specialist states used during fitting")
    return CoherenceReadout(arm, row["solutions"][arm]["coefficients"]).eval().requires_grad_(False)


def export_readout(model, target):
    import onnx
    from .peer_readout_training import sha
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    inputs = (torch.zeros(1, 2, HOP), torch.zeros(1, 3, 2, HOP), *model.initial_state(1))
    names = ["physical_mixture", "drums_bass_vocals", *STATE_NAMES]
    outputs = ["separated_chunk", *("next_" + n for n in STATE_NAMES)]
    torch.onnx.export(model.cpu().eval(), inputs, target, input_names=names, output_names=outputs,
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(str(target))
    return {"sha256": sha(target), "arm": model.arm, "input_names": names, "output_names": outputs,
            "input_shapes": [list(v.shape) for v in inputs], "physical_alignment_samples": 0,
            "source_order": ["drums", "bass", "vocals", "other"]}

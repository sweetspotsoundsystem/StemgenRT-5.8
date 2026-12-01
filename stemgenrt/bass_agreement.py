"""A hop-local Bass correction fitted from physically aligned mixture and Bass estimates."""
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

SCHEMA = "hop-mixture-agreement-bass-v1"
KNOTS_DB = (8., 20., 32., 44., 56.)
MAX_FRACTION = .5


def basis(mixture, bass):
    """Return one intercept and four cumulative linear ramps per physical stereo hop."""
    x = mixture.reshape(mixture.shape[0], 2, -1, 128)
    residual = x - bass.reshape_as(x)
    input_power = x.square().mean((1, 3))
    error_power = residual.square().mean((1, 3))
    agreement = -10 * torch.log10((error_power + 1e-8) / (input_power + 1e-8))
    ramps = [((agreement - lo) / (hi - lo)).clamp(0., 1.) for lo, hi in zip(KNOTS_DB[:-1], KNOTS_DB[1:])]
    return torch.stack([torch.ones_like(agreement), *ramps], -1)


class BassAgreementGate(nn.Module):
    def __init__(self, coefficients):
        super().__init__()
        weights = torch.tensor(coefficients, dtype=torch.float32)
        if (weights.shape != (5,) or not torch.isfinite(weights).all() or (weights < 0).any()
                or float(weights.double().sum()) > MAX_FRACTION + 1e-7):
            raise ValueError("Require five nonnegative gate coefficients with total at most one half")
        self.register_buffer("coefficients", weights)

    def forward(self, mixture, bass):
        phi = basis(mixture, bass)
        fraction = (phi * self.coefficients).sum(-1)[:, None, :, None]
        residual = (mixture - bass).reshape(mixture.shape[0], 2, -1, 128)
        return bass + (fraction * residual).reshape_as(bass)

    def specification(self):
        return {"schema": SCHEMA, "knots_db": list(KNOTS_DB), "max_fraction": MAX_FRACTION,
                "power_floor": 1e-8, "hop_samples": 128, "coefficients": self.coefficients.detach().cpu().tolist()}


def constrained_fit(gram, linear, *, scalar):
    """Minimize c' Q c + 2 l' c over a nonnegative simplex, including its boundary."""
    gram, linear = np.asarray(gram, dtype=np.float64), np.asarray(linear, dtype=np.float64)
    if (gram.shape != (5, 5) or linear.shape != (5,) or not np.isfinite(gram).all()
            or not np.isfinite(linear).all() or not np.allclose(gram, gram.T, atol=1e-10)):
        raise ValueError("Malformed gate normal equations")
    columns = (0,) if scalar else (1, 2, 3, 4)
    gram = (gram + gram.T) / 2 + .001 * np.eye(5)
    if np.linalg.eigvalsh(gram)[0] <= 0:
        raise ValueError("The regularized error must be convex")
    best = np.zeros(5)
    best_cost = 0.
    for size in range(1, len(columns) + 1):
        for active in itertools.combinations(columns, size):
            sub = gram[np.ix_(active, active)]
            unconstrained = np.linalg.solve(sub, -linear[list(active)])
            direction = np.linalg.solve(sub, np.ones(size))
            at_cap = unconstrained - direction * ((unconstrained.sum() - MAX_FRACTION) / direction.sum())
            for values in (unconstrained, at_cap):
                if values.min() < -1e-9 or values.sum() > MAX_FRACTION + 1e-9:
                    continue
                candidate = np.zeros(5)
                candidate[list(active)] = values.clip(0.)
                total = candidate.sum()
                if total > MAX_FRACTION:
                    candidate *= MAX_FRACTION / total
                cost = float(candidate @ gram @ candidate + 2 * linear @ candidate)
                if cost < best_cost:
                    best_cost, best = cost, candidate
    return best.tolist(), best_cost


def load_gate(path, digest, role, child_states):
    from .checkpoint import file_sha256
    if file_sha256(path) != digest or role not in ("conditional", "scalar"):
        raise ValueError("Supply the fitted gate, its checksum and a recognized arm")
    record = json.loads(Path(path).read_bytes())
    if (record["schema"] != SCHEMA or record["child_state_sha256"] != child_states or
            set(record["child_state_sha256"]) != {"drums", "bass", "vocals"}):
        raise ValueError("Fitted mixture gate belongs to different specialists")
    gate = BassAgreementGate(record["coefficients"][role])
    if ((role == "conditional" and float(gate.coefficients[0]) != 0) or
            (role == "scalar" and torch.count_nonzero(gate.coefficients[1:]))):
        raise ValueError("Fitted coefficients do not implement the selected arm")
    return gate

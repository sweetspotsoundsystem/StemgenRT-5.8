"""Train phase-aware source-spectrum corrections on matched CUDA recordings and physical targets."""
import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F
from . import bass_vocal_coupling as waves, bass_vocal_training as audio, spectral_readout as method
from .context_readout_training import run_study
from .peer_readout_training import allowed

SAMPLED_HOPS = 32


def sampled_hops(address, hop_count, seed, *, count=SAMPLED_HOPS, purpose="spectral-hops"):
    identity = json.dumps([seed, purpose, address], sort_keys=True, separators=(",", ":")).encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(identity).digest(), "big"))
    if not 1 <= count <= hop_count:
        raise ValueError("Require at least one scored hop in each sampling stratum")
    edges = np.linspace(0, hop_count, count + 1, dtype=np.int64)
    return rng.integers(edges[:-1], edges[1:]).tolist()


def students(device):
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Source-spectrum fitting requires CUDA")
    models = {arm: method.SpectralReadout(arm, device=device) for arm in method.RECIPE.arms}
    models["phase"].load_state_dict(models["gain"].state_dict())
    optimizers = {arm: torch.optim.Adam(m.parameters(), lr=method.LR, foreach=False, capturable=True)
                  for arm, m in models.items()}
    return models, optimizers


@torch.no_grad()
def parent_audio(models, wave, warm, *, return_memory=False):
    # Preserve the original split between warmup and scored input. The first emitted hop
    # in the second render supplies the final 128 warmup samples for the new output history.
    extended = [wave[..., warm - method.HISTORY:]]
    memory = []
    scored = wave[..., warm:]
    for child in (models[2], models[3], models[4]):
        prefix = child.render(wave[..., :warm])
        suffix = child.render(F.pad(scored, (0, method.HOP)), prefix.state, return_memory=return_memory)
        if return_memory:
            suffix, sequence = suffix
            memory.append(sequence[:, 1:])
        if not torch.equal(suffix.delayed_mixture[..., method.HOP:], scored):
            raise ValueError("The parent lost physical alignment at the scored boundary")
        warm_output = prefix.deployed[:, 0, ..., -(method.HISTORY - method.HOP):]
        extended.append(torch.cat((warm_output, suffix.deployed[:, 0]), dim=-1))
    physical = torch.stack(extended, dim=1)
    return (physical, torch.cat(memory, dim=-1)) if return_memory else physical


def spectral_loss(carriers, change, bass_ref, vocal_ref, other_ref):
    # Normalize against the whole cell plus a local floor. Quiet bins should not dominate.
    power = carriers.square().sum((1, 2, 5))
    scale = (power + .01 * power.mean(-1, keepdim=True)).clamp_min(1e-7)
    def error(value, floor):
        return (value.square().sum((1, 4)) / floor + 1e-6).sqrt().mean((1, 2))
    bass = error(carriers[:, 1] + change[:, 0] - bass_ref, scale)
    vocals = error(carriers[:, 2] + change[:, 1] - vocal_ref, scale)
    other = error(carriers[:2, 3] - change[:2].sum(1) - other_ref, scale[:2])
    terms = torch.stack((bass[0], vocals[0], other[0], bass[1], vocals[1], other[1], bass[2], vocals[2]))
    return (terms * terms.new_tensor(waves.WEIGHTS)).sum()


def step(plan, parents, pair, models, opts, items, address, seen):
    allowed(plan)
    device = next(pair.parameters()).device
    if device.type != "cuda" or plan["fit_device"] != "cuda":
        raise ValueError("Source-spectrum optimizer updates require the registered GPU")
    wave, bt, vt, ot, identity = audio.materialize(plan, parents, items, address, seen)
    warm = plan["warmup_samples"]
    hops = sampled_hops(address, plan["scored_samples"] // method.HOP, plan["seed"])
    indices = torch.tensor(hops, device=device)
    reference_model = models["gain"]
    def frames(x):
        return x.unfold(-1, method.FFT_SIZE, method.HOP).index_select(-2, indices)
    with torch.no_grad():
        physical = parent_audio(parents, wave.to(device), warm)
        inputs = frames(physical)
        z = reference_model.spectra(inputs)
        carriers = reference_model.carriers(z)
        features = reference_model.features(z[:, 0], carriers)
        refs = [frames(x[..., warm - method.HISTORY:].to(device)) for x in (bt, vt, ot)]
        spectra = [reference_model.spectra(x) for x in refs]
        targets = [r[..., -method.HOP:].flatten(-2) for r in refs]
        mix, drums, bass, vocals = inputs[..., -method.HOP:].flatten(-2).unbind(1)
    reports = {}
    for role, model in models.items():
        opt = opts[role]
        opt.zero_grad(set_to_none=True)
        change = model.spectral_change(features, carriers)
        frequency_loss = spectral_loss(carriers, change, *spectra)
        updated = model.apply_change(inputs, change).flatten(-2)
        waveform, _ = waves.components(updated[:, 0], updated[:, 1], bass, vocals, drums[:2], mix, *targets, "coupled")
        loss = .85 * frequency_loss + .15 * waveform
        if loss.device != device or not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite source-spectrum CUDA objective")
        loss.backward()
        if any(v.device != device or v.grad is None or v.grad.device != device for v in model.parameters()):
            raise RuntimeError("The source-spectrum model or gradient left CUDA")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if any(t.device != device for state in opt.state.values() for t in state.values()):
            raise RuntimeError("A source-spectrum Adam tensor left CUDA")
        reports[role] = {"loss": float(loss.detach()), "spectral_loss": float(frequency_loss.detach()),
                         "waveform_loss": float(waveform.detach()), "gradient_norm": float(norm)}
    return {"address": address, "audio": identity, "spectral_hops": hops, "training_device": str(device), "arms": reports}


def main():
    from . import spectral_readout_evaluation as evaluation
    run_study(method, students, step, evaluation, __doc__)


if __name__ == "__main__":
    main()

"""Measure recurrent carryover after two different histories become the same physical input."""
import hashlib

import torch

from . import recurrent_history_data as config
from .rhythm_frozen import BLOCK
from .rhythm_measurements import ROLES

CONDITIONS = {"stop": 0., "quiet": .25}
# The first digit names the local GRU state, the second the global state.
STATES = ("00", "10", "01", "11")


def inputs(data, name, condition):
    """Generate a matched pair with a common suffix, including its stereo master residual."""
    if condition not in CONDITIONS or name not in config.TARGETS:
        raise ValueError("Unknown history intervention")
    mix, target = data["mixture"], data[name]
    if (mix.shape != (2, config.LENGTH) or target.shape != mix.shape
            or target.dtype != torch.float32 or mix.dtype != torch.float32):
        raise ValueError("Use coincident stereo float32 audio")
    bed = mix - target
    future = CONDITIONS[condition] * target
    common = bed + future
    begin, end = config.CUT - config.CROSSFADE, config.CUT
    ramp = .5 - .5 * torch.cos(torch.arange(1, config.CROSSFADE+1, device=mix.device,
                                            dtype=torch.float64) * (torch.pi / config.CROSSFADE))
    pair = []
    for lead in (bed, mix):
        x = common.clone()
        x[:, :begin] = lead[:, :begin]
        x[:, begin:end] = ((1.-ramp)*lead[:, begin:end] + ramp*common[:, begin:end]).float()
        pair.append(x[None])
    return pair, future


def transplant(destination, source, *, local, global_state):
    """Copy only named GRU state. Keep the recipient's explicit audio and synthesis tails."""
    if not torch.equal(destination.audio_history, source.audio_history):
        raise ValueError("Different explicit input histories")
    return destination._replace(local_hidden=source.local_hidden if local else destination.local_hidden,
                                global_hidden=source.global_hidden if global_state else destination.global_hidden)


def states(absent, present):
    return {
        "00": absent,
        "10": transplant(absent, present, local=True, global_state=False),
        "01": transplant(absent, present, local=False, global_state=True),
        "11": present,
        "transplant": transplant(present, absent, local=True, global_state=True),
        "repeat": present,
    }


def advance(model, x, state=None):
    if (not x.is_cuda or x.shape[:2] != (1, 2) or x.shape[-1] % config.HOP or model.training):
        raise ValueError("Require frozen batch-one CUDA rendering in whole hops")
    results = []
    for seg in x.split(BLOCK, dim=-1):
        out = model.render(seg, state)
        results.append(out.deployed[:, 0])
        state = out.state
    return torch.cat(results, -1), state


def levels(wave):
    pairs = [wave[..., first:last].double().square().sum() for first, last in config.WINDOWS]
    y = torch.stack(pairs)
    if not torch.isfinite(y).all():
        raise ArithmeticError("Non-finite waveform")
    return y.tolist()


def hash_audio(wave):
    return hashlib.sha256(wave.contiguous().cpu().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def measure(peers, data, name, condition):
    pair, target = inputs(data, name, condition)
    low, high = pair
    point = config.SWAP
    if not torch.equal(low[..., config.CUT:], high[..., config.CUT:]):
        raise ArithmeticError("Physical continuation changed between histories")
    model = peers[name]
    initial, actual = (advance(model, x[..., :point])[1] for x in pair)
    duration = config.WINDOWS[-1][-1]
    future = slice(config.ORIGIN, config.ORIGIN + duration)
    # Emitting one hop behind the input, discard the first two output hops.
    scored = slice(config.SKIP, config.SKIP + duration)
    suffix = high[..., point:]

    def follow(net, state):
        return advance(net, suffix, state)[0][0, :, scored]

    voices = {k:follow(model, state) for k, state in states(initial, actual).items()}
    if not torch.equal(voices["repeat"], voices["11"]):
        raise ArithmeticError("Identical-history replay changed")
    if not torch.equal(voices["transplant"], voices["00"]):
        raise ArithmeticError("Unmodelled history remains after replacing both GRUs and clearing tails")
    fixed = {}
    for other in config.TARGETS:
        if other != name:
            branch = peers[other]
            fixed[other] = follow(branch, advance(branch, high[..., :point])[1])

    dry = high[0, :, future]
    truth = target[:, future]
    error, delta = {}, {}
    for k in STATES:
        output = voices[k]
        stems = fixed | {name:output}
        d, b, v = (stems[s] for s in ROLES[:3])
        residual = dry - ((d+b)+v)
        error[k] = {name:levels(output.double()-truth.double()),
                    "other":levels(residual.double()-data["other"][:, future].double())}
        delta[k] = levels(output.double() - voices["00"].double())
    return dict(errors=error, change_from_absent=delta, energy=levels(dry),
                source_energy=levels(truth), future_sha256=hash_audio(high[..., config.CUT:]),
                absent_sha256=hash_audio(low[..., :config.CUT]),
                present_sha256=hash_audio(high[..., :config.CUT]),
                same_audio_history=True, exact_replay=True, exact_transplant=True,
                local_difference=float((actual.local_hidden-initial.local_hidden).double().norm()),
                global_difference=float((actual.global_hidden-initial.global_hidden).double().norm()))

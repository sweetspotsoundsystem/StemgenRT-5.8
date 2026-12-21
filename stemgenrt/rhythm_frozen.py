"""Frozen specialist, five-call and banded-joint rendering on one CUDA device."""
import os

import torch
from torch.nn import functional as F

from . import checkpoint, drum_conditioned_bass as cascade, fader_null, ni_stem_audio
from . import parallel_residual_vocals as native, vocal_consensus_oracle as models
from . import rhythm_sum as rhythm
from .joint_residual_training import check_track, read_audio
from .joint_teacher_training import configure, runtime
from .peer_readout_training import allowed
from .rhythm_measurements import LENGTH, ROLES
from .vocal_symmetry_training import systems

BLOCK = 32768


def configure_gpu(p):
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != p["gpu_uuid"] or not torch.cuda.is_available()
            or torch.cuda.device_count() != 1):
        raise RuntimeError("The registered CUDA device is unavailable")
    allowed(p)
    configure(p["seed"], "cuda")
    if runtime("cuda") != p["training_runtime"]:
        raise RuntimeError("Unexpected model runtime")


def stream_joint(model, mix):
    """Warm once, return the previous hop and flush with one zero hop."""
    if not mix.is_cuda or mix.dtype != torch.float32 or mix.ndim != 3 or mix.shape[1] != 2:
        raise ValueError("Joint rendering requires batched CUDA stereo float32")
    if tuple(model.sources) != ROLES or model.training:
        raise ValueError("Expected the frozen four-output joint model")
    length = mix.size(-1)
    tail = (-length) % rhythm.HOP
    padded = F.pad(mix, (0, tail + rhythm.HOP))
    state = model.render(padded[..., :rhythm.HOP]).state
    pieces = []
    for left in range(0, length, BLOCK):
        x = padded[..., left+rhythm.HOP:left+rhythm.HOP+BLOCK]
        batch = model.render(x, state)
        if not torch.equal(batch.delayed_mixture, padded[..., left:left+x.size(-1)]):
            raise ArithmeticError("Lost physical alignment in the joint graph")
        state = batch.state
        pieces.append(batch.deployed)
    return torch.cat(pieces, dim=-1)[..., :length]


def read_song(p, tracks, item, length=LENGTH):
    """Read two physical cuts without substituting a reconstructed mixture."""
    offsets = item["offsets"]
    cuts = []
    if "path" in item:
        data, counts = ni_stem_audio.decode(item["path"], item["source_sha256"],
                                            expected_frames=item["stream_frames"])
        if min(counts.values()) != item["frames"]:
            raise ValueError("Changed commercial stream length")
        for i in offsets:
            cuts.append({k: data[k][:, i:i+length].contiguous() for k in ("mixture", *ROLES)})
    else:
        track = tracks[item["id"]]
        check_track(track, item)
        authenticated = set()
        for i in offsets:
            cuts.append(read_audio(track, i, p | dict(warmup_samples=0, scored_samples=length), authenticated))
    if any(x.shape != (2, length) or not torch.isfinite(x).all() for cut in cuts for x in cut.values()):
        raise ValueError("Incomplete physical clip")
    return cuts


class Frozen:
    def __init__(self, plan):
        self.plan = plan
        self.device = torch.device("cuda:0")
        children = systems(plan, "cuda")
        self.tracks = children[0]
        self.original_bass = children[1]
        self.peers = fader_null.peer_models(children)
        donors, self.knots = models.sources(plan, self.peers, "cuda")
        self.schedule, self.expert = donors["joint"]
        ref = plan["joint"]
        self.joint = checkpoint.load_model(ref["path"], expected_sha256=ref["sha256"],
                                           role="ema", device=self.device)
        if (self.schedule != "parallel" or not plan["refine_vocal_roundoff"]
                or plan["vocal_stream_block_samples"] != BLOCK
                or tuple(self.joint.sources) != ROLES or tuple(self.peers.keys()) != ROLES[:3]):
            raise ValueError("Changed renderer, call schedule or source order")
        for model in (self.original_bass, self.peers, self.expert, self.joint):
            if model.training or any(p.device != self.device or p.requires_grad for p in model.parameters()):
                raise RuntimeError("All parent parameters must be frozen on the registered GPU")

    @torch.inference_mode()
    def render(self, wave):
        allowed(self.plan)
        # The established scheduler stores completed blocks on the host.
        # Every recurrent call and learned operation runs on CUDA.
        dry = wave.cpu()
        (d, _, b, v, _), voices, _ = native.signals(
            self.peers, dry, self.device, self.plan["teacher_gain"], self.expert, self.knots,
            (self.schedule,), refine_roundoff=True, block=BLOCK)
        allowed(self.plan)
        raw_bass = cascade.stream(self.original_bass, dry, self.device, block=BLOCK)
        mix = wave.to(self.device)
        three = rhythm.pack(mix, d.to(self.device), raw_bass.to(self.device), v.to(self.device))
        five = rhythm.pack(mix, d.to(self.device), b.to(self.device), voices[self.schedule].to(self.device))
        return three, five, stream_joint(self.joint, mix)

    @torch.inference_mode()
    def vocal_controls(self, mix, three, joint, truth):
        separated = mix - .5 * joint[:, 3]
        # Only the explicitly named reference control has access to a true stem.
        controls = {"guide": separated, "residual": mix - .5 * three[:, 3],
                    "reference": mix - .5 * truth[:, 3],
                    "level_control": rhythm.match_level(mix, separated, per_hop=False)}
        for name, audio in controls.items():
            allowed(self.plan)
            v = cascade.stream(self.peers["vocals"], audio, self.device, block=BLOCK).to(self.device)
            yield name, rhythm.pack(mix, three[:, 0], three[:, 1], v)

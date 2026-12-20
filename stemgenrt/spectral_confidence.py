"""Predict one bounded confidence factor per source and emitted hop."""
import torch
from torch import nn

from . import bass_mask_pilot as paired, checkpoint

HISTORY = 896
MEMORY_WIDTHS = (192, 160, 192)
FEATURES = sum(MEMORY_WIDTHS) + 24
STEPS = 1152
LR = .001
RECIPE = paired.PairedHeadRecipe("spectral-confidence-v1", ("positive", "signed"), ("confidence",))


class SpectralConfidence(nn.Module):
    def __init__(self, arm, *, device=None):
        super().__init__()
        if arm not in RECIPE.arms:
            raise ValueError("Unknown confidence arm")
        self.arm = arm
        self.network = nn.Sequential(nn.Linear(FEATURES, 96, device=device), nn.SiLU(),
                                     nn.Linear(96, 32, device=device), nn.SiLU(), nn.Linear(32, 2, device=device))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        self.provenance = {}

    @staticmethod
    def features(mix, drums, bass, vocals, fitted_bass, fitted_vocals, memory):
        other = mix - ((drums + bass) + vocals)
        frame = torch.stack((mix, drums, bass, vocals, other, fitted_bass-bass, fitted_vocals-vocals),dim=1)
        frame = frame.unflatten(-1, (-1, 128))
        power = frame.square().mean((2,4))
        high = (frame[...,1:]-frame[...,:-1]).square().mean((2,4))
        normal = power[:,:1].clamp_min(1e-12)
        cross = (frame[:,5:,None] * frame[:,None,:5]).mean((3,5))
        denominator = (power[:,5:,None] * power[:,None,:5]).clamp_min(1e-24).sqrt()
        coherence = (cross/denominator).clamp(-1,1).flatten(1,2)
        levels = torch.cat((torch.log1p(power/normal),torch.log1p(high/normal),coherence),dim=1)
        return torch.cat((memory,levels.transpose(1,2)),dim=-1)

    def scale(self, features):
        raw = self.network(features)
        # At zero initialization each stem is exactly the fitted gain separator.
        margin = raw + 1/3
        factor = (1+3*raw).clamp(min=-1. if self.arm == "signed" else 0.,max=1.)
        return factor, margin

    @staticmethod
    def apply_factor(bass,vocals,fitted_bass,fitted_vocals,factor):
        base = torch.stack((bass,vocals),dim=1).unflatten(-1,(-1,128))
        fitted = torch.stack((fitted_bass,fitted_vocals),dim=1).unflatten(-1,(-1,128))
        factor = factor.transpose(1,2)[:,:,None,:,None]
        output = fitted+(factor-1)*(fitted-base)
        return output[:,0].flatten(-2),output[:,1].flatten(-2)

    def forward(self,mix,drums,bass,vocals,fitted_bass,fitted_vocals,memory):
        features = self.features(mix,drums,bass,vocals,fitted_bass,fitted_vocals,memory)
        factor,_ = self.scale(features)
        return self.apply_factor(bass,vocals,fitted_bass,fitted_vocals,factor)

    def specification(self):
        return dict(schema=RECIPE.schema,arm=self.arm,memory_widths=list(MEMORY_WIDTHS),
                    parameters=sum(t.numel() for t in self.parameters()),additional_states=0,
                    coefficient_sha256=checkpoint.state_sha256(parameters(self)),training=self.provenance)


def parameters(head):
    return dict(head.named_parameters())


def deploy(path,digest,arm,parents):
    if checkpoint.file_sha256(path)!=digest or set(parents)!={"drums","bass","vocals","spectral_gain"}:
        raise ValueError("Require the registered confidence checkpoint, spectral gain and three specialists")
    saved=paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),recipe=RECIPE,learning_rate=LR)
    if (saved["parents"]!=parents or saved["step"]!=STEPS or saved["steps"]!=STEPS or len(saved["rng"]["cuda"])!=1
            or any(r["training_device"]!="cuda:0" for r in saved["history"])):
        raise ValueError("Confidence requires complete paired GPU fits and matching input models")
    head=SpectralConfidence(arm).eval().requires_grad_(False)
    paired.apply_heads(head,saved["arms"][arm]["parameters"],parameters=parameters)
    head.provenance=dict(checkpoint_sha256=digest,plan_sha256=saved["plan_sha256"],updates=STEPS,parents=dict(parents))
    return head

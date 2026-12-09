"""Train a single native vocal expert with frequency-specific correction targets."""
from functools import partial
import sys

import torch

from . import frequency_resolved_vocal_consensus as bands
from . import vocal_consensus_distillation as base

RECIPE = base.paired.PairedHeadRecipe("frequency-vocal-distillation-v1",
    ("window_energy_control", "frequency_teacher"), ("frequency_vocal_distillation",))
STEPS, LR = 512, base.LR
ORIGIN = "frequency_vocal_distillation"
ORACLE_SCHEMA = bands.SCHEMA
COUNTS = {"musdb18hq_train": (32,4), "moisesdb_train": (128,1), "commercial_training": (256,1)}
SCORE_PANELS = base.SCORE_PANELS
parameters = base.parameters
training_decks = partial(base.training_decks,counts=COUNTS)
schedule = partial(base.schedule,counts=COUNTS)


@torch.no_grad()
def targets(mix, instruments, incumbent, alternate, voice, other):
    """Match the two teachers' squared displacement in every physical stereo window."""
    if mix.ndim != 3 or mix.shape[:2] != (3,2) or any(v.shape != mix.shape for v in
                                                     (instruments,incumbent,alternate,voice,other)):
        raise ValueError("Expected aligned natural, remix and intervention views")
    window = bands.scalar.WINDOW
    implied = mix.double() - instruments.double() - other.double()
    controls, candidates, records, fractions, adapted = [], [], [], [], []
    for anchor, endpoint, vocals, background in zip(incumbent,alternate,voice,implied,strict=True):
        candidate, stats = bands.frequency_target(anchor,endpoint,vocals,background)
        delta = (endpoint.double()-anchor.double()).unflatten(-1,(-1,window))
        y = anchor.double().unflatten(-1,(-1,window))
        energy = (stats["band_energy"]*stats["band_fraction"].square()).sum(-1)
        total = delta.square().sum((0,2))
        coefficient = torch.sqrt(energy/torch.where(total>0.,total,1.))
        control = y + coefficient[None,:,None]*delta
        observed = (candidate.unflatten(-1,(-1,window))-y).square().sum((0,2))
        matched = (control-y).square().sum((0,2))
        slack = 512*torch.finfo(torch.float64).eps*(y.square().sum((0,2))+total).clamp_min(1e-24)
        if not torch.all((torch.maximum((observed-energy).abs(),(matched-energy).abs()) <= slack)
                         & (coefficient <= 1.+1e-12)):
            raise ArithmeticError("The two teachers have unequal movement in a physical window")
        controls.append(control.flatten(-2))
        candidates.append(candidate)
        fractions.append(coefficient.tolist())
        adapted.append(int(stats["adapted"].sum()))
        records.append(torch.stack((energy,matched,observed),dim=-1).tolist())
    bank = dict(zip(RECIPE.arms,(torch.stack(controls),torch.stack(candidates)),strict=True))
    available = (alternate.double()-incumbent.double()).square().sum((1,2))
    denominator = torch.maximum(available,.001*mix.double().square().sum((1,2))).clamp_min(1e-12*mix[0].numel())
    info = dict(teacher_sha256=base.checkpoint.state_sha256(bank),
                alternate_sha256=base.checkpoint.state_sha256({"alternate":alternate}),
                window_movement=records,window_control_fraction=fractions,moved_windows=adapted,
                windows_per_view=mix.shape[-1]//window)
    return bank,denominator,info


method = sys.modules[__name__]
previous = partial(base.previous,method=method)
train = partial(base.train,method=method)
deploy = partial(base.continued.deploy,method=method)
donors = partial(base.donors,method=method)
assess = partial(base.domain.assess,method=method,catalogue_labels=("commercial","reference_level"))
report = partial(base.report,method=method)
streaming_session = partial(base.continued.streaming_session,method=method)

if __name__ == "__main__":
    base.joint.main(method)

"""Compare joint and independent residual losses on identical Bass and Vocals output heads."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from . import bass_mask_pilot as paired, checkpoint
from .banded import BandSeparator
from .filtered_bass import FilteredBassSeparator
from .mask_teacher_training import render

STEMS = ("bass","vocals")
RECIPE = paired.PairedHeadRecipe("joint-bass-vocal-residual-heads-v1",("separate","coupled"),("physical_other",))
LR = 3.e-5
STEPS = 192
WEIGHTS = (.14,.14,.32,.045,.045,.11,.10,.10)


def head_parameters(pair):
    if (type(pair) is not nn.ModuleDict or tuple(pair)!=STEMS or type(pair["bass"]) is not FilteredBassSeparator
            or type(pair["vocals"]) is not BandSeparator or pair["vocals"].sources!=("vocals",)):
        raise ValueError("Require the filtered Bass specialist and original single Vocals separator")
    params = {k:p for k,p in pair.named_parameters() if k.startswith(("bass.base.backbone.mask_heads.","vocals.backbone.mask_heads."))}
    if {k.split(".")[0] for k in params}!=set(STEMS):
        raise ValueError("Missing trainable output heads")
    return params


def emit(pair, audio, warm):
    bass=pair["bass"]
    with torch.no_grad():
        prefix=bass.render(audio[...,:warm])
    score=audio[...,warm:]
    raw=bass.render(F.pad(score,(0,128)),tuple(x.detach() for x in prefix.state))
    if not torch.equal(raw.delayed_mixture[...,128:],score):
        raise ValueError("Filtered Bass lost the one-hop physical alignment")
    return raw.deployed[:,0,:,128:],render(pair["vocals"],audio,warm)


def other_loss(parent_error, bass_change, vocal_change, arm):
    """The matched loss drops only the cross-product between the two learned waveform changes."""
    if arm not in RECIPE.arms:
        raise ValueError("Unknown residual-loss arm")
    error=parent_error.detach().double()
    db,dv=bass_change.double(),vocal_change.double()
    risk=(error-db-dv).square().mean(dim=(-2,-1))
    cross=2*(db*dv).mean(dim=(-2,-1))
    return (risk if arm=="coupled" else risk-cross),cross


def source_views(mix, bass, vocals, guard):
    if guard not in ("bass_solo","bass_absent","vocals_solo","vocals_absent"):
        raise ValueError("Unknown isolated or absent source view")
    silence=torch.zeros_like(bass)
    auxiliary={
        "bass_solo":(bass,bass,silence),"bass_absent":(mix-bass,silence,vocals),
        "vocals_solo":(vocals,silence,vocals),"vocals_absent":(mix-vocals,bass,silence),
    }[guard]
    audio=torch.stack((mix,bass+.25*(mix-bass),auxiliary[0]))
    bt=torch.stack((bass,bass,auxiliary[1]))
    vt=torch.stack((vocals,.25*vocals,auxiliary[2]))
    return audio,bt,vt


def remix(mix, bass, singer, other, donor):
    if donor is None:
        return mix,bass,singer,other,1.
    if donor.shape!=singer.shape or donor.dtype!=singer.dtype:
        raise ValueError("Vocal donor geometry differs")
    gain=float(((singer.double().square().mean()+1e-8)/(donor.double().square().mean()+1e-8)).sqrt().clamp(.5,2.))
    new_voice=donor*gain
    return (mix-singer)+new_voice,bass,new_voice,other,gain


def components(b,v,parent_b,parent_v,drums,mix,bt,vt,ot,arm):
    """Normalize against the same parent error or a one-percent input-power floor in both trials."""
    baseline=(mix[:2]-((drums+parent_b[:2])+parent_v[:2])).double()-ot.double()
    ro,cross=other_loss(baseline,b[:2]-parent_b[:2],v[:2]-parent_v[:2],arm)
    mse=lambda x:x.double().square().mean((-2,-1))
    eb,ev=mse(b.double()-bt.double()),mse(v.double()-vt.double())
    original_b,original_v=mse(parent_b.double()-bt.double()),mse(parent_v.double()-vt.double())
    original_o=mse(baseline);floor=.01*mse(mix)
    def conditions(bass,voice,other):
        return torch.stack((bass[0],voice[0],other[0],bass[1],voice[1],other[1],bass[2],voice[2]))
    scale=torch.maximum(conditions(original_b,original_v,original_o),conditions(floor,floor,floor)).clamp_min(1e-12).detach()
    residual=conditions(eb,ev,ro)/scale
    return (residual*residual.new_tensor(WEIGHTS)).sum(),float((cross.detach()/scale[[2,5]]).mean())


def deploy(parents,peers,path,digest,arm):
    if not isinstance(parents,nn.ModuleDict) or arm not in RECIPE.arms or checkpoint.file_sha256(path)!=digest:
        raise ValueError("Supply the matched pair training checkpoint and registered arm")
    head_parameters(parents)
    payload=paired.validated_payload(torch.load(path,map_location="cpu",weights_only=True),recipe=RECIPE,learning_rate=LR)
    if (payload["parents"]!=peers or set(peers)!={"bass","vocals","drums"} or payload["steps"]!=STEPS
            or payload["step"]!=STEPS or payload["base_state_sha256"]!=checkpoint.state_sha256(parents.state_dict())
            or any(peers[s]!=checkpoint.state_sha256(parents[s].state_dict()) for s in STEMS)):
        raise ValueError("Require the completed Bass and Vocals fit and its original three parents")
    children=copy.deepcopy(parents).eval().requires_grad_(False)
    paired.apply_heads(children,payload["arms"][arm]["parameters"],parameters=head_parameters)
    for stem in STEMS:
        child=children[stem].base if stem=="bass" else children[stem]
        old=child.provenance["training_updates"]
        child.provenance={**checkpoint._raw_provenance(child.provenance),"parent_training_updates":old,"training_updates":old+STEPS,
            "bass_vocal_residual_training":{"arm":arm,"source":stem,"updates":STEPS,"parents":peers,
                                         "plan_sha256":payload["plan_sha256"],"paired_checkpoint_sha256":digest}}
    return children

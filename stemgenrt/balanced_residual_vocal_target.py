"""Train the residual vocal expert against a shared target for Vocals and Other."""
from functools import partial
import sys

import torch

from . import accompaniment_invariant_vocals as remix
from . import bass_mask_pilot as paired
from . import checkpoint, commercial_remix_domain_training as domain
from . import continued_accompaniment_vocals as continued
from . import parallel_vocal_regret as joint
from . import shrinkage_catalogues as catalog
from . import stereo_wiener_training as study
from .peer_readout_training import read, save, sha

RECIPE = paired.PairedHeadRecipe("balanced-residual-vocal-target-v1",
                                ("commercial_replay", "balanced_target"), ("balanced_residual_target",))
STEPS, LR = domain.STEPS, domain.LR
ORIGIN = "balanced_residual_vocal_target"
INCUMBENT = domain.INCUMBENT
SCORE_PANELS = ("development", "transfer", "commercial", "reference_level")
parameters = remix.parameters


@torch.no_grad()
def target_windows(voice, implied, incumbent, window=4096):
    """Minimize the worse of the two errors relative to the frozen output in each stereo window."""
    if (voice.ndim != 3 or voice.shape[1] != 2 or voice.shape != implied.shape or voice.shape != incumbent.shape
            or window < 1 or voice.shape[-1] == 0 or voice.shape[-1] % window):
        raise ValueError("Expected aligned stereo waveforms with complete target windows")
    v, o, y = [x.double().unflatten(-1, (-1, window)) for x in (voice, implied, incumbent)]

    def norm(x):
        return torch.linalg.vector_norm(x, dim=(1, 3), keepdim=True)

    rv, ro = norm(y-v), norm(y-o)
    total = rv+ro
    safe = torch.where(total > 0, total, 1.)
    # Evaluate from the nearer reference to retain precision for tiny error radii.
    target = torch.where(rv <= ro, v+(rv/safe)*(o-v), o+(ro/safe)*(v-o))
    target = torch.where(total == 0, y, target)
    fraction = norm(o-v)/safe
    scale = torch.maximum(torch.maximum(norm(v), norm(o)), norm(y)).clamp_min(1e-18)
    vdist, odist = norm(target-v), norm(target-o)
    error = torch.maximum((vdist-fraction*rv).abs(), (odist-fraction*ro).abs()) / scale
    limit = 128*torch.finfo(torch.float64).eps
    if not torch.all((fraction <= 1+limit) & (error <= limit) & (vdist <= rv+limit*scale) & (odist <= ro+limit*scale)):
        raise ArithmeticError("Balanced vocal target failed its two relative error bounds")
    return target, fraction, error


def target_loss(mix, instruments, candidate, incumbent, voice, other, ordinary, *, apply, window=4096):
    if candidate.shape != mix.shape or mix.shape[0] != 3:
        raise ValueError("Expected the matched natural, remix and solo/mute views")
    # With fixed Drums and Bass, this is the vocal waveform which would give exact Other.
    implied = mix.double() - instruments.double() - other.double()
    target, fraction, error = target_windows(voice, implied, incumbent, window)
    def power(x):
        return x.square().mean((1, 3))
    def delta(x):
        return power(x.double().unflatten(-1, (-1, window))-target)
    floor = (.001*power(mix.double().unflatten(-1,(-1,window)))).clamp_min(1e-10)
    relative = ((delta(candidate)+floor)/(delta(incumbent)+floor)).log().mean(1)
    geometry = relative.new_tensor([.35, .35, .30]).dot(relative)
    stats = dict(target_sha256=checkpoint.state_sha256({"target":target}), windows=fraction.numel(),
                 fractional_error_sum=fraction.sum().item(), worst_fraction=fraction.max().item(),
                 certificate_error=error.max().item(), balanced_loss=geometry.item())
    return (geometry if apply else ordinary), stats


def previous(plan, *, schema=RECIPE.schema):
    upstream = domain.previous(plan, schema=schema)
    ref = plan["domain_control"]
    if any(sha(ref[k]) != ref[k+"_sha256"] for k in ("plan","result","checkpoint","native")):
        raise ValueError("Mixed-domain replay source changed")
    original = read(ref["plan"])
    if (original["schema"] != domain.RECIPE.schema or ref["arm"] != domain.RECIPE.arms[1] or
            any(plan[k] != original[k] for k in ("continued_source","studio_control","commercial_training","commercial_held","schedule"))):
        raise ValueError("This comparison requires the original mixed-domain schedule")
    return upstream


def step(plan, tracks, base, students, opts, address, seen, *, incumbent, loader):
    commercial = address["commercial"]
    crop = commercial or {k:v for k,v in address.items() if k != "commercial"}
    rows, views, targets = {}, {}, {}
    for arm, student in students.items():
        row = remix.step(plan, tracks, base, {arm:student}, {arm:opts[arm]}, crop, seen,
                         incumbent=incumbent, supervised_only=True, source_sha=plan["continued_source"]["checkpoint_sha256"],
                         audio_loader=loader if commercial is not None else None,
                         supervised_objective=partial(target_loss, apply=arm==RECIPE.arms[1]))
        rows[arm] = row["arms"][arm]
        targets[arm] = rows[arm].pop("target_statistics")
        views[arm] = {k:row[k] for k in ("audio_sha256","incumbent_sha256","accompaniment_scale","common_output_scale")}
    return dict(address=address, training_device=str(next(base.parameters()).device), source_checkpoint_sha256=plan["continued_source"]["checkpoint_sha256"],
                arms=rows, views=views, target_geometry=targets)


train = partial(domain.train, method=sys.modules[__name__])
deploy = partial(continued.deploy, method=sys.modules[__name__])
donors = partial(continued.donors, method=sys.modules[__name__])
streaming_session = partial(continued.streaming_session, method=sys.modules[__name__])
assess = partial(domain.assess, method=sys.modules[__name__], catalogue_labels=("commercial","reference_level"))


def criteria(panels):
    ordinary, candidate = RECIPE.arms
    def comparison(panel, ref):
        return panels[panel][candidate+"_vs_"+ref]
    base = comparison("reference_level", INCUMBENT)
    control = comparison("reference_level", ordinary)
    old = comparison("commercial", INCUMBENT)
    studio = comparison("transfer", INCUMBENT)
    def meets(row, key, mean):
        return row[key]["mean"] is not None and row[key]["mean"] >= mean
    vocal = base["vocals"]
    low = vocal["by_stratum"].get("lower_vocal_level")
    return dict(
        coverage=all(vocal["artists"].get(group,0)>=48 for group in ("lower_vocal_level","higher_vocal_level")),
        joint_vocals=meets(base,"vocals",.003) and vocal["ci95"][0]>=-.002 and low is not None and low>=-.005,
        joint_other=meets(base,"other",.012) and base["other"]["ci95"][0]>0,
        joint_four=meets(base,"four_stems",.004) and base["four_stems"]["ci95"][0]>0,
        ordinary_vocals=meets(control,"vocals",.004) and control["vocals"]["ci975"][0]>0,
        ordinary_other=meets(control,"other",-.015),
        ordinary_four=meets(control,"four_stems",-.002) and control["four_stems"]["ci95"][0]>=-.006,
        commercial=meets(old,"vocals",-.003) and meets(old,"other",.012) and meets(old,"four_stems",.003)
                   and meets(comparison("commercial",ordinary),"vocals",0.),
        studio=meets(studio,"vocals",-.003) and meets(studio,"other",-.003) and meets(studio,"four_stems",-.002),
        guards=all(t[k]["mean"] is None or meets(t,k,-.05) for t in (base,old,studio) for k in study.KINDS[1:]),
        stems=all(t["drums"]["mean"]==t["bass"]["mean"]==0. for t in (base,old,studio)), per_hop_bounds=True,
    )


def report(p, digest, out):
    ref = p["domain_control"]
    old = torch.load(ref["checkpoint"], map_location="cpu", weights_only=True)
    current = torch.load(out/"paired.pt", map_location="cpu", weights_only=True)
    ordinary, candidate = RECIPE.arms
    mixed = ref["arm"]
    if current["arms"][ordinary]["state_sha256"] != old["arms"][mixed]["state_sha256"]:
        raise ValueError("Ordinary commercial endpoint changed")
    windows = 0
    fraction_sum = 0.
    maximum = 0.
    for row, prior in zip(current["history"], old["history"], strict=True):
        if (row["address"] != prior["address"] or row["views"][ordinary] != prior["views"][mixed]
                or row["arms"][ordinary] != prior["arms"][mixed] or row["views"][ordinary] != row["views"][candidate]):
            raise ValueError("Mixed-domain input, initial vocal waveform or ordinary update changed")
        a, b = (row["target_geometry"][k] for k in RECIPE.arms)
        if (any(a[k]!=b[k] for k in ("target_sha256","windows","fractional_error_sum","worst_fraction","certificate_error"))
                or b["windows"]!=48 or row["arms"][candidate]["loss"]!=b["balanced_loss"]):
            raise ValueError("The two fits must use the same frozen physical target")
        windows += b["windows"]
        fraction_sum += b["fractional_error_sum"]
        maximum = max(maximum, b["certificate_error"])
    arms = ("parallel", INCUMBENT, *RECIPE.arms)
    pairs = [(u,v) for u in arms for v in ("teacher","parent")] + [(u,v) for u in RECIPE.arms for v in ("parallel", INCUMBENT)]
    pairs.extend([(candidate, ordinary), (INCUMBENT, "parallel"), ("teacher", "parent")])
    panels, files, coverage, certificates = study.summarize_results(p, digest, out, arms, pairs)
    held, counts, records, tails = catalog.summarize(p, digest, out, arms, pairs, labels=("commercial","reference_level"))
    panels.update(held)
    checks = criteria(panels)
    passed = all(checks.values())
    save(out/"result.json",dict(plan_sha256=digest, endpoint_sha256=sha(out/"endpoint.json"), panels=panels,
        coverage=coverage|counts, files=files|records, certificates=certificates, vocal_tails=tails,
        criteria={candidate:checks}, qualified_arms={candidate:passed}, qualifies=passed, fit_device="cuda:0",
        exact_commercial_replay=current["arms"][ordinary]["state_sha256"],
        target_geometry=dict(windows=windows, mean_fractional_oracle_error=fraction_sum/windows, max_certificate_error=maximum)))


if __name__ == "__main__":
    joint.main(sys.modules[__name__])

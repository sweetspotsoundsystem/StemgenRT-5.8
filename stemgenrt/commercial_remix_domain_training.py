"""Test whether a fixed share of real commercial vocal stems improves cross-artist remix training."""
from collections import Counter, defaultdict
from functools import partial
import random
import sys
from types import SimpleNamespace

import torch

from . import accompaniment_invariant_vocals as remix, bass_mask_pilot as paired
from . import continued_accompaniment_vocals as continued, fader_null, fader_training, ni_stem_audio
from . import parallel_residual_vocals as early, parallel_vocal_regret as joint
from . import prospective_commercial_artists as enrollment, shrinkage_catalogues as catalogue, stereo_wiener_training as study
from .peer_readout_training import read, save, sha

RECIPE = paired.PairedHeadRecipe("commercial-remix-domain-training-v1", ("studio_replay", "commercial_mix"), ("commercial_remix",))
STEPS, LR = continued.STEPS, continued.LR
ORIGIN = "commercial_remix_domain_training"
INCUMBENT = continued.INCUMBENT
SCORE_PANELS = ("development", "transfer", "commercial")
parameters = remix.parameters
CLIP = 153600
ROLES = ("mixture", "vocals", "other")


def split_artists(ranked_songs):
    """Reserve 64 ranked artists before assigning the following 32 artists to training."""
    if len(ranked_songs) != 96 or any(len({row[key] for row in ranked_songs}) != 96
                                      for key in ("id","artist","source_sha256","mixture_fingerprint")):
        raise ValueError("The domain split requires 96 distinct artists and authenticated recordings")
    held = enrollment.level_strata(ranked_songs[:64])
    training = [v | {"root":"commercial_training"} for v in ranked_songs[64:]]
    return training, held


def schedule(songs, studio, crop_seed, partner_seed):
    if len(songs) != 32 or len({v["artist"] for v in songs}) != 32 or len({v["id"] for v in songs}) != 32 or len(studio) != STEPS:
        raise ValueError("Require 32 distinct commercial training artists and the full studio schedule")
    crop_rng = random.Random(crop_seed)
    clips = {}
    for v in songs:
        if v["root"] != "commercial_training":
            raise ValueError("A held artist entered the crop schedule")
        group = []
        for i in range(8):
            lo = (i * v["frames"] // 8 + 127) // 128
            hi = ((i+1) * v["frames"] // 8 - CLIP) // 128
            if hi < lo:
                raise ValueError("A commercial training recording is too short")
            group.append(dict(id=v["id"], artist=v["artist"], name=v["title"], root=v["root"],
                              offset=128*crop_rng.randint(lo,hi)))
        clips[v["artist"]] = group
    pairs = []
    seen = set()
    key = lambda v: (v["id"], v["offset"])
    rng = random.Random(partner_seed)
    for _ in range(2):
        for attempt in range(100):
            people = sorted(clips)
            rng.shuffle(people)
            epoch = []
            for i, singer in enumerate(people):
                backgrounds = clips[people[(i+1) % len(people)]].copy()
                rng.shuffle(backgrounds)
                epoch.extend(zip(clips[singer], backgrounds, strict=True))
            keys = {(key(a),key(b)) for a,b in epoch}
            if len(keys) == 256 and seen.isdisjoint(keys):
                seen.update(keys)
                rng.shuffle(epoch)
                pairs.extend(epoch)
                break
        else:
            raise ValueError("Could not create 512 distinct singer and backing pairs")
    rows = []
    used = Counter()
    pair_iter = iter(pairs)
    for i, original in enumerate(studio):
        commercial = None
        if (i//4 + i%2) % 2 == 1:
            singer, backing = next(pair_iter)
            commercial = singer | dict(partner=backing, guard=original["guard"])
            used[original["root"], original["guard"]] += 1
        rows.append(original | {"commercial": commercial})
    if len(used) != 4 or set(used.values()) != {128}:
        raise ValueError("Replacement must balance both source corpora and both guards")
    return rows


class CommercialCrops:
    def __init__(self, plan):
        self.songs = {v["id"]:v for v in read(plan["commercial_training"]["path"])["songs"]}
        self.offsets = defaultdict(set)
        for addr in plan["schedule"]:
            v = addr["commercial"]
            if v is not None:
                for a in (v, v["partner"]):
                    self.offsets[a["id"]].add(a["offset"])
        if set(self.offsets) != set(self.songs) or len(self.songs) != 32 or any(len(v)!=8 for v in self.offsets.values()):
            raise ValueError("The commercial loader must see exactly the registered training clips")
        self.cache = {}

    def __call__(self, addr):
        uid, offset = addr["id"], addr["offset"]
        item = self.songs[uid]
        if (addr["artist"], addr["name"], addr["root"]) != (item["artist"], item["title"], "commercial_training") or offset not in self.offsets[uid]:
            raise ValueError("Unregistered commercial training address")
        if uid not in self.cache:
            media, _ = ni_stem_audio.decode(item["path"], item["source_sha256"], expected_frames=item["stream_frames"])
            self.cache[uid] = {n:{k:media[k][:,n:n+CLIP].clone() for k in ROLES} for n in self.offsets[uid]}
        return self.cache[uid][offset]


def previous(p, *, schema=RECIPE.schema):
    old = continued.previous(p, schema=schema)
    ref = p["studio_control"]
    if any(sha(ref[k]) != ref[k+"_sha256"] for k in ("plan","checkpoint","result","native")):
        raise ValueError("Changed studio replay control")
    src = read(ref["plan"])
    if src["schema"] != continued.RECIPE.schema or ref["arm"] != "remix_continuation" or any(src[k] != p[k] for k in (
        "continued_source","teacher","peers","shrinkage","early_source","lr","steps","seed","development","transfer")):
        raise ValueError("The commercial comparison requires an exactly matched studio replay")
    if any(sha(p[k]["path"]) != p[k]["sha256"] for k in ("commercial_training","commercial_held")):
        raise ValueError("The commercial artist split changed")
    training = read(p["commercial_training"]["path"])["songs"]
    held = read(p["commercial_held"]["path"])["songs"]
    if split_artists(held+training) != (training,held):
        raise ValueError("Commercial training and held artist identities differ")
    obj = p["objective"]
    if p["schedule"] != schedule(training, src["schedule"], obj["crop_seed"], obj["partner_seed"]):
        raise ValueError("The commercial pairs or studio replay addresses changed")
    return old


def step(p, tracks, base, students, opts, address, seen, *, incumbent, loader):
    studio = {k:v for k,v in address.items() if k != "commercial"}
    views, arms = {}, {}
    for arm, student in students.items():
        use_commercial = arm == RECIPE.arms[1] and address["commercial"] is not None
        a = address["commercial"] if use_commercial else studio
        row = remix.step(p,tracks,base,{arm:student},{arm:opts[arm]},a,seen,incumbent=incumbent,supervised_only=True,
                         source_sha=p["continued_source"]["checkpoint_sha256"],audio_loader=loader if use_commercial else None)
        arms[arm] = row["arms"][arm]
        views[arm] = {k:row[k] for k in ("audio_sha256","incumbent_sha256","accompaniment_scale","common_output_scale")}
    return dict(address=address, training_device="cuda:0", source_checkpoint_sha256=p["continued_source"]["checkpoint_sha256"],
                views=views, arms=arms)


def train(p, digest, out, children, *, replay, method=None):
    method = sys.modules[__name__] if method is None else method
    peers = fader_null.peer_models(children)
    inc = continued.starting(p,peers,schema=method.RECIPE.schema)
    names = method.parameters(peers)
    initial = {"vocals."+k:v.detach() for k,v in inc.named_parameters() if "vocals."+k in names}
    if tuple(initial) != tuple(names):
        raise ValueError("Incomplete trained joint donor")
    protocol = SimpleNamespace(RECIPE=method.RECIPE,LR=method.LR,STEPS=method.STEPS,parameters=method.parameters,
                               step=partial(method.step,incumbent=inc,loader=CommercialCrops(p)),deploy=partial(method.deploy,p|{"active_digest":digest}))
    fader_training.fit(p,digest,out,children,method.STEPS,replay=replay,protocol=protocol,initial_heads=initial)


deploy = partial(continued.deploy, method=sys.modules[__name__])
donors = partial(continued.donors, method=sys.modules[__name__])
streaming_session = partial(continued.streaming_session, method=sys.modules[__name__])


def assess(p, digest, out, children, label, *, method=None, catalogue_labels=("commercial",)):
    method = sys.modules[__name__] if method is None else method
    if label not in catalogue_labels:
        return continued.assess(p,digest,out,children,label,method=method)
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    ref = p["shrinkage"]
    models = method.donors(p,digest,peers,out/"paired.pt",read(out/"endpoint.json")["checkpoint_sha256"])
    knots = early.load_settings(method.previous(p),ref["checkpoint"],ref["checkpoint_sha256"],device)
    catalogue.score_panel(p,digest,out,label,device,lambda w,t,s:joint.measured(peers,w,t,s,device,p["teacher_gain"],models,knots,refine_roundoff=p.get("refine_vocal_roundoff",False),block=p.get("vocal_stream_block_samples")))


def verify_replay(p, path):
    raw = torch.load(path,map_location="cpu",weights_only=True)
    control = p["studio_control"]
    baseline = torch.load(control["checkpoint"],map_location="cpu",weights_only=True)
    a, b = RECIPE.arms[0], control["arm"]
    if raw["arms"][a]["state_sha256"] != baseline["arms"][b]["state_sha256"] or len(raw["history"]) != STEPS:
        raise ValueError("Studio control final weights differ")
    for current, old in zip(raw["history"],baseline["history"],strict=True):
        if current["views"][a]!=old["views"][b] or current["arms"][a]!=old["arms"][b]:
            raise ValueError("A replayed studio waveform, activation, loss or gradient changed")
    return raw["arms"][a]["state_sha256"]


def criteria(primary, transfer):
    arm = RECIPE.arms[1]
    new = primary[arm+"_vs_"+INCUMBENT]
    matched = primary[arm+"_vs_"+RECIPE.arms[0]]
    studio = transfer[arm+"_vs_"+INCUMBENT]
    def ge(tab,k,v):
        return tab[k]["mean"] is not None and tab[k]["mean"]>=v
    low = new["vocals"]["by_stratum"].get("lower_vocal_level")
    return dict(
        coverage=all(new["vocals"]["artists"].get(k,0)>=24 for k in ("lower_vocal_level","higher_vocal_level")),
        vocals=ge(new,"vocals",.003) and new["vocals"]["ci95"][0]>=-.005,
        lower_vocals=low is not None and low>=-.005,
        other=ge(new,"other",.025) and new["other"]["ci95"][0]>0,
        four=ge(new,"four_stems",.006) and new["four_stems"]["ci95"][0]>0,
        matched=ge(matched,"other",.015) and ge(matched,"four_stems",.004) and matched["four_stems"]["ci95"][0]>0 and ge(matched,"vocals",0),
        studio=ge(studio,"four_stems",-.003) and ge(studio,"vocals",-.005) and ge(studio,"other",-.010),
        guards=all(tab[k]["mean"] is None or ge(tab,k,-.05) for tab in (new,studio) for k in study.KINDS[1:]),
        stems=all(tab["drums"]["mean"]==tab["bass"]["mean"]==0 for tab in (new,studio)),per_hop_bounds=True,
    )


def report(p,digest,out):
    replayed = verify_replay(p,out/"paired.pt")
    arms = ("parallel",INCUMBENT,*RECIPE.arms)
    pairs = [(a,b) for a in arms for b in ("parent","teacher")]
    pairs += [(a,b) for a in RECIPE.arms for b in ("parallel",INCUMBENT)]
    pairs += [(RECIPE.arms[1],RECIPE.arms[0]),(INCUMBENT,"parallel"),("teacher","parent")]
    panels,files,coverage,cert = study.summarize_results(p,digest,out,arms,pairs)
    commercial,more,raw,tails = catalogue.summarize(p,digest,out,arms,pairs,labels=("commercial",))
    panels.update(commercial)
    arm=RECIPE.arms[1];tests=criteria(panels["commercial"],panels["transfer"])
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,
        files=files|raw,coverage=coverage|more,certificates=cert,vocal_tails=tails,criteria={arm:tests},
        qualified_arms={arm:all(tests.values())},qualifies=all(tests.values()),fit_device="cuda:0",exact_studio_replay=replayed))


if __name__ == "__main__":
    joint.main(sys.modules[__name__])

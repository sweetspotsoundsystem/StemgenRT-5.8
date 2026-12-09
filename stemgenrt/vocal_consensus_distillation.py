"""Distill reference-supported vocal corrections into a single native fifth-call expert."""
from collections import Counter, defaultdict
from functools import partial
import hashlib
import random
import sys
from types import SimpleNamespace

import torch

from . import accompaniment_invariant_vocals as remix, balanced_residual_vocal_target as balanced
from . import bass_mask_pilot as paired, checkpoint, commercial_remix_domain_training as domain
from . import continued_accompaniment_vocals as continued, fader_null, fader_training
from . import parallel_residual_vocals as early, parallel_vocal_regret as joint
from . import shrinkage_catalogues as catalog, source_consistency, stereo_wiener_training as evaluation
from . import vocal_consensus_oracle as oracle
from .peer_readout_training import read, save, sha


RECIPE = paired.PairedHeadRecipe("vocal-consensus-distillation-v1",
    ("uniform_teacher","window_teacher"), ("vocal_consensus_distillation",))
STEPS, LR = domain.STEPS, domain.LR
ORIGIN = "vocal_consensus_distillation"
ORACLE_SCHEMA = oracle.SCHEMA
INCUMBENT = continued.INCUMBENT
ALTERNATE = "balanced_specialist"
SCORE_PANELS = balanced.SCORE_PANELS
parameters = remix.parameters
COUNTS = {"musdb18hq_train": (64,4), "moisesdb_train": (128,2), "commercial_training": (256,2)}


def ranked(seed, *parts):
    return hashlib.sha256(" ".join(map(str,(seed,*parts))).encode()).digest()


def training_decks(songs, occupied, seed, *, counts=COUNTS):
    """Collect temporally disjoint whole excerpts, then sample training artists round-robin."""
    choices = defaultdict(lambda:defaultdict(list))
    for song in sorted(songs, key=lambda s:s["id"]):
        frames = song["frames"]
        cursor = oracle.WARM
        previous = -oracle.CLIP
        scored = oracle.CLIP-oracle.WARM
        for left,right in sorted(occupied.get(song["id"],())) + [(frames,frames)]:
            at = ((cursor + 127)//128)*128
            for begin in range(at, min(left,frames)-scored+1, scored):
                offset = begin-oracle.WARM
                if offset < previous + oracle.CLIP:
                    continue
                previous = offset
                clip = {k:song[k] for k in ("id","artist","root","name")} | {"offset":offset}
                choices[song["root"]][song["artist"]].append(clip)
            cursor = max(cursor,right)
    decks = {}
    for root,(count,_) in counts.items():
        by_artist = choices[root]
        artists = sorted(by_artist, key=lambda a:ranked(seed,root,a))
        for group in by_artist.values():
            group.sort(key=lambda x:ranked(seed,x["id"],x["offset"]))
        ordered = [by_artist[a][i] for i in range(max((len(v) for v in by_artist.values()),default=0))
                   for a in artists if i<len(by_artist[a])]
        if len(ordered)<count:
            raise ValueError("Insufficient disjoint training audio in "+root)
        decks[root] = ordered[:count]
    return decks


def paired_epoch(clips, seed):
    """Rotate separate artist blocks, preserving every backing exposure in the epoch."""
    rng=random.Random(seed)
    groups=defaultdict(list)
    for item in clips:
        groups[item["artist"]].append(item)
    artists=sorted(groups)
    biggest=max(map(len,groups.values()))
    if 2*biggest>len(clips):
        raise ValueError("A distinct-artist pairing is impossible")
    rng.shuffle(artists)
    blocks=[]
    for name in artists:
        group=groups[name].copy()
        rng.shuffle(group)
        blocks.extend(group)
    shift=rng.randint(biggest,len(blocks)-biggest)
    views=[v | {"partner":blocks[(i+shift)%len(blocks)]} for i,v in enumerate(blocks)]
    rng.shuffle(views)
    return views


def schedule(decks, seed, *, counts=COUNTS):
    orders={}
    for root,(n,epochs) in counts.items():
        values=decks[root]
        if len(values)!=n or len({(v["id"],v["offset"]) for v in values})!=n or any(v["root"]!=root for v in values):
            raise ValueError("Changed training deck")
        rows=[]
        for epoch in range(epochs):
            views=paired_epoch(values,int.from_bytes(ranked(seed,root,epoch),"big"))
            for i,item in enumerate(views):
                if item["artist"]==item["partner"]["artist"]:
                    raise ValueError("An artist received their own backing")
                rows.append(item|dict(guard=("vocal_solo","vocal_absent")[(i+epoch)%2],exposure=epoch+1))
        orders[root]=iter(rows)
    order=("commercial_training","musdb18hq_train","commercial_training","moisesdb_train")
    return [next(orders[root]) for _ in range(sum(n*epochs for n,epochs in counts.values())//4) for root in order]


@torch.no_grad()
def targets(mix, instruments, incumbent, alternate, voice, other, window=oracle.WINDOW):
    if (mix.ndim!=3 or mix.shape[:2]!=(3,2) or any(v.shape!=mix.shape for v in (instruments,incumbent,alternate,voice,other))):
        raise ValueError("Expected the same natural, remix and intervention waveforms")
    implied = mix.double()-instruments.double()-other.double()
    local=[];uniform=[];counts=[];energies=[];means=[]
    for y,z,v,o in zip(incumbent,alternate,voice,implied,strict=True):
        wave,stats=oracle.consensus_windows(y,z,v,o,window)
        delta=z.double()-y.double()
        a=stats["squared_step"]
        total=a.sum()
        energy=(stats["fraction"].square()*a).sum()
        fraction=torch.sqrt(energy/torch.where(total>0,total,1.))
        average=y.double()+fraction*delta
        equal=(average-y).square().sum()
        local_energy=(wave-y).square().sum()
        tolerance=256*torch.finfo(torch.float64).eps*(y.double().square().sum()+total).clamp_min(1e-24)
        if not torch.all(torch.stack([(equal-energy).abs(),(local_energy-energy).abs()])<=tolerance):
            raise ArithmeticError("The control and local teacher have unequal target movement")
        uniform.append(average);local.append(wave)
        energies.append([energy.item(),equal.item(),local_energy.item()])
        means.append(fraction.item());counts.append(int((stats["fraction"]>0).sum().item()))
    bank=dict(zip(RECIPE.arms,(torch.stack(uniform),torch.stack(local)),strict=True))
    displacement=(alternate.double()-incumbent.double()).square().sum((1,2))
    denominator=torch.maximum(displacement,.001*mix.double().square().sum((1,2))).clamp_min(1e-12*mix[0].numel())
    info=dict(teacher_sha256=checkpoint.state_sha256(bank),alternate_sha256=checkpoint.state_sha256({"alternate":alternate}),
              movement=energies,uniform_fraction=means,moved_windows=counts,windows_per_view=mix.shape[-1]//window)
    return bank,denominator,info


def distillation_loss(candidate,target,denominator):
    error=(candidate.double()-target).square().sum((1,2))/denominator
    return error.dot(error.new_tensor([.35,.35,.30]))


def prepared(m,db,voice,inputs,warm,fraction,knots,baseline,target,other,*,alternate,target_fn=targets,block=None,refine_roundoff=False):
    second=source_consistency.render_bass(alternate,inputs,warm,block=block)
    prediction=early.correction(m,voice,second,fraction,knots,refine_roundoff=refine_roundoff)
    bank,denominator,common=target_fn(m,db,baseline,prediction,target,other)
    def loss_for(arm,mixture,instruments,y,frozen,truth,background,ordinary):
        return distillation_loss(y,bank[arm],denominator),common
    return {a:partial(loss_for,a) for a in bank}


def previous(plan, *, method=None):
    method=sys.modules[__name__] if method is None else method
    old=continued.previous(plan,schema=method.RECIPE.schema)
    ref=plan["oracle_source"]
    if any(sha(ref[k])!=ref[k+"_sha256"] for k in ("plan","result","native")):
        raise ValueError("Training-only diagnostic provenance changed")
    op=read(ref["plan"]);result=read(ref["result"]);native=read(ref["native"])
    if (op["schema"]!=method.ORACLE_SCHEMA or result["plan_sha256"]!=ref["plan_sha256"] or not result["qualifies"] or result["deployable"]
            or native["plan_sha256"]!=ref["plan_sha256"] or not native["exact_residual"] or native["oracle_deployable"]
            or op["target_source"]!=plan["target_source"] or plan["continued_source"]!=read(plan["target_source"]["plan"])["continued_source"]
            or plan["schedule"]!=method.schedule(plan["decks"],plan["seed"])):
        raise ValueError("Unqualified diagnostic or changed vocal distillation schedule")
    return old


def alternate_donor(plan,peers):
    r=plan["target_source"]
    src=read(r["plan"])|dict(active_digest=r["plan_sha256"])
    if sha(r["plan"])!=r["plan_sha256"] or src["schema"]!=balanced.RECIPE.schema:
        raise ValueError("The alternate teacher differs")
    return balanced.deploy(src,peers,r["checkpoint"],r["checkpoint_sha256"],balanced.RECIPE.arms[1])["vocals"]


def train(plan,digest,out,children,*,replay,method=None):
    method=sys.modules[__name__] if method is None else method
    peers=fader_null.peer_models(children)
    inc=continued.starting(plan,peers,schema=method.RECIPE.schema)
    alt=alternate_donor(plan,peers)
    names=parameters(peers)
    initial={"vocals."+k:v.detach() for k,v in inc.named_parameters() if "vocals."+k in names}
    if tuple(initial)!=tuple(names):
        raise ValueError("Mismatched vocal training family")
    commercial=domain.CommercialCrops(plan|{"schedule":[{"commercial":a if a["root"]=="commercial_training" else None} for a in plan["schedule"]]})
    def update(p,tracks,base,students,opts,address,seen):
        return remix.step(p,tracks,base,students,opts,address,seen,incumbent=inc,supervised_only=True,
            source_sha=p["continued_source"]["checkpoint_sha256"],audio_loader=commercial if address["root"]=="commercial_training" else None,
            prepare_objectives=partial(prepared,alternate=alt,target_fn=method.targets,block=p.get("vocal_stream_block_samples"),refine_roundoff=p.get("refine_vocal_roundoff",False)))
    protocol=SimpleNamespace(RECIPE=method.RECIPE,STEPS=method.STEPS,LR=method.LR,parameters=parameters,step=update,deploy=partial(method.deploy,plan|{"active_digest":digest}))
    fader_training.fit(plan,digest,out,children,method.STEPS,replay=replay,protocol=protocol,initial_heads=initial)


deploy=partial(continued.deploy,method=sys.modules[__name__])
streaming_session=partial(continued.streaming_session,method=sys.modules[__name__])
assess=partial(domain.assess,method=sys.modules[__name__],catalogue_labels=("commercial","reference_level"))


def donors(plan,digest,peers,path,h,*,method=None):
    method=sys.modules[__name__] if method is None else method
    models=continued.donors(plan,digest,peers,path,h,method=method)
    return models | {ALTERNATE:("parallel",alternate_donor(plan,peers))}


def decisions(panels, *, arms=RECIPE.arms):
    control,student=arms
    def tab(label,other):return panels[label][student+"_vs_"+other]
    def ge(row,k,v):
        return row[k]["mean"] is not None and row[k]["mean"]>=v
    primary=tab("reference_level",INCUMBENT);uniform=tab("reference_level",control)
    held=tab("commercial",INCUMBENT);studio=tab("transfer",INCUMBENT)
    voice=primary["vocals"];low=voice["by_stratum"].get("lower_vocal_level")
    return dict(coverage=all(voice["artists"].get(k,0)>=48 for k in ("lower_vocal_level","higher_vocal_level")),
        joint_vocals=ge(primary,"vocals",.004) and voice["ci95"][0]>0 and low is not None and low>=-.003,
        joint_other=ge(primary,"other",.015) and primary["other"]["ci95"][0]>0,
        joint_four=ge(primary,"four_stems",.006) and primary["four_stems"]["ci95"][0]>0,
        local_placement=ge(uniform,"four_stems",.002) and uniform["four_stems"]["ci975"][0]>0 and ge(uniform,"vocals",-.003) and ge(uniform,"other",-.003),
        commercial=ge(held,"vocals",0) and held["vocals"]["ci95"][0]>=-.006 and ge(held,"other",.010) and ge(held,"four_stems",.003),
        studio=ge(studio,"vocals",-.003) and ge(studio,"other",-.005) and ge(studio,"four_stems",-.002),
        guards=all(q[k]["mean"] is None or ge(q,k,-.05) for q in (primary,held,studio) for k in evaluation.KINDS[1:]),
        stems=all(q["drums"]["mean"]==q["bass"]["mean"]==0. for q in (primary,held,studio)),per_hop_bounds=True)


def report(plan,digest,out,*,method=None):
    method=sys.modules[__name__] if method is None else method
    payload=torch.load(out/"paired.pt",map_location="cpu",weights_only=True)
    raw=payload["history"]
    if [v["address"] for v in raw]!=plan["schedule"] or len(raw)!=method.STEPS:
        raise ValueError("Different training address history")
    control,student=method.RECIPE.arms
    windows=0;moved=Counter()
    for row in raw:
        a,b=(row["arms"][k]["target_statistics"] for k in method.RECIPE.arms)
        if a!=b or a["windows_per_view"]!=16 or row["training_device"]!="cuda:0":
            raise ValueError("The two students received different teachers or views")
        windows+=3*a["windows_per_view"]
        moved.update(dict(zip(("natural","remix","guard"),a["moved_windows"],strict=True)))
    arms=("parallel",INCUMBENT,ALTERNATE,*method.RECIPE.arms)
    pairs=[(a,b) for a in arms for b in ("teacher","parent")] + [(a,b) for i,a in enumerate(arms) for b in arms[:i]] + [("teacher","parent")]
    panels,files,coverage,certificates=evaluation.summarize_results(plan,digest,out,arms,pairs)
    held,counts,more,tails=catalog.summarize(plan,digest,out,arms,pairs,labels=("commercial","reference_level"))
    panels.update(held);checks=decisions(panels,arms=method.RECIPE.arms);passed=all(checks.values())
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,files=files|more,
        coverage=coverage|counts,certificates=certificates,vocal_tails=tails,training_device="cuda:0",
        teacher_windows=windows,moved_windows=dict(moved),criteria={student:checks},qualified_arms={student:passed},qualifies=passed))


if __name__=="__main__":
    joint.main(sys.modules[__name__])

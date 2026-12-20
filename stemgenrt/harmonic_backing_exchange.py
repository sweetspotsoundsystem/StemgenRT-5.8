"""Train a vocal separator on controlled remixes with harmonically similar backings."""
from collections import Counter, defaultdict
from functools import partial
import sys
from types import SimpleNamespace

import torch

from . import bass_mask_pilot as paired, checkpoint, commercial_remix_domain_training as commercial
from . import accompaniment_invariant_vocals as remix, continued_accompaniment_vocals as continued
from . import cross_domain_backing_exchange as exchange, fader_null, fader_training
from . import frequency_vocal_distillation as design, parallel_vocal_regret as joint
from . import shrinkage_catalogues as catalog, stereo_wiener_training as evaluation
from .joint_residual_training import check_track, read_audio
from .peer_readout_training import allowed, read, save, sha


RECIPE = paired.PairedHeadRecipe("harmonically-matched-backing-v1",
    ("random_backing","pitch_matched_backing"),("harmonic_backing_exchange",))
STEPS, LR = design.STEPS, design.LR
SCORE_PANELS = design.SCORE_PANELS
ORIGIN = "harmonic_backing_exchange"
parameters = remix.parameters
ALTERNATE = design.base.ALTERNATE


@torch.no_grad()
def pitch_class(wave):
    """Compute the normalized twelve-class intensity of the scored stereo waveform."""
    if wave.ndim != 2 or wave.shape[0] != 2 or wave.shape[-1] < 4096:
        raise ValueError("Expected an aligned stereo waveform of at least 4096 samples")
    x = wave.double()
    hann = torch.hann_window(4096,periodic=True,device=x.device,dtype=x.dtype)
    magnitude = torch.stft(x,4096,1024,window=hann,center=False,return_complex=True).abs().mean((0,2))
    hz = torch.fft.rfftfreq(4096,1/44100,device=x.device,dtype=x.dtype)
    active = (hz >= 110.) & (hz <= 2600.)
    classes = (69.+12.*torch.log2(hz[active]/440.)).round().long().remainder(12)
    values = magnitude[active]
    chroma = torch.stack([values[classes==note].mean() for note in range(12)])
    chroma -= chroma.mean()
    norm = torch.linalg.vector_norm(chroma)
    return torch.where((x.square().mean()>=1e-10)&(norm>0.),chroma/norm.clamp_min(1e-30),0.)


def swap_gains(similarity, artists, assigned):
    """Calculate the total gain of each admissible pairwise backing exchange."""
    count = len(assigned)
    if similarity.shape != (count,count) or artists.shape != assigned.shape:
        raise ValueError("Expected a square affinity matrix and one artist per crop")
    scores = similarity[:,assigned]
    current = scores.diag()
    eligible = artists[:,None] != artists[assigned][None,:]
    allowed_pair = torch.triu(eligible & eligible.T,diagonal=1)
    return (scores+scores.T-current[:,None]-current[None,:]).masked_fill(~allowed_pair,-float("inf"))


@torch.no_grad()
def optimize_pairs(similarity, artists, original):
    if similarity.device.type != "cuda" or similarity.dtype != torch.float64:
        raise RuntimeError("Optimize experimental remix assignments only on the registered CUDA GPU")
    assigned = original.clone()
    logs = []
    for _ in range(2*len(original)):
        gain = swap_gains(similarity,artists,assigned)
        best, location = gain.flatten().max(0)
        if best.item() <= 1e-12:
            break
        i,j = divmod(location.item(),len(assigned))
        assigned[[i,j]] = assigned[[j,i]]
        logs.append([i,j,best.item()])
    return assigned,logs


def previous(plan):
    src = continued.previous(plan,schema=RECIPE.schema)
    if (plan["steps"]!=STEPS or plan["lr"]!=LR or plan["schedule"]!=design.schedule(plan["decks"],plan["seed"])
            or plan["vocal_stream_block_samples"]!=32768 or plan["refine_vocal_roundoff"] is not True):
        raise ValueError("Changed training design or frozen playback")
    return src


def media(plan, tracks, clip, seen, loader):
    if clip["root"] == "commercial_training":
        raw = loader(clip)
    else:
        track = tracks[clip["id"]]
        check_track(track,clip)
        raw = read_audio(track,clip["offset"],plan|{"scored_samples":plan["train_scored_samples"]},seen)
    return {k:raw[k].to("cuda") for k in ("mixture","vocals","other")}


def identity(clip):
    return clip["id"],clip["offset"]


@torch.no_grad()
def pairing(plan, digest, tracks, loader):
    features, rows, seen = {}, [], set()
    for corpus, clips in plan["decks"].items():
        for clip in clips:
            allowed(plan)
            raw = media(plan,tracks,clip,seen,loader)
            start = plan["warmup_samples"]
            v = raw["vocals"][:,start:]
            backing = (raw["mixture"]-raw["vocals"])[:,start:]
            vf,bf = pitch_class(v),pitch_class(backing)
            features[identity(clip)] = (vf,bf)
            rows.append(dict(clip=clip,vocals=vf.tolist(),backing=bf.tolist(),
                             source_sha256=checkpoint.state_sha256({"vocals":v,"backing":backing})))
    epochs = defaultdict(list)
    for index, row in enumerate(plan["schedule"]):
        epochs[row["root"],row["exposure"]].append(index)
    pairs, summaries = [None]*len(plan["schedule"]), []
    for (root,epoch), indices in sorted(epochs.items()):
        group = [plan["schedule"][i] for i in indices]
        locations = {identity(c):j for j,c in enumerate(group)}
        vo,back = zip(*(features[identity(c)] for c in group),strict=True)
        affinity = torch.stack(vo) @ torch.stack(back).T
        names = {a:i for i,a in enumerate(sorted({c["artist"] for c in group}))}
        artists = torch.tensor([names[c["artist"]] for c in group],device="cuda")
        original = torch.tensor([locations[identity(c["partner"])] for c in group],device="cuda")
        assigned, swaps = optimize_pairs(affinity,artists,original)
        cols = assigned.tolist()
        if sorted(cols)!=list(range(len(group))):
            raise ArithmeticError("A backing exposure was lost")
        axis = torch.arange(len(group),device="cuda")
        old, new = affinity[axis,original],affinity[axis,assigned]
        if new.sum().item()+1e-10 < old.sum().item():
            raise ArithmeticError("Assignment reduced harmonic agreement")
        for i,j in enumerate(cols):
            item=group[j]
            if item["artist"]==group[i]["artist"]:
                raise ArithmeticError("A singer was assigned their own backing artist")
            pairs[indices[i]] = {k:item[k] for k in ("id","offset","artist","name","root")}
        summaries.append(dict(root=root,exposure=epoch,indices=indices,baseline=original.tolist(),
            chosen=cols,swaps=swaps,random_cosine=old.tolist(),matched_cosine=new.tolist()))
    return dict(plan_sha256=digest,features=rows,epochs=summaries,pairs=pairs,device="cuda:0")


def train(plan,digest,out,children,*,replay):
    previous(plan)
    peers = fader_null.peer_models(children)
    donor = continued.starting(plan,peers,schema=RECIPE.schema)
    loader = commercial.CommercialCrops(plan|{"schedule":[{"commercial":c if c["root"]=="commercial_training" else None}
                                                            for c in plan["schedule"]]})
    design_file = out/"backing-design.json"
    measured = pairing(plan,digest,children[0],loader)
    if design_file.exists():
        if measured != read(design_file):
            raise ValueError("GPU feature or assignment replay changed")
    else:
        if replay:
            raise ValueError("Missing original backing assignment")
        save(design_file,measured)
    design_hash = sha(design_file)
    pos = {(r["root"],r["exposure"],*identity(r)):i for i,r in enumerate(plan["schedule"])}
    if len(pos)!=STEPS:
        raise ValueError("A training occurrence is ambiguous")
    def update(p, tracks, base, students, opts, address, seen):
        allowed(p)
        index=pos[address["root"],address["exposure"],*identity(address)]
        partner=measured["pairs"][index]
        singer,ordinary,matched=[media(p,tracks,c,seen,loader) for c in (address,address["partner"],partner)]
        first,second,common=exchange.matched_views(singer,ordinary,matched,address["guard"],p["warmup_samples"])
        arms,views={},{}
        for name,waves in zip(RECIPE.arms,(first,second),strict=True):
            row=remix.step(p,tracks,base,{name:students[name]},{name:opts[name]},address,seen,incumbent=donor,
                supervised_only=True,source_sha=p["continued_source"]["checkpoint_sha256"],prepared_views=waves)
            views[name]={k:row[k] for k in ("audio_sha256","incumbent_sha256","accompaniment_scale","common_output_scale")}
            arms[name]=row["arms"][name]
        return dict(address=address,training_device="cuda:0",source_checkpoint_sha256=p["continued_source"]["checkpoint_sha256"],
                    matched_partner=partner,backing_design_sha256=design_hash,arms=arms,views=views,matched_views=common)
    names=parameters(peers)
    initial={"vocals."+k:v.detach() for k,v in donor.named_parameters() if "vocals."+k in names}
    if tuple(initial)!=tuple(names):
        raise ValueError("Incomplete joint-remix vocal parameters")
    protocol=SimpleNamespace(RECIPE=RECIPE,STEPS=STEPS,LR=LR,parameters=parameters,step=update,
                             deploy=partial(deploy,plan|{"active_digest":digest}))
    fader_training.fit(plan,digest,out,children,STEPS,replay=replay,protocol=protocol,initial_heads=initial)


method=sys.modules[__name__]
deploy=partial(continued.deploy,method=method)
streaming_session=partial(continued.streaming_session,method=method)
assess=partial(commercial.assess,method=method,catalogue_labels=("commercial","reference_level"))


def donors(p,d,peers,path,h):
    sources=continued.donors(p,d,peers,path,h,method=method)
    return sources|{ALTERNATE:("parallel",design.base.alternate_donor(p,peers))}


def report(plan,digest,out):
    state=torch.load(out/"paired.pt",map_location="cpu",weights_only=True)
    data=read(out/"backing-design.json");signature=sha(out/"backing-design.json")
    rows=state["history"]
    if len(rows)!=STEPS or [r["address"] for r in rows]!=plan["schedule"] or any(
        r["backing_design_sha256"]!=signature or r["matched_partner"]!=v for r,v in zip(rows,data["pairs"],strict=True)):
        raise ValueError("Changed training exposures")
    all_arms=("parallel",continued.INCUMBENT,ALTERNATE,*RECIPE.arms)
    pairs=[(a,b) for a in all_arms for b in ("teacher","parent")]+[(a,b) for i,a in enumerate(all_arms) for b in all_arms[:i]]+[("teacher","parent")]
    panels,files,coverage,cert=evaluation.summarize_results(plan,digest,out,all_arms,pairs)
    held,counts,other,tails=catalog.summarize(plan,digest,out,all_arms,pairs,labels=("commercial","reference_level"))
    panels.update(held)
    checks=design.base.decisions(panels,arms=RECIPE.arms)
    groups=defaultdict(list)
    for e in data["epochs"]:
        groups[e["root"]].extend(b-a for a,b in zip(e["random_cosine"],e["matched_cosine"],strict=True))
    passed=all(checks.values())
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(out/"endpoint.json"),panels=panels,files=files|other,
        coverage=coverage|counts,certificates=cert,vocal_tails=tails,training_device="cuda:0",backing_design_sha256=signature,
        mean_cosine_gain={root:sum(x)/len(x) for root,x in groups.items()},criteria={RECIPE.arms[1]:checks},
        qualified_arms={RECIPE.arms[1]:passed},qualifies=passed))


if __name__=="__main__":
    joint.main(method)

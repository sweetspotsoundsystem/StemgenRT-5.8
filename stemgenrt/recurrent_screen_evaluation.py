"""Matched CUDA screening on ordinary passages, transitions, solo and absent stems."""
from functools import partial
import math
from pathlib import Path

import numpy as np
import torch

from . import recurrent_screen as core, recurrent_screen_export as export
from . import recurrent_screen_training as train
from . import protected_drums_data as data, protected_drums_metrics as metrics
from . import protected_drums_evaluation as study, specialist_exchange_evaluation as reference
from .peer_readout_training import read, save, sha
from .rhythm_measurements import intervention

METHODS = (*core.BENCHMARKS,*core.ARMS)
DEV = train.DEV
SINGLE = tuple(data.base.KINDS)
CONTROLS_PER_ROOT = 4
PHYSICAL = 213*2+4*2*CONTROLS_PER_ROOT*8*2+106*4
PROGRAM = dict(methods=list(METHODS),single=list(SINGLE),transition=list(data.masks.MODES),
               controls_per_root=CONTROLS_PER_ROOT,first_samples=4096,
               measurements=PHYSICAL,artists=213,pairs=106,bootstrap=metrics.base.REPEATS)


def controls(rows):
    """Choose four artists per collection by manifest order, before any predictions."""
    selected = set()
    roots = {r["root"] for r in rows}
    for root in sorted(roots):
        selected.update([i for i,r in enumerate(rows) if r["root"]==root][:CONTROLS_PER_ROOT])
    if len(roots)!=2 or len(selected)!=2*CONTROLS_PER_ROOT:
        raise ValueError("Unbalanced physical control population")
    return selected


def variants(p,h,out,peers):
    train.require_cuda(p)
    trained = export.endpoint(p,out,h)
    heads = {k:core.seed_head(p,k,DEV) for k in ("start","workers")}
    for arm in core.ARMS:
        heads[arm],gates = export.components(peers,trained,arm)
        if arm=="joint":
            changed = core.live_model(peers,arm,heads[arm],gates)
    before = core.recurrent(peers)
    after = core.recurrent(changed.peers)
    if any(torch.equal(a,b) for a,b in zip(before.parameters(),after.parameters(),strict=True)):
        raise ArithmeticError("An intended recurrent parameter never moved")
    return heads,changed


def compare_record(p,previous,record,key):
    """Compare all physical inputs and target energies at their original sample addresses."""
    path = Path(p["frozen_result"]["path"]).parent/key
    if sha(path)!=previous["files"][key] or p["input_bindings"].get(str(path))!=sha(path):
        raise ValueError("Unverified control recording")
    earlier = study.compressed(path)
    if earlier["plan_sha256"]!=p["transfer_source"]["sha256"] or earlier["endpoints"]!=previous["endpoints"]:
        raise ValueError("Unexpected transfer sources")
    subset = [{k:old[k] for k in new} for new,old in zip(record["cuts"],earlier["cuts"],strict=True)]
    # Reproduce the release waveform as well as checking every measured energy.
    study.compare(record,earlier|dict(cuts=subset),("release",))
    for a,b in zip(record["cuts"],subset,strict=True):
        for name,v in a.items():
            for portion in ("whole","first"):
                current = v[portion]
                old = b[name][portion]
                for fresh,previous_error in zip(current["error"]["release"],old["error"]["release"],strict=True):
                    if abs(fresh-previous_error)>2.e-4*max(previous_error,1.e-6*old["mix"])+1.e-10:
                        raise ArithmeticError("Different release model or synthesis alignment")


def conservation_bound(dry,target):
    """Minimum total squared error of any four outputs constrained to sum to dry.

    For the error vectors, the squared norm of their sum is bounded by
    four times the sum of their squared norms. Equality requires identical
    errors in the four outputs. This is an offline bound using the labels.
    """
    if (dry.ndim!=3 or dry.size(1)!=2 or target.shape!=(dry.size(0),4,2,dry.size(-1))
            or dry.device!=target.device or dry.size(-1)==0):
        raise ValueError("Misaligned stereo mixture and four labels")
    return (dry.double()-target.double().sum(1)).square().sum((-1,-2))*.25


def playback_rows(peers,wave,truth,guard):
    """Keep the release recording's batch size, flush and block boundaries.

    The training crop deliberately splits the warm-up to truncate gradients.
    Evaluation uses the original physical calls. Only the first three fields,
    computed from the stereo waveform alone, enter any model.
    """
    if wave.size(0)!=1:
        raise ValueError("Score one physical recording at a time")
    return core.data._cache(peers,wave,truth,core.WARM,guard)[:3]


def score_batch(p,peers,nets,examples,audit=False):
    train.require_cuda(p)
    if len(examples)!=1:
        raise ValueError("Score one physical recording at a time")
    heads,changed = nets
    wave,truth = (torch.stack(q).to(DEV) for q in zip(*examples,strict=True))
    if (wave.shape!=(len(examples),2,core.WARM+core.N) or truth.shape!=(len(examples),4,2,core.WARM+core.N)
            or wave.dtype!=torch.float32 or truth.dtype!=torch.float32):
        raise ValueError("Expected one full stereo recording")
    guard = partial(train.require_cuda,p)
    fixed = playback_rows(peers,wave,truth,guard)
    outputs = {k:core.refine(fixed,heads.get(k),k) for k in METHODS if k!="joint"}
    outputs["joint"] = core.refine(playback_rows(changed.peers,wave,truth,guard),heads["joint"],"joint")
    target,dry = truth[...,core.WARM:],wave[...,core.WARM:]
    if audit:
        inline = changed.separate(wave[:1],block=32768)[...,core.WARM:]
        torch.testing.assert_close(inline,outputs["joint"][:1],atol=2.e-5,rtol=2.e-4)
    return measurements(wave,dry,target,outputs,METHODS)


def measurements(wave,dry,target,outputs,methods):
    """Record the same physical references, waveform identities and unnormalized errors."""
    if tuple(outputs)!=tuple(methods):
        raise ValueError("Missing predictions or unexpected method order")
    for result in outputs.values():
        if (result.shape!=target.shape or result.device!=DEV or not torch.isfinite(result).all()
                or not torch.equal(result[:,3],dry-((result[:,0]+result[:,1])+result[:,2]))):
            raise ArithmeticError("Broken source sum or nonfinite prediction")
    def energy(n):
        def power(t):
            return t[...,:n].double().square().sum((-1,-2)).tolist()
        return power(dry),power(target),{k:power(t.double()-target.double()) for k,t in outputs.items()}
    whole = energy(core.N)
    first = energy(PROGRAM["first_samples"])
    def at(row,i):
        return dict(mix=row[0][i],target=row[1][i],error={k:v[i] for k,v in row[2].items()})
    bounds = conservation_bound(dry,target).tolist()
    records = []
    for i in range(wave.size(0)):
        one = slice(i,i+1)
        records.append(dict(conservation=bounds[i],input=data.base.digest([wave[one]]),aligned=data.base.digest([dry[one],target[one]]),
              outputs={k:data.base.digest([t[one]]) for k,t in outputs.items()},whole=at(whole,i),first=at(first,i)))
    return records


def single(material,expanded):
    for j in range(2):
        for name in SINGLE if expanded else SINGLE[:1]:
            yield j,name,intervention(material[j],name)


def transitions(material):
    for j in range(2):
        a,b = [tuple(t.to(DEV) for t in intervention(rows[j],"natural"))
               for rows in (material[j],material[1-j])]
        for name in data.masks.MODES:
            yield j,name,data.masks.transition(a,b,name)


def calculate(p,peers,nets,items,repeat):
    cuts = [{},{}]
    for i,(j,name,example) in enumerate(items):
        record, = score_batch(p,peers,nets,[example],repeat and i==0)
        cuts[j][name] = record
    return cuts


def read_groups(p,h,out,previous,endpoint,launch=None,*,methods=METHODS):
    groups,duos,files,repeated = {},{},{},{}
    tracks = data.base.corpus.tracks(p) if launch else None
    for panel in data.PANELS:
        folder = out/panel
        if launch:folder.mkdir(exist_ok=True)
        rows = p["held"][panel]
        expanded = controls(rows)
        groups[panel] = [None]*len(rows)
        duos[panel] = []
        def measure(index,fields,items,pair):
            key = panel+"/"+("pair-" if pair else "")+f"{index:03}.json.gz"
            path = out/key
            head = dict(plan_sha256=h,endpoint_sha256=endpoint,device="cuda:0",panel=panel,index=index,**fields)
            names = data.masks.MODES if pair else SINGLE if index in expanded else SINGLE[:1]
            if launch and (not path.exists() or index==0):
                result = launch(list(items),index==0)
                if index==0 and result!=launch(list(items),False):
                    raise ArithmeticError("Nonreproducible held results")
                expected = head|dict(cuts=result)
                if not path.exists():study.persist(path,expected)
                if study.compressed(path)!=expected:
                    raise ValueError("Changed score on recovery")
            rec = study.compressed(path)
            if (key in files or any(rec[k]!=v for k,v in head.items()) or len(rec["cuts"])!=2
                    or any(tuple(v)!=tuple(names) for v in rec["cuts"])):
                raise ValueError("Wrong panel, identity, measured views or cut count")
            for crop in rec["cuts"]:
                for entry in crop.values():
                    if tuple(entry["outputs"])!=methods or any(len(v)!=64 for v in entry["outputs"].values()):
                        raise ValueError("Missing outputs")
            compare_record(p,previous,rec,key)
            files[key] = sha(path)
            if index==0:repeated[key] = files[key]
            return rec

        def one(i):
            row = rows[i]
            if launch:train.require_cuda(p)
            material = data.audio(p,tracks,panel,row) if launch else None
            addr = {k:row[k] for k in ("artist","offsets","root")}
            items = list(single(material,i in expanded)) if launch else []
            groups[panel][i] = measure(i,addr,items,False)
            return material

        for i,pair in enumerate(p["pairs"][panel]):
            materials = [one(j) for j in pair["artists"]]
            items = list(transitions(materials)) if launch else []
            duos[panel].append(measure(i,pair,items,True))
            if launch:print("Scored",panel,i+1,len(p["pairs"][panel]),flush=True)
        for i,row in enumerate(groups[panel]):
            if row is None:one(i)
    if len(files)!=319 or len(repeated)!=8:
        raise ValueError("Missing artists or paired evidence")
    return groups,duos,files,repeated


def music(panel,rows,view,*,methods=METHODS,controls=("workers","start","global","rotated","aligned")):
    target,dry,errors = metrics.pooled(rows,view,"whole",methods)
    eligible = metrics.present(target,dry)
    use = metrics.weights(panel,rows,eligible)
    scores = metrics.output_changes(dry,errors)
    # Each estimate uses the same artist indices and the same normalization.
    # Compare stem differences before averaging to retain within-song correlation.
    ordinary = metrics.summary(scores.mean(2),use)
    result = {name:dict(release=q) for name,q in zip(methods,ordinary,strict=True)}
    for control in controls:
        difference = scores-scores[:,methods.index(control):methods.index(control)+1]
        for arm,stat in zip(methods,metrics.summary(difference.mean(2),use),strict=True):
            result[arm][control] = stat
    for k,arm in enumerate(methods):
        delta = scores[:,k]-scores[:,methods.index("start")]
        result[arm]["stems"] = dict(zip(metrics.ROLES,metrics.summary(delta,use),strict=True))
    return result


def total_error(rows,view,*,methods=METHODS):
    """Unweighted total power, deliberately separate from the artist-level dB score."""
    _,_,errors = metrics.pooled(rows,view,"whole",methods)
    summed = dict(zip(methods,map(float,errors.sum((0,2))),strict=True))
    minimum = sum(c[view]["conservation"] for row in rows for c in row["cuts"])
    if (not math.isfinite(minimum) or minimum<0. or min(summed.values())<=0.
            or minimum>min(summed.values())*(1.+1.e-5)+1.e-10):
        raise ArithmeticError("Inconsistent mixture residual or squared error")
    return dict(error=summed,minimum=minimum,minimum_fraction=minimum/summed["start"],
                fraction={name:v/summed["start"] for name,v in summed.items()})


def screen_card(panel,rows,pairs):
    subset = [rows[i] for i in sorted(controls(rows))]
    ordinary = music(panel,rows,"natural")
    moves = {v:music(panel,pairs,v) for v in data.masks.MODES}
    guard = metrics.controlled(panel,subset,METHODS)
    summed = total_error(rows,"natural")
    primary = ordinary["joint"]
    rule = train.RULE
    # Keep each named and remaining-stems check. No averaging across edits.
    minimum = min(guard["joint"][edit][side]-guard["start"][edit][side]
                  for edit in SINGLE[1:] for side in ("named","remaining"))
    checks = dict(gain=primary["start"]["mean"]>=rule["minimum_gain_db"]
                      and primary["start"]["low"]>rule["minimum_lower_db"],
                  recurrent=primary["aligned"]["mean"]>=rule["minimum_core_gain_db"]
                      and primary["aligned"]["low"]>rule["minimum_lower_db"],
                  workers=primary["workers"]["mean"]>0.,
                  stems=min(v["mean"] for v in primary["stems"].values())>=-rule["allowed_stem_loss_db"],
                  controls=minimum>=-rule["maximum_control_loss_db"],
                  transitions=min(v["joint"]["start"]["mean"] for v in moves.values())
                        >=-rule["maximum_transition_loss_db"])
    return dict(ordinary=ordinary,transitions=moves,controls=guard,total=summed,
                gates=checks,matched=all(checks.values()),minimum_control=minimum,
                hundredfold=summed["fraction"]["joint"]<=rule["stretch_error_ratio"])


def outcomes(groups,duos):
    if (set(groups)!=set(data.PANELS) or set(duos)!=set(data.PANELS)
            or sum(map(len,groups.values()))!=213 or sum(map(len,duos.values()))!=106):
        raise ValueError("Incomplete matched panels")
    panels = {name:screen_card(name,groups[name],duos[name]) for name in data.PANELS}
    return dict(panels=panels,screen=all(row["matched"] for row in panels.values()),
                hundredfold=all(row["hundredfold"] for row in panels.values()),
                full_measurement_required=True,deployment_qualified=False)


def receipt(p,h,out,launch=None,*,methods=METHODS,program=PROGRAM,decision=outcomes):
    endpoint = sha(out/"endpoint.json")
    anchor = p["frozen_result"]
    if p["evaluation"]!=program or sha(anchor["path"])!=anchor["sha256"]:
        raise ValueError("Changed panel or scoring recipe")
    groups,duos,files,repeated = read_groups(p,h,out,read(anchor["path"]),endpoint,launch,methods=methods)
    count = sum(len(c) for q in (groups,duos) for rows in q.values() for row in rows for c in row["cuts"])
    replayed = sum(len(c) for q in (groups,duos) for rows in q.values() for c in rows[0]["cuts"])
    if count!=PHYSICAL or sha(out/"endpoint.json")!=endpoint:
        raise ArithmeticError("Missing measurements or altered weights")
    return dict(plan_sha256=h,endpoint_sha256=endpoint,files=files,repeats=repeated,
          outcomes=decision(groups,duos),optimizer_updates=p["optimizer_updates"],
          repeated_updates=p["repeated_updates"],physical_inputs=count,transition_inputs=424,
          replayed_inputs=replayed,artists=213,artist_pairs=106,previous_measurements=count,
          full_stream_checks=len(repeated),device="cuda:0",exact_residual=True,host_qualified=False)


@torch.inference_mode()
def score(p,h,out,peers):
    train.require_cuda(p)
    if (out/"result.json").exists():
        raise ValueError("This screen is already complete")
    nets = variants(p,h,out,peers)
    record = receipt(p,h,out,partial(calculate,p,peers,nets))
    train.require_cuda(p)
    core.data.verify_parents(peers)
    save(out/"result.json",record)
    print("Completed matched short run",sha(out/"result.json"),record["outcomes"]["screen"],flush=True)

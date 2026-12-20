"""Measure full worker adaptation and matched attenuation on the same stereo panels."""
from functools import partial

import torch

from . import recurrent_screen as core, recurrent_screen_export as former
from . import recurrent_screen_evaluation as base, protected_drums_metrics as metrics
from . import stem_response_training as train, stem_response_export as export
from .peer_readout_training import save,sha

METHODS = (*core.BENCHMARKS,"recurrent",*train.ARMS)
PROGRAM = base.PROGRAM|dict(methods=list(METHODS),response_pairs=256,activity_floor=train.task.FLOOR)
SINGLE,controls = base.SINGLE,base.controls
read_groups = partial(base.read_groups,methods=METHODS)
music = partial(base.music,methods=METHODS,controls=METHODS[1:-1])
total_error = partial(base.total_error,methods=METHODS)
DEV = train.DEV


def variants(p,h,out,peers):
    train.require_cuda(p)
    weights = export.endpoint(p,out,h)
    anchor,folder,digest = train.recurrent_parent(p)
    control = former.endpoint(anchor,folder,digest)
    adapted = {"recurrent":core.live_model(peers,"joint",*former.components(peers,control,"joint"))}
    heads = {k:core.seed_head(p,k,DEV) for k in ("workers","start")}
    for k in train.ARMS:
        net = export.build(peers,heads["start"],weights,k)
        for name in core.model.SOURCES:
            before,after = peers[name],net.peers[name]
            if not all(any(not torch.equal(a,b) for a,b in zip(x.parameters(),y.parameters(),strict=True))
                       for x,y in ((before.backbone.encoders,after.backbone.encoders),
                                   (before.backbone.mask_heads,after.backbone.mask_heads),
                                   (before.backbone.local,after.backbone.local),
                                   (before.backbone.global_memory,after.backbone.global_memory))):
                raise ArithmeticError("A full worker stage did not change")
        adapted[k] = net
    return heads,adapted


def score_batch(p,peers,nets,examples,audit=False,*,snapshots=None):
    train.require_cuda(p)
    if len(examples)!=1:
        raise ValueError("Score one physical recording at a time")
    heads,adapted = nets
    wave,truth = (torch.stack(q).to(DEV) for q in zip(*examples,strict=True))
    if (wave.shape!=(len(examples),2,core.WARM+core.N) or truth.shape!=(len(examples),4,2,core.WARM+core.N)
            or wave.dtype!=torch.float32 or truth.dtype!=torch.float32):
        raise ValueError("Changed input geometry")
    guard = partial(train.require_cuda,p)
    fixed = base.playback_rows(peers,wave,truth,guard)
    outputs = {k:core.refine(fixed,heads.get(k),k) for k in core.BENCHMARKS}
    for key,net in adapted.items():
        rows = base.playback_rows(net.peers,wave,truth,guard)
        outputs[key] = core.refine(rows,net.adapter,"joint")
        if audit:
            live = net.separate(wave[:1],block=32768)[...,core.WARM:]
            torch.testing.assert_close(live,outputs[key][:1],atol=2.e-5,rtol=2.e-4)
    dry,target = wave[...,core.WARM:],truth[...,core.WARM:]
    measurements = base.measurements(wave,dry,target,outputs,METHODS)
    if snapshots is not None:
        for i in range(wave.size(0)):
            snapshots.append((dry[i],target[i],{k:v[i] for k,v in outputs.items()}))
    return measurements


def responses(ordinary,quieter,truth,dry,*,methods=METHODS):
    """Measure how much of a removed stem changes each estimate.

    Both audio inputs have already been separated. These independent
    full-mute diagnostics never change the model or the promotion rule.
    """
    if (tuple(ordinary)!=methods or not isinstance(quieter,dict) or set(quieter)!=set(train.task.SOURCES)
            or truth.ndim!=3 or truth.shape[:2]!=(4,2) or dry.shape!=truth[0].shape or not dry.size(-1)):
        raise ValueError("Missing paired predictions or source labels")
    result = {}
    mix = float(dry.double().square().sum())
    for j,role in enumerate(train.task.SOURCES):
        if tuple(quieter[role])!=methods:
            raise ValueError("Unmatched estimate order")
        energy = float(truth[j].double().square().sum())
        checks = {}
        for k in methods:
            full,muted = ordinary[k],quieter[role][k]
            if full.shape!=truth.shape or muted.shape!=truth.shape:
                raise ValueError("Mismatched output geometry")
            diff = full.double()-muted.double()
            change = truth[j].double()
            dot = (diff*change).sum((-1,-2)).tolist()
            diff[j] -= change
            err = diff.square().sum((-1,-2)).tolist()
            checks[k] = dict(error=err,projection=dot)
        result[role] = dict(energy=energy,mix=mix,methods=checks)
    return result


def removal_summary(rows,*,methods=METHODS):
    """Report ratios of summed power for each removed source and each method."""
    import math
    result = {}
    for j,role in enumerate(train.task.SOURCES):
        cases = [cut["natural"]["removals"][role] for row in rows for cut in row["cuts"]]
        for one in cases:
            if (tuple(one["methods"])!=methods or min(one["mix"],one["energy"])<0.
                    or any(len(r["error"])!=4 or len(r["projection"])!=4 or min(r["error"])<0.
                           or not all(math.isfinite(x) for x in (*r["error"],*r["projection"]))
                           for r in one["methods"].values())):
                raise ValueError("Invalid physical response measurement")
        active = [v for v in cases if v["energy"]>max(1.e-10,train.task.FLOOR*v["mix"])]
        total = math.fsum(v["energy"] for v in active)
        values = {}
        if total>0:
            for k in methods:
                items = [v["methods"][k] for v in active]
                error = [math.fsum(m["error"][i] for m in items)/total for i in range(4)]
                ratio = math.fsum(m["projection"][j] for m in items)/total
                spill = math.fsum(v for i,v in enumerate(error) if i!=j)
                values[k] = dict(response=ratio,spill=spill,own=error[j],combined=math.fsum(error))
        result[role] = dict(active=len(active),cuts=len(cases),methods=values)
    return result


def calculate(p,peers,nets,items,repeat,*,methods=METHODS,evaluate=None):
    if evaluate is None:
        evaluate = score_batch
    expanded = len(items)==2*len(SINGLE)
    captures = {} if expanded else None
    cuts = [{},{}]
    for i,(j,name,example) in enumerate(items):
        raw = []
        record, = evaluate(p,peers,nets,[example],repeat and i==0,
                              snapshots=raw if expanded else None)
        cuts[j][name] = record
        if expanded and (name=="natural" or name.endswith("_absent")):
            captures[j,name], = raw
    if expanded:
        for j in (0,1):
            dry,truth,estimates = captures[j,"natural"]
            removed = {}
            for index,role in enumerate(train.task.SOURCES):
                x,t,removed[role] = captures[j,role+"_absent"]
                if not torch.equal(dry-truth[index],x) or t[index].count_nonzero():
                    raise ArithmeticError("A mute did not remove exactly the specified source")
            cuts[j]["natural"]["removals"] = responses(estimates,removed,truth,dry,methods=methods)
    return cuts


def screen_card(panel,rows,pairs):
    subset = [rows[i] for i in sorted(controls(rows))]
    ordinary = music(panel,rows,"natural")
    moves = {v:music(panel,pairs,v) for v in base.data.masks.MODES}
    guard = metrics.controlled(panel,subset,METHODS)
    summed = total_error(rows,"natural")
    primary = ordinary["response"]
    rule = train.RULE
    minimum = min(guard["response"][edit][side]-guard["start"][edit][side]
                  for edit in SINGLE[1:] for side in ("named","remaining"))
    checks = dict(gain=primary["start"]["mean"]>=rule["minimum_gain_db"]
                      and primary["start"]["low"]>rule["minimum_lower_db"],
                  matched=primary["direct"]["mean"]>=rule["minimum_matched_gain_db"]
                      and primary["direct"]["low"]>rule["minimum_lower_db"],
                  recurrent=primary["recurrent"]["mean"]>rule["minimum_recurrent_gain_db"],
                  workers=primary["workers"]["mean"]>0.,
                  stems=min(v["mean"] for v in primary["stems"].values())>=-rule["allowed_stem_loss_db"],
                  controls=minimum>=-rule["maximum_control_loss_db"],
                  transitions=min(v["response"]["start"]["mean"] for v in moves.values())
                        >=-rule["maximum_transition_loss_db"])
    return dict(ordinary=ordinary,transitions=moves,controls=guard,total=summed,
                gates=checks,matched=all(checks.values()),minimum_control=minimum,
                hundredfold=summed["fraction"]["response"]<=rule["stretch_error_ratio"])


def outcomes(groups,duos):
    if (set(groups)!=set(base.data.PANELS) or set(duos)!=set(base.data.PANELS)
            or sum(map(len,groups.values()))!=213 or sum(map(len,duos.values()))!=106):
        raise ValueError("Incomplete matched panels")
    panels = {name:screen_card(name,groups[name],duos[name]) for name in base.data.PANELS}
    for key in panels:
        selected = [groups[key][i] for i in sorted(controls(groups[key]))]
        panels[key]["removals"] = removal_summary(selected)
    return dict(panels=panels,screen=all(row["matched"] for row in panels.values()),
                hundredfold=all(row["hundredfold"] for row in panels.values()),
                full_measurement_required=True,deployment_qualified=False)


receipt = partial(base.receipt,methods=METHODS,program=PROGRAM,decision=outcomes)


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

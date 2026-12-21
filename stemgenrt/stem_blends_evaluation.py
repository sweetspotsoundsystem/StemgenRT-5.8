"""Compare full training on shared and source-specific blends at the same latency."""
from functools import partial

import torch

from . import recurrent_screen as core, stem_response_export as former
from . import stem_response_evaluation as paired, latent_exchange as task
from . import recurrent_screen_evaluation as base, protected_drums_metrics as metrics
from . import latent_exchange_export as extra
from . import stem_blends_training as train, stem_blends_export as export
from .peer_readout_training import read,save,sha

METHODS = (*core.BENCHMARKS,"response","exchange",*train.ARMS)
PROGRAM = paired.PROGRAM|dict(methods=list(METHODS),trajectory_steps=list(train.monitor.MARKS))
SINGLE,controls = base.SINGLE,base.controls
read_groups = partial(base.read_groups,methods=METHODS)
music = partial(base.music,methods=METHODS,controls=METHODS[1:-1])
total_error = partial(base.total_error,methods=METHODS)
removal_summary = partial(paired.removal_summary,methods=METHODS)
DEV = train.DEV


def variants(p,h,out,peers):
    train.require_cuda(p)
    weights = export.endpoint(p,out,h)
    anchor,folder,digest = train.exchange.response_parent(p)
    control = former.endpoint(anchor,folder,digest)
    heads = {k:core.seed_head(p,k,DEV) for k in ("workers","start")}
    prior = former.build(peers,heads["start"],control,"response")
    older,src,key = train.exchange_parent(p)
    previous = extra.build(peers,heads["start"],extra.endpoint(older,src,key),"cross")
    candidates = {k:export.build(peers,heads["start"],weights,k) for k in train.ARMS}
    for k,net in candidates.items():
        core.model.inspect_adapter(net.adapter,"joint")
        for name in core.model.SOURCES:
            before,after = peers[name],net.peers[name]
            if not all(any(not torch.equal(a,b) for a,b in zip(x.parameters(),y.parameters(),strict=True))
                       for x,y in ((before.backbone.encoders,after.backbone.encoders),
                                   (before.backbone.mask_heads,after.backbone.mask_heads),
                                   (before.backbone.local,after.backbone.local),
                                   (before.backbone.global_memory,after.backbone.global_memory))):
                raise ArithmeticError("A full worker stage did not change")
    return heads,{"response":prior,"exchange":previous,**candidates}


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
        if key!="exchange":
            rows = base.playback_rows(net.peers,wave,truth,guard)
            head = net.adapter
        else:
            rows = task.replay(net.peers,net.adapter.bridge,wave,truth,guard)
            head = net.adapter.head
        outputs[key] = core.refine(rows,head,"joint")
        if audit:
            live = net.separate(wave[:1],block=32768)[...,core.WARM:]
            torch.testing.assert_close(live,outputs[key][:1],atol=2.e-5,rtol=2.e-4)
    dry,target = wave[...,core.WARM:],truth[...,core.WARM:]
    measurements = base.measurements(wave,dry,target,outputs,METHODS)
    if snapshots is not None:
        for i in range(wave.size(0)):
            snapshots.append((dry[i],target[i],{k:v[i] for k,v in outputs.items()}))
    return measurements


def calculate(p,peers,nets,items,repeat):
    return paired.calculate(p,peers,nets,items,repeat,methods=METHODS,evaluate=score_batch)


def screen_card(panel,rows,pairs):
    subset = [rows[i] for i in sorted(controls(rows))]
    ordinary = music(panel,rows,"natural")
    moves = {v:music(panel,pairs,v) for v in base.data.masks.MODES}
    guard = metrics.controlled(panel,subset,METHODS)
    summed = total_error(rows,"natural")
    primary = ordinary["separate"]
    rule = train.RULE
    minimum = min(guard["separate"][edit][side]-guard["start"][edit][side]
                  for edit in SINGLE[1:] for side in ("named","remaining"))
    checks = dict(gain=primary["start"]["mean"]>=rule["minimum_gain_db"]
                      and primary["start"]["low"]>rule["minimum_lower_db"],
                  matched=primary["shared"]["mean"]>=rule["minimum_matched_gain_db"]
                      and primary["shared"]["low"]>rule["minimum_lower_db"],
                  response=primary["response"]["mean"]>rule["minimum_response_gain_db"],
                  exchange=primary["exchange"]["mean"]>rule["minimum_exchange_gain_db"],
                  workers=primary["workers"]["mean"]>0.,
                  stems=min(v["mean"] for v in primary["stems"].values())>=-rule["allowed_stem_loss_db"],
                  controls=minimum>=-rule["maximum_control_loss_db"],
                  transitions=min(v["separate"]["start"]["mean"] for v in moves.values())
                        >=-rule["maximum_transition_loss_db"])
    return dict(ordinary=ordinary,transitions=moves,controls=guard,total=summed,
                gates=checks,matched=all(checks.values()),minimum_control=minimum,
                hundredfold=summed["fraction"]["separate"]<=rule["stretch_error_ratio"])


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


def compare_final(p,out):
    """The last preview and full evaluation must agree on the same audio."""
    preview=read(out/f"trajectory-{train.TOTAL}.json")
    for (panel,index),item in zip(train.monitor.slots(p),preview["records"],strict=True):
        actual=base.study.compressed(out/panel/f"{index:03}.json.gz")["cuts"][0]["natural"]
        if any(actual[k]!=item[k] for k in ("input","aligned","conservation")):
            raise ArithmeticError("Changed development samples")
        for key in train.monitor.METHODS:
            if (actual["outputs"][key]!=item["outputs"][key] or
                    any(actual[q]["error"][key]!=item[q]["error"][key] for q in ("first","whole"))):
                raise ArithmeticError("Final preview failed to reproduce")


@torch.inference_mode()
def score(p,h,out,peers):
    train.require_cuda(p)
    if (out/"result.json").exists():
        raise ValueError("This screen is already complete")
    nets = variants(p,h,out,peers)
    record = receipt(p,h,out,partial(calculate,p,peers,nets))
    train.require_cuda(p)
    core.data.verify_parents(peers)
    pins=train.monitor.verify(p,h,out,train.TOTAL,read(out/"endpoint.json")["logical_state"])
    if pins!=read(out/"endpoint.json")["trajectory"]:
        raise ArithmeticError("Unexpected development previews")
    compare_final(p,out)
    save(out/"result.json",record)
    print("Completed the full training schedule",sha(out/"result.json"),record["outcomes"]["screen"],flush=True)

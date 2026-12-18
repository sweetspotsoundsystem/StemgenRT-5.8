"""Compare interlayer exchange with private attention and a frozen routing intervention."""
from functools import partial

import torch

from . import recurrent_screen as core, stem_response_export as former
from . import stem_response_evaluation as paired, latent_exchange as task
from . import recurrent_screen_evaluation as base, protected_drums_metrics as metrics
from . import latent_exchange_training as train, latent_exchange_export as export
from .peer_readout_training import save,sha

METHODS = (*core.BENCHMARKS,"response","masked",*train.ARMS)
PROGRAM = paired.PROGRAM|dict(methods=list(METHODS),mask_control="masked")
SINGLE,controls = base.SINGLE,base.controls
read_groups = partial(base.read_groups,methods=METHODS)
music = partial(base.music,methods=METHODS,controls=METHODS[1:-1])
total_error = partial(base.total_error,methods=METHODS)
removal_summary = partial(paired.removal_summary,methods=METHODS)
DEV = train.DEV


def masked(net):
    """Retain every trained parameter. Block off-worker contacts in the middle only."""
    if net.training or net.adapter.arm!="cross" or any(t.requires_grad for t in net.parameters()):
        raise ValueError("Expected the frozen cross-worker branch")
    task.inspect_adapter(net.adapter,"cross")
    with torch.random.fork_rng(devices=[]),torch.device("cpu"):
        bridge = task.Bridge("self")
    bridge.load_state_dict(net.adapter.bridge.state_dict(),strict=True)
    bridge.to(net.adapter.head.window.device).eval().requires_grad_(False)
    control = task.StreamingExchange(dict(net.peers.items()),task.Stages(net.adapter.head,bridge).eval())
    if any(not torch.equal(u,v) for u,v in zip(control.parameters(),net.parameters(),strict=True)):
        raise ArithmeticError("The routing intervention changed the trained weights")
    return control


def variants(p,h,out,peers):
    train.require_cuda(p)
    weights = export.endpoint(p,out,h)
    anchor,folder,digest = train.response_parent(p)
    control = former.endpoint(anchor,folder,digest)
    heads = {k:core.seed_head(p,k,DEV) for k in ("workers","start")}
    prior = former.build(peers,heads["start"],control,"response")
    candidates = {k:export.build(peers,heads["start"],weights,k) for k in train.ARMS}
    for k,net in candidates.items():
        task.inspect_adapter(net.adapter,k)
        if any(not torch.count_nonzero(layer.weight) for layer in net.adapter.bridge.receive):
            raise ArithmeticError("An exchange projection remained silent")
        for name in core.model.SOURCES:
            before,after = peers[name],net.peers[name]
            if not all(any(not torch.equal(a,b) for a,b in zip(x.parameters(),y.parameters(),strict=True))
                       for x,y in ((before.backbone.encoders,after.backbone.encoders),
                                   (before.backbone.mask_heads,after.backbone.mask_heads),
                                   (before.backbone.local,after.backbone.local),
                                   (before.backbone.global_memory,after.backbone.global_memory))):
                raise ArithmeticError("A full worker stage did not change")
    return heads,{"response":prior,"masked":masked(candidates["cross"]),**candidates}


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
        if key=="response":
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
    primary = ordinary["cross"]
    rule = train.RULE
    minimum = min(guard["cross"][edit][side]-guard["start"][edit][side]
                  for edit in SINGLE[1:] for side in ("named","remaining"))
    checks = dict(gain=primary["start"]["mean"]>=rule["minimum_gain_db"]
                      and primary["start"]["low"]>rule["minimum_lower_db"],
                  matched=primary["self"]["mean"]>=rule["minimum_matched_gain_db"]
                      and primary["self"]["low"]>rule["minimum_lower_db"],
                  response=primary["response"]["mean"]>rule["minimum_response_gain_db"],
                  masked=primary["masked"]["mean"]>rule["minimum_masked_gain_db"],
                  workers=primary["workers"]["mean"]>0.,
                  stems=min(v["mean"] for v in primary["stems"].values())>=-rule["allowed_stem_loss_db"],
                  controls=minimum>=-rule["maximum_control_loss_db"],
                  transitions=min(v["cross"]["start"]["mean"] for v in moves.values())
                        >=-rule["maximum_transition_loss_db"])
    return dict(ordinary=ordinary,transitions=moves,controls=guard,total=summed,
                gates=checks,matched=all(checks.values()),minimum_control=minimum,
                hundredfold=summed["fraction"]["cross"]<=rule["stretch_error_ratio"])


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

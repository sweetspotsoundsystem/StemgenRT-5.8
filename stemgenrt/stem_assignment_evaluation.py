"""Score the assignment objective and replay a frozen source-specific blend control."""
import math
from functools import partial

import torch

from . import recurrent_screen as core, stem_response_export as former
from . import stem_response_evaluation as paired, latent_exchange as task
from . import recurrent_screen_evaluation as base, protected_drums_metrics as metrics
from . import latent_exchange_export as extra
from . import stem_assignment_training as train, stem_assignment_export as export
from . import stem_blends_export as baseline
from .peer_readout_training import read,save,sha

METHODS = (*core.BENCHMARKS,"response","exchange",train.BASE,*train.ARMS)
PROGRAM = paired.PROGRAM|dict(methods=list(METHODS),trajectory_steps=list(train.monitor.MARKS),matched_blend_replays=1362)
SINGLE,controls = base.SINGLE,base.controls
read_groups = partial(base.read_groups,methods=METHODS)
music = partial(base.music,methods=METHODS,controls=METHODS[1:-1])
total_error = partial(base.total_error,methods=METHODS)
removal_summary = partial(paired.removal_summary,methods=METHODS)
DEV = train.DEV


def variants(p,h,out,peers):
    train.require_cuda(p)
    weights = export.endpoint(p,out,h)
    anchor,folder,digest = train.control.exchange.response_parent(p)
    control = former.endpoint(anchor,folder,digest)
    heads = {k:core.seed_head(p,k,DEV) for k in ("workers","start")}
    prior = former.build(peers,heads["start"],control,"response")
    older,src,key = train.control.exchange_parent(p)
    previous = extra.build(peers,heads["start"],extra.endpoint(older,src,key),"cross")
    reference,path,control_key = train.parent(p)
    matched = baseline.build(peers,heads["start"],baseline.endpoint(reference,path,control_key),train.BASE)
    candidates = {k:export.build(peers,heads["start"],weights,k) for k in train.ARMS}
    verify_workers(peers, candidates.values())
    return heads,{"response":prior,"exchange":previous,train.BASE:matched,**candidates}


def verify_workers(peers, candidates):
    """Each fitted live specialist must have changed in all four stages."""
    for net in candidates:
        core.model.inspect_adapter(net.adapter,"joint")
        for name in core.model.SOURCES:
            before,after = peers[name],net.peers[name]
            if not all(any(not torch.equal(a,b) for a,b in zip(x.parameters(),y.parameters(),strict=True))
                       for x,y in ((before.backbone.encoders,after.backbone.encoders),
                                   (before.backbone.mask_heads,after.backbone.mask_heads),
                                   (before.backbone.local,after.backbone.local),
                                   (before.backbone.global_memory,after.backbone.global_memory))):
                raise ArithmeticError("A full worker stage did not change")


def score_batch(p,peers,nets,examples,audit=False,*,snapshots=None,methods=METHODS):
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
    measurements = base.measurements(wave,dry,target,outputs,methods)
    if snapshots is not None:
        for i in range(wave.size(0)):
            snapshots.append((dry[i],target[i],{k:v[i] for k,v in outputs.items()}))
    return measurements


def calculate(p,peers,nets,items,repeat):
    return paired.calculate(p,peers,nets,items,repeat,methods=METHODS,evaluate=score_batch)


def dense_music(rows, *, methods=METHODS, rule=train.RULE):
    """Evaluate passages with all four instruments independently of the pooled gain."""
    primary, control = methods[-1], rule["control"]
    if primary in ("start", control) or control not in methods[:-1] or control == "start":
        raise ValueError("Distinct candidate and matched control required")
    errors = {k:[] for k in ("start", control, primary)}
    for artist in rows:
        for cut in artist["cuts"]:
            whole = cut["natural"]["whole"]
            target = whole["target"]
            if len(target) != 4 or any(v < 0. or not math.isfinite(v) for v in target):
                raise ValueError("Invalid four-source reference power")
            total = math.fsum(target)
            if total == 0. or min(target) < rule["minimum_source_share"] * total:
                continue
            for key in errors:
                values = whole["error"][key]
                if len(values) != 4 or any(v < 0. or not math.isfinite(v) for v in values):
                    raise ValueError("Invalid four-source error")
                errors[key].append(math.fsum(values))
    candidate = errors[primary]
    n = len(candidate)
    result = dict(passages=n, passes=False, effects={})
    if not n:
        return result
    for key in ("start", control):
        before = errors[key]
        effect = 10.*math.log10(max(math.fsum(before), 1.e-20)/max(math.fsum(candidate), 1.e-20))
        wins = sum(a > b for a, b in zip(before, candidate, strict=True))
        result["effects"][key] = dict(db=effect, wins=wins)
    start, matched = (result["effects"][k] for k in ("start", control))
    result["passes"] = (start["db"] >= rule["minimum_dense_gain_db"]
                          and matched["db"] >= rule["minimum_dense_matched_db"]
                          and 2*min(start["wins"], matched["wins"]) > n)
    return result


def screen_card(panel,rows,pairs, *, methods=METHODS, rule=train.RULE):
    subset = [rows[i] for i in sorted(controls(rows))]
    evaluate = partial(base.music,methods=methods,controls=methods[1:-1])
    ordinary = evaluate(panel,rows,"natural")
    moves = {v:evaluate(panel,pairs,v) for v in base.data.masks.MODES}
    guard = metrics.controlled(panel,subset,methods)
    summed = base.total_error(rows,"natural",methods=methods)
    name, control = methods[-1], rule["control"]
    primary = ordinary[name]
    minimum = min(guard[name][edit][side]-guard["start"][edit][side]
                  for edit in SINGLE[1:] for side in ("named","remaining"))
    dense = dense_music(rows,methods=methods,rule=rule)
    checks = dict(dense=dense["passes"],
                  gain=primary["start"]["mean"]>=rule["minimum_gain_db"]
                      and primary["start"]["low"]>rule["minimum_lower_db"],
                  matched=primary[control]["mean"]>=rule["minimum_matched_gain_db"]
                      and primary[control]["low"]>rule["minimum_lower_db"],
                  response=primary["response"]["mean"]>rule["minimum_response_gain_db"],
                  exchange=primary["exchange"]["mean"]>rule["minimum_exchange_gain_db"],
                  workers=primary["workers"]["mean"]>0.,
                  stems=min(v["mean"] for v in primary["stems"].values())>=-rule["allowed_stem_loss_db"],
                  controls=minimum>=-rule["maximum_control_loss_db"],
                  transitions=min(v[name]["start"]["mean"] for v in moves.values())
                        >=-rule["maximum_transition_loss_db"])
    if "minimum_blend_gain_db" in rule:
        checks["blend"] = primary["separate"]["mean"] > rule["minimum_blend_gain_db"]
    if "minimum_assignment_gain_db" in rule:
        checks["assignment"] = primary["assignment"]["mean"] > rule["minimum_assignment_gain_db"]
    return dict(dense=dense,ordinary=ordinary,transitions=moves,controls=guard,total=summed,
                gates=checks,matched=all(checks.values()),minimum_control=minimum,
                hundredfold=summed["fraction"][name]<=rule["stretch_error_ratio"])


def outcomes(groups,duos, *, methods=METHODS, rule=train.RULE):
    if (set(groups)!=set(base.data.PANELS) or set(duos)!=set(base.data.PANELS)
            or sum(map(len,groups.values()))!=213 or sum(map(len,duos.values()))!=106):
        raise ValueError("Incomplete matched panels")
    panels = {name:screen_card(name,groups[name],duos[name],methods=methods,rule=rule) for name in base.data.PANELS}
    for key in panels:
        selected = [groups[key][i] for i in sorted(controls(groups[key]))]
        panels[key]["removals"] = paired.removal_summary(selected,methods=methods)
    return dict(panels=panels,screen=all(row["matched"] for row in panels.values()),
                hundredfold=all(row["hundredfold"] for row in panels.values()),
                full_measurement_required=True,deployment_qualified=False)


receipt = partial(base.receipt,methods=METHODS,program=PROGRAM,decision=outcomes)


def matched_record(fresh, prior, *, methods=METHODS):
    """Compare every baseline estimate with the saved result from the paired run."""
    if any(fresh[k] != prior[k] for k in ("input", "aligned", "conservation")):
        raise ArithmeticError("The matched comparison used different labels or input")
    for key in methods[:-1]:
        if fresh["outputs"][key] != prior["outputs"][key]:
            raise ArithmeticError("A matched reference waveform changed")
        for field in ("first", "whole"):
            x, y = fresh[field], prior[field]
            if x["mix"] != y["mix"] or x["target"] != y["target"] or x["error"][key] != y["error"][key]:
                raise ArithmeticError("A matched power changed")
    if fresh.get("removals") or prior.get("removals"):
        for role in train.control.earlier.SOURCES:
            a, b = fresh["removals"][role], prior["removals"][role]
            if (any(a[k] != b[k] for k in ("energy", "mix"))
                    or any(a["methods"][k] != b["methods"][k] for k in methods[:-1])):
                raise ArithmeticError("A matched mute response changed")


def compare_matched(p, out, fresh, *, methods=METHODS, trial=train):
    _, older, digest = trial.parent(p)
    old = read(older/"result.json")
    if (old["plan_sha256"] != digest or set(old["files"]) != set(fresh["files"])
            or len(fresh["files"]) != 319):
        raise ValueError("Changed control study")
    count = 0
    for name, pin in old["files"].items():
        before, after = older/name, out/name
        trial.check_pin(p, before)
        if sha(before) != pin or sha(after) != fresh["files"][name]:
            raise ArithmeticError("Changed matched comparison file")
        x, y = (base.study.compressed(path)["cuts"] for path in (before, after))
        for a, b in zip(x, y, strict=True):
            if set(a) != set(b):
                raise ValueError("Unmatched physical control")
            for kind in a:
                matched_record(b[kind], a[kind], methods=methods)
                count += 1
    if count != 1362:
        raise ValueError("Missing matched measurements")
    return count


def compare_final(p,out, *, trial=train):
    """The last preview and full evaluation must agree on the same audio."""
    preview=read(out/f"trajectory-{trial.TOTAL}.json")
    for (panel,index),item in zip(trial.monitor.slots(p),preview["records"],strict=True):
        actual=base.study.compressed(out/panel/f"{index:03}.json.gz")["cuts"][0]["natural"]
        if any(actual[k]!=item[k] for k in ("input","aligned","conservation")):
            raise ArithmeticError("Changed development samples")
        for key in trial.PREVIEW:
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
    pins=train.monitor.verify(p,h,out,train.TOTAL,read(out/"endpoint.json")["logical_state"],methods=train.PREVIEW)
    if pins!=read(out/"endpoint.json")["trajectory"]:
        raise ArithmeticError("Unexpected development previews")
    compare_final(p,out)
    record["matched_blend_replays"] = compare_matched(p,out,record)
    train.require_cuda(p)
    save(out/"result.json",record)
    print("Completed the full training schedule",sha(out/"result.json"),record["outcomes"]["screen"],flush=True)

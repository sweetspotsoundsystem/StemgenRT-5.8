"""Paired artist metrics for a fixed, marked Bass continuation experiment."""
import math
import numpy as np

from . import estimated_bass_history as signal

SCHEMA = "estimated-bass-history-v1"
SEED = 20261215
TIMES = {"early":(0,1),"late":(2,)}
PAIRS = [(k,"ordinary") for k in signal.NAMES[1:]] + [
    ("estimated","level"),("estimated","scaled_history"),("estimated","silent_history")]
STEMS = ("bass","other")
RULE = dict(primary="estimated",baseline="ordinary",systems=list(signal.NAMES),conditions=list(signal.CONDITIONS),
            marker=signal.CUT,observed_through=signal.END,frames=signal.KEEP,gate_observation=signal.OBSERVE,
            crossfade=signal.cfg.CROSSFADE,edge=signal.EDGE,skip=signal.cfg.SKIP,hop=signal.HOP,
            windows=[list(v) for v in signal.cfg.WINDOWS],activity_floor=signal.FLOOR,
            gate_rms=[.25,.75],blend_max=.5,prior_controls=138,artists=69,minimum_group=25,draws=20000,
            seed=SEED,error_floor=1.e-8,stop_db=.50,quiet_db=.10,shape_db=.03,
            stronger_than_controls_db=.10,natural_floor_db=-.02,other_floor_db=-.03,worst_natural_db=-.5,
            late_target_floor_db=-.05,late_other_floor_db=-.05)


def _valid(arr):
    return len(arr)==3 and all(type(x) in (int,float) and x>=0. and math.isfinite(x) for x in arr)


def check(kind,row):
    if (kind not in signal.CONDITIONS or set(row["errors"])!=set(signal.NAMES)
            or row["same_continuation"] is not True or row["unchanged_drums_vocals"] is not True
            or row["exact_residual"] is not True or not _valid(row["energy"]) or not _valid(row["source_energy"])
            or type(row["unmatched"]) is not int or not 0<=row["unmatched"]<=math.ceil(signal.KEEP/signal.HOP)):
        raise ValueError("Incomplete comparison")
    event = row["event"]
    if (event["gate"]!=signal.weight(event["before"],event["after"]) or not 0.<=event["scale"]<=1.
            or (kind=="stop")!=(sum(row["source_energy"])==0.)):
        raise ValueError("Invalid stimulus or gate")
    for k,data in row["errors"].items():
        if set(data)!=set(STEMS) or not all(_valid(v) for v in data.values()):
            raise ValueError("Invalid error energy")
        if not event["gate"] and k in ("estimated","global_only","scaled_history","silent_history","level"):
            if data!=row["errors"]["ordinary"]:
                raise ValueError("The closed gate altered a result")
    if kind=="stop" and not row["unmatched"]:
        a,b = (sum(row["errors"][k]["bass"]) for k in ("estimated","level"))
        if not math.isclose(a,b,rel_tol=5.e-7,abs_tol=1.e-20):
            raise ValueError("Mismatched level on a stop")


def change(row,system,base,source,period):
    indices = TIMES[period]
    power = math.fsum(row["energy"][j] for j in indices)
    if power<=1.e-8:
        return None
    def err(k):
        return math.fsum(row["errors"][k][source][j] for j in indices)+power*RULE["error_floor"]
    return 10.*math.log10(err(base)/err(system))


def stats(values,interval):
    values = [v for v in values if v is not None]
    if not values:
        return dict(n=0,wins=0,mean=None,worst=None,ci95=None)
    x = np.asarray(values,np.float64)
    if not np.isfinite(x).all():
        raise ArithmeticError("Nonfinite change")
    span = None
    if interval:
        draws = np.random.default_rng(SEED).choice(x,size=(RULE["draws"],len(x)),replace=True)
        span = np.quantile(draws.mean(1),[.025,.975]).tolist()
    return dict(n=len(x),wins=int((x>0.).sum()),mean=float(x.mean()),worst=float(x.min()),ci95=span)


def label(system,base,kind,source,period):
    return "/".join([system,base,kind,source,period])


def decision(metrics,unmatched):
    def take(kind,source="bass",period="early",base="ordinary"):
        return metrics[label("estimated",base,kind,source,period)]
    def benefit(q,minimum):
        return q["mean"]>=minimum and q["ci95"][0]>0.
    checks = dict(available=all(v["n"]>=RULE["minimum_group"] for v in metrics.values()),level_matched=unmatched==0)
    if not checks["available"]:
        return checks
    checks["stop"] = benefit(take("stop"),RULE["stop_db"])
    checks["quiet"] = benefit(take("quiet"),RULE["quiet_db"])
    checks["shape"] = benefit(take("quiet",base="level"),RULE["shape_db"])
    checks["history"] = all(benefit(take("stop",base=b),RULE["stronger_than_controls_db"])
                             for b in ("scaled_history","silent_history"))
    checks["natural"] = all(take("natural",s,t)["mean"]>=RULE["natural_floor_db"]
                             and take("natural",s,t)["worst"]>=RULE["worst_natural_db"]
                             for t in TIMES for s in STEMS)
    checks["other"] = all(take(k,"other")["mean"]>=RULE["other_floor_db"] for k in ("stop","quiet"))
    checks["late"] = all(take(k,"bass","late")["mean"]>=RULE["late_target_floor_db"]
                         and take(k,"other","late")["mean"]>=RULE["late_other_floor_db"]
                         for k in ("stop","quiet"))
    return checks


def summarize(groups):
    if (set(groups)!={"commercial","studio"} or len(groups["commercial"])!=32 or len(groups["studio"])!=37):
        raise ValueError("Expected all enrolled artists")
    result = {}
    for group,panel in groups.items():
        for row in panel:
            if set(row)!=set(signal.CONDITIONS):
                raise ValueError("Unmatched continuation")
            for k,r in row.items():
                check(k,r)
        measures = {}
        for system,base in PAIRS:
            for kind in signal.CONDITIONS:
                for source in STEMS:
                    for period in TIMES:
                        q = [change(row[kind],system,base,source,period) for row in panel]
                        key = label(system,base,kind,source,period)
                        measures[key] = stats(q,system=="estimated")
        unmatched = sum(item["unmatched"] for row in panel for item in row.values())
        checks = decision(measures,unmatched)
        activation = {k:sum(row[k]["event"]["gate"]>0. for row in panel) for k in signal.CONDITIONS}
        result[group] = dict(measures=measures,checks=checks,passed=all(checks.values()),
                             active=activation,unmatched=unmatched)
    return result

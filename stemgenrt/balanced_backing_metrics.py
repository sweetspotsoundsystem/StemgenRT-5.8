"""Score a fixed signed percussion experiment with matched training excerpts."""
import math
import numpy as np

from . import balanced_backing as cue
from . import leading_silence_metrics as previous

SCHEMA = "balanced-backing-replay-v1"
ROLES,KINDS,METRICS = previous.ROLES,previous.KINDS,previous.METRICS
OFF_TARGET = previous.OFF_TARGET
COMPARISONS = cue.SYSTEMS[1:]
PLAYBACK = ("original","beat_plus","beat_minus","half")
CACHED = ("zero","beat_plus","beat_minus")
RULE = dict(primary=cue.PRIMARY,baseline="original",systems=list(cue.SYSTEMS),metric="other_to_bass",
            waveform="stereo_120_bpm_hats_and_claps",lowest_hz=500,level=cue.LEVEL,peak=cue.PEAK,
            gain_limit=cue.GAIN_LIMIT,seed=cue.SEED,half_weight=.5,score_floor_fraction=1.e-8,
            width=cue.WIDTH,start=120832,stop=152576,excerpts=140,per_artist=2,positions=9,
            mixed=list(cue.MIXED),alone=list(cue.ALONE),minimum_stereo_power=1.e-5,
            recorded_block=32768,postprocess_block=131072,minimum_artists=20,draws=20000,
            gain_db=.5,win_fraction=.60,minimum_pooled_db=0.,stem_floor_db=-.010,mean_floor_db=-.005,
            guard_mean_db=-.030,guard_worst_db=-.50,large_fraction=.10,
            native_clips=[0,64,92],native_kinds=["natural","other_solo","bass_solo","bass_absent"],
            native_systems=list(PLAYBACK),native_backing=list(CACHED),absolute=2.e-5,relative=2.e-4,maximum_outside=0)
FRAMES = RULE["stop"]-RULE["start"]
HINTS = ("odd_beat","odd_diffuse","odd_reference","activity")


def validate(kind,row):
    if (kind not in KINDS or row["frames"]!=FRAMES or type(row["frames"]) is not int
            or not previous._positive(row["mix_energy"]) or set(row["errors"])!=set(cue.SYSTEMS)
            or set(row["hints"])!=set(HINTS) or not all(previous._positive(x) for x in row["hints"].values())
            or not 1.<=row["gain"]<=cue.GAIN_LIMIT or row["exact_residual"] is not True
            or row["unchanged_drums_vocals"] is not True):
        raise ValueError("Invalid measurement")
    for energies in (row["target_energy"],*row["errors"].values()):
        if len(energies)!=4 or not all(previous._positive(v) for v in energies):
            raise ValueError("Invalid source energies")
    for energies in row["errors"].values():
        if any(energies[j]!=row["errors"]["original"][j] for j in (0,2)):
            raise ValueError("A protected source changed")
    if kind!="natural":
        source,mode = kind.split("_")
        j = ROLES.index(source)
        target = row["target_energy"]
        if mode=="solo":
            if any(not math.isclose(v,row["mix_energy"] if k==j else 0.,rel_tol=1.e-12)
                   for k,v in enumerate(target)):
                raise ValueError("Changed solo target")
        elif target[j]!=0.:
            raise ValueError("The removed target must be silent")


def eligible(row):
    return row["mix_energy"]>=2*FRAMES*RULE["minimum_stereo_power"]


def change(rows,system,indices):
    power = math.fsum(r["mix_energy"] for r in rows)
    if power<=1.e-8:
        return None
    def value(arm):
        err = math.fsum(r["errors"][arm][j] for r in rows for j in indices)
        return err+power*RULE["score_floor_fraction"]
    return 10.*math.log10(value("original")/value(system))


def artist(rows,system):
    if system not in COMPARISONS or len(rows)!=2 or any(set(r)!=set(KINDS) for r in rows):
        raise ValueError("Unmatched clips")
    def score(kind,indices):
        trials = [r[kind] for r in rows]
        power = math.fsum(q["mix_energy"] for q in trials)
        if kind.endswith("_solo") and power<4*FRAMES*RULE["minimum_stereo_power"]:
            return None
        if kind=="natural" and math.fsum(q["target_energy"][indices[0]] for q in trials)<1.e-5*power:
            return None
        return change(trials,system,indices)
    result = {name:score("natural",(j,)) for j,name in enumerate(ROLES)}
    parts = list(result.values())
    result["four_stems"] = None if None in parts else math.fsum(parts)/4
    for k in KINDS[1:]:
        result[k] = score(k,(ROLES.index(k.split("_")[0]),))
    for j,key in enumerate(OFF_TARGET):
        result[key] = score("other_solo",(j,))
    result["other_spill"] = score("other_solo",(0,1,2))
    return result


def auc(a,b):
    """The probability of ranking a problem above a real Bass example."""
    if not a or not b:
        return None
    return sum((x>y)+.5*(x==y) for x in a for y in b)/(len(a)*len(b))


def passage(panel):
    """Descriptive ranking only. There is no trained threshold or classifier."""
    active = [p["other_solo"] for p in panel if eligible(p["other_solo"])]
    true = [p["bass_solo"] for p in panel if eligible(p["bass_solo"])]
    def large(x,arm):
        return x["errors"][arm][1]>RULE["large_fraction"]*x["mix_energy"]
    problem = [p for p in active if large(p,"original")]
    controls = {}
    for arm in cue.SYSTEMS:
        controls[arm] = dict(pooled=change(active,arm,(1,)),large_pooled=change(problem,arm,(1,)),
            bass_pooled=change(true,arm,(1,)),large=sum(large(x,arm) for x in active),
            new_large=sum(large(x,arm) and not large(x,"original") for x in active),
            bass_large=sum(large(x,arm) for x in true),
            new_bass_large=sum(large(x,arm) and not large(x,"original") for x in true))
    def signals(group,key):
        return [p["hints"][key]/p["mix_energy"] for p in group]
    return dict(other=len(active),bass=len(true),large=len(problem),by_system=controls,
                auc={k:auc(signals(problem,k),signals(true,k)) for k in HINTS})


def stats(values,bootstrap):
    raw = [v for v in values if v is not None]
    out = previous.stats(values,False)
    if raw and bootstrap:
        draws = np.random.default_rng(cue.SEED).choice(raw,size=(RULE["draws"],len(raw)),replace=True)
        out["ci95"] = np.percentile(draws.mean(1),[2.5,97.5]).tolist()
    return out


def criteria(primary,levels):
    score = primary[RULE["metric"]]
    checks = {"complete":all(primary[k]["n"]>=RULE["minimum_artists"] for k in METRICS)}
    if not checks["complete"]:
        return checks
    a = levels["by_system"][cue.PRIMARY]
    checks["leakage"] = (score["mean"]>=RULE["gain_db"] and score["ci95"][0]>0.
                         and score["wins"]>=math.ceil(score["n"]*RULE["win_fraction"]))
    checks["pooled"] = (a["pooled"] is not None and a["pooled"]>RULE["minimum_pooled_db"]
                         and (not levels["large"] or a["large_pooled"]>=0.) and a["new_large"]==0)
    checks["all_leakage"] = primary["other_spill"]["mean"]>=0. and primary["other_solo"]["mean"]>=0.
    checks["natural"] = (primary["four_stems"]["mean"]>=RULE["mean_floor_db"]
                         and all(primary[k]["mean"]>=RULE["stem_floor_db"] for k in ROLES))
    checks["true_bass"] = (primary["bass_solo"]["mean"]>=RULE["stem_floor_db"]
                           and a["bass_pooled"] is not None and a["bass_pooled"]>=RULE["stem_floor_db"]
                           and a["new_bass_large"]==0)
    checks["interventions"] = all(primary[k]["mean"]>=RULE["guard_mean_db"]
                                   and primary[k]["worst"]>=RULE["guard_worst_db"]
                                   for k in (*KINDS[1:],*OFF_TARGET,"other_spill"))
    return checks


def summarize(clips,scores):
    pairs = previous.phase.clip_schedule(clips)
    if len(scores)!=len(clips):
        raise ValueError("Expected all training excerpts")
    for row in scores:
        if set(row)!=set(KINDS):
            raise ValueError("Missing intervention")
        for k,item in row.items():
            validate(k,item)
    results = {}
    for group in ("commercial","studio"):
        selected = [[scores[a],scores[b]] for label,(a,b) in pairs if label==group]
        levels = passage([row for pair in selected for row in pair])
        arms = {}
        for arm in COMPARISONS:
            rows = [artist(x,arm) for x in selected]
            arms[arm] = {k:stats([r[k] for r in rows],arm==cue.PRIMARY) for k in METRICS}
        checks = criteria(arms[cue.PRIMARY],levels)
        results[group] = dict(comparisons=arms,passages=levels,checks=checks,passed=all(checks.values()))
    return results

"""Paired artist comparisons for the streaming communication experiment.

Inputs are the CUDA error sums over identical samples, summed across the
two excerpts of each artist before taking a ratio. Within each panel weight
the two source collections equally. Give each artist equal weight in its
collection. For the four-stem metric require all four references active.
"""
import numpy as np

from . import specialist_exchange as link
from .rhythm_measurements import KINDS, ROLES

METHODS = ("release",*link.ARMS)
VIEWS = (*KINDS,"cold","jump")
PORTIONS = ("whole","first")
N = {"studio":40,"commercial":64}
STRATA = {"studio":("moisesdb_train","musdb18hq_train"),
          "commercial":("lower_vocal_level","higher_vocal_level")}
COUNTS = {"studio":(14,26),"commercial":(32,32)}
REPEATS, SEED = 20000, 2026121411
RULE = dict(minimum_release_db=.2,minimum_control_db=.05,minimum_fraction=2./3.,
            minimum_artists=20,minimum_artist_group=4,maximum_mean_stem_loss=0.,
            minimum_cue_db=-.02,minimum_controlled_db=-.10,
            minimum_active_power_ratio=1.e-5,relative_floor=1.e-8,absolute_floor=1.e-12,
            primary="current",matched="local",secondary="previous",bootstrap=REPEATS,seed=SEED,
            warm_samples=88064,samples=65536,first_samples=4096,graph_alignment=128,
            max_extra_analysis_samples=0,maximum_dense_fraction=.06,added_host_approval=False)


def sample_weights(counts):
    """Get exactly reproducible independently stratified artist resamples."""
    if len(counts)!=2 or min(counts)<1:
        raise ValueError("Both strata must contribute")
    rng = np.random.default_rng(SEED)
    groups = []
    for n in counts:
        draws = rng.integers(0,n,size=(REPEATS,n))
        one = np.arange(REPEATS)[:,None]*n + draws
        groups.append(np.bincount(one.ravel(),minlength=REPEATS*n).reshape(REPEATS,n)/float(2*n))
    return np.concatenate(groups,axis=1)


def paired(blocks,weights=None):
    """Each column is a separate dB comparison on the same artist list."""
    if len(blocks)!=2 or any(z.ndim!=2 or not np.isfinite(z).all() for z in blocks):
        raise ValueError("Two finite matched score tables required")
    counts = [len(z) for z in blocks]
    if min(counts)<1 or blocks[0].shape[1]!=blocks[1].shape[1]:
        raise ValueError("Empty or mismatched panels")
    values = np.concatenate(blocks)
    if weights is None:
        weights = sample_weights(counts)
    if weights.shape!=(REPEATS,len(values)):
        raise ValueError("Wrong bootstrap population")
    center = .5*(blocks[0].mean(0)+blocks[1].mean(0))
    bounds = np.quantile(weights@values,[.025,.975],axis=0)
    return [dict(mean=float(x),low=float(a),high=float(b),n=len(values),strata=counts,
                 wins=int((col>0).sum()),losses=int((col<0).sum()),worst=float(col.min()),
                 median=float(np.median(col)))
            for x,a,b,col in zip(center,bounds[0],bounds[1],values.T,strict=True)]


def gain(reference,other,floor):
    if (np.any(floor<=0.) or np.any(reference<0.) or np.any(other<0.)
            or not all(np.isfinite(v).all() for v in (reference,other,floor))):
        raise ValueError("Nonphysical error sums")
    return 10.*np.log10((reference+floor)/(other+floor))


def artists(records,view,part,methods=METHODS):
    if view not in VIEWS or part not in PORTIONS:
        raise ValueError("Unregistered condition")
    measurements = [[clip[view][part] for clip in item["cuts"]] for item in records]
    if any(len(row)!=2 for row in measurements):
        raise ValueError("Each artist needs both excerpts")
    return sum_cuts(measurements,methods)


def sum_cuts(measurements,methods):
    """Validate the measured powers before pooling, so one bad cut cannot hide behind another."""
    n = len(measurements)
    sources = np.asarray([[v["target"] for v in row] for row in measurements],np.float64)
    mix = np.asarray([[v["mix"] for v in row] for row in measurements],np.float64)
    errors = np.asarray([[[v["error"][k] for k in methods] for v in row] for row in measurements],np.float64)
    if (sources.shape!=(n,2,4) or errors.shape!=(n,2,4,4) or mix.shape!=(n,2)
            or any(not np.isfinite(x).all() or np.any(x<0.) for x in (mix,sources,errors))):
        raise ValueError("Missing or invalid measured values")
    sums = tuple(a.sum(1) for a in (sources,mix,errors))
    if any(not np.isfinite(x).all() for x in sums):
        raise ValueError("Unrepresentable power sum")
    return sums


def group(records,panel,arm,*,family=link):
    methods = ("release",*family.ARMS)
    if len(methods)!=4 or methods[1]!="local" or len(set(methods))!=4:
        raise ValueError("Expected the release, local control and two experimental arms")
    if arm not in family.ARMS or len(records)!=N[panel]:
        raise ValueError("Unexpected model or artist set")
    label = np.asarray([r["root"] for r in records])
    sub = [label==key for key in STRATA[panel]]
    if (tuple(int(mask.sum()) for mask in sub)!=COUNTS[panel]
            or len({x["artist"] for x in records})!=len(records)):
        raise ValueError("Panel membership changed")
    src,mix,errors = artists(records,"natural","whole",methods)
    floor = np.maximum(RULE["absolute_floor"],mix*RULE["relative_floor"])
    active = src>np.maximum(1.e-12,mix[:,None]*RULE["minimum_active_power_ratio"])
    eligible = active.all(1)
    idx = methods.index(arm)
    subsets = [m&eligible for m in sub]
    if any(not m.any() for m in subsets):
        raise ValueError("No eligible tracks in one stratum")
    w = sample_weights([int(mask.sum()) for mask in subsets])
    def assess(a,columns):
        return dict(zip(columns,paired([a[m] for m in subsets],w),strict=True))
    comparisons = {}
    for method in ("release","local"):
        delta = gain(errors[:,methods.index(method)],errors[:,idx],floor[:,None])
        comparisons[method] = assess(np.column_stack((delta.mean(1),delta)),("four",*ROLES))
    cue = {}
    for label in ("natural","cold","jump"):
        for part in PORTIONS:
            y,energy,err = artists(records,label,part,methods)
            if part=="whole" and (not np.array_equal(y,src) or not np.array_equal(energy,mix)):
                raise ValueError("Different material after cueing")
            f = np.maximum(RULE["absolute_floor"],energy*RULE["relative_floor"])
            raw = gain(err[:,0],err[:,idx],f[:,None])
            cue[label+"_"+part] = assess(raw.mean(1,keepdims=True),("four",))["four"]
    controlled = {}
    for kind in KINDS[1:]:
        target,power,err = artists(records,kind,"whole",methods)
        which = ROLES.index(kind.split("_")[0])
        if kind.endswith("solo"):
            if np.any(np.delete(target,which,axis=1)):
                raise ValueError("Wrong solo target")
        elif np.any(target[:,which]):
            raise ValueError("Mute contains the removed reference")
        pooled = []
        for j in (0,idx):
            # For each stratum measure the named source and all other outputs together.
            rows = []
            for m in sub:
                named = err[m,j,which].sum()
                rest = np.delete(err[m,j],which,axis=1).sum()
                rows.append([named,rest])
            pooled.append(np.array(rows))
        f = np.maximum(1.e-12,1.e-8*np.array([power[m].sum() for m in sub]))
        delta = gain(pooled[0],pooled[1],f[:,None]).mean(0)
        controlled[kind] = dict(named=float(delta[0]),remaining=float(delta[1]))
    main,match = (comparisons[k]["four"] for k in ("release","local"))
    architecture = family.specification(arm)
    tests = dict(compute=architecture["added_dense_macs_per_hop"]<=13252672*RULE["maximum_dense_fraction"]
                 and architecture["lookahead_added_samples"]<=RULE["max_extra_analysis_samples"],
                 coverage=main["n"]>=RULE["minimum_artists"] and min(main["strata"])>=RULE["minimum_artist_group"],
                 gain=main["mean"]>=RULE["minimum_release_db"] and main["low"]>0.,
                 communication=match["mean"]>=RULE["minimum_control_db"] and match["low"]>0.,
                 fraction=main["wins"]/main["n"]>=RULE["minimum_fraction"],
                 stems=min(comparisons["release"][r]["mean"] for r in ROLES)>=-RULE["maximum_mean_stem_loss"],
                 cues=min(x["mean"] for x in cue.values())>=RULE["minimum_cue_db"],
                 isolated_and_muted=min(x for r in controlled.values() for x in r.values())>=RULE["minimum_controlled_db"])
    return dict(comparisons=comparisons,entry=cue,controls=controlled,eligible=int(eligible.sum()),
                excluded=int((~eligible).sum()),checks=tests,passes=all(tests.values()))


def report(groups):
    if tuple(groups)!=tuple(N) or len({x["artist"] for g in groups.values() for x in g})!=sum(N.values()):
        raise ValueError("Need both complete artist-disjoint development groups")
    results = {k:{panel:group(records,panel,k) for panel,records in groups.items()} for k in link.ARMS}
    qualifies = {k:all(v["passes"] for v in d.values()) for k,d in results.items()}
    if qualifies["local"]:
        raise ArithmeticError("An identical control cannot beat itself")
    return dict(scores=results,screen=qualifies["current"],secondary=qualifies["previous"],
                deployment_qualified=False)

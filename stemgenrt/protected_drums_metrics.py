"""Artist-level comparisons and allocation of the residual Other change.

The eight subset interventions preserve the emitted specialist predictions
exactly and reconstruct Other from the same physical samples. Their Other
scores determine the six ordered marginal contributions without another fit.
"""
from itertools import permutations
import numpy as np

from . import protected_drums_data as data
from . import protected_drums as branch
from . import specialist_exchange_metrics as base

ROLES = base.ROLES
SUBSETS = ("release","drums","bass","drums_bass","vocals","drums_vocals","bass_vocals","current")
METHODS = (*SUBSETS,"local","joint","taper","local_safe","drums_safe","all_safe")
PRIMARY = "drums_safe"
INTERVALS = (128,2048,65536)
RULE = base.RULE|dict(primary=PRIMARY,matched="local_safe",secondary="all_safe",subsets=list(SUBSETS),
        methods=list(METHODS),minimum_pairs=10,minimum_pair_group=2,cut_phase=63,minimum_fade_db=.10,
        minimum_cut_db=0.,transition_pairs=[20,32,26,28],transfer_commercial_weight="equal_artist",
        output_constraints_db=[branch.DESIGN_DB,branch.CHECK_DB,branch.AUDIT_DB],
        full_message_diagnostic=True,no_new_updates=True,retrospective_intervals=list(INTERVALS))
INDEX = {k:i for i,k in enumerate(METHODS)}


def marginal(other):
    """Average each specialist's marginal impact on Other over all six insertion orders."""
    if other.ndim!=2 or other.shape[1]!=8 or not np.isfinite(other).all():
        raise ValueError("All eight subset outcomes are required")
    result = np.zeros((len(other),3),np.float64)
    for order in permutations(range(3)):
        old = 0
        for j in order:
            new = old|(1<<j)
            result[:,j] += (other[:,new]-other[:,old])/6.
            old = new
    if not np.allclose(result.sum(1),other[:,7]-other[:,0],atol=1.e-10,rtol=1.e-10):
        raise ArithmeticError("Contributions did not reconstruct the gain")
    return result


def weights(panel,rows,eligible):
    """Repeat the original paired bootstrap, treating the additional commercial pool as one group."""
    if panel not in data.PANELS or len(rows)!=len(eligible):
        raise ValueError("Wrong population")
    roots = data.ROOTS[panel]
    ids = np.asarray([r["root"] for r in rows])
    if not set(ids)<=set(roots):
        raise ValueError("Unknown collection")
    blocks = ([np.flatnonzero(eligible)] if panel=="transfer_commercial" else
              [np.flatnonzero((ids==s)&eligible) for s in roots])
    counts = [len(t) for t in blocks]
    if not min(counts):
        raise ValueError("No eligible artists in one group")
    rng = np.random.default_rng(base.SEED)
    draws = []
    for n in counts:
        samples = rng.integers(0,n,size=(base.REPEATS,n))
        linear = np.arange(base.REPEATS)[:,None]*n+samples
        draws.append(np.bincount(linear.ravel(),minlength=base.REPEATS*n).reshape(-1,n)/(n*len(blocks)))
    return blocks,np.concatenate(draws,axis=1)


def summary(values,selection):
    blocks,weight = selection
    data = [values[ids] for ids in blocks]
    x = np.concatenate(data)
    center = np.stack([v.mean(0) for v in data]).mean(0)
    lo,hi = np.quantile(weight@x,[.025,.975],axis=0)
    return [dict(mean=float(m),low=float(a),high=float(b),wins=int((t>0).sum()),losses=int((t<0).sum()),
                 median=float(np.median(t)),worst=float(t.min()),n=len(t),strata=[len(r) for r in blocks])
            for m,a,b,t in zip(center,lo,hi,x.T,strict=True)]


def pooled(rows,name,portion,methods=METHODS):
    if not rows or any(len(r["cuts"])!=2 for r in rows):
        raise ValueError("Expected two measured passages per unit")
    cells = [[c[name][portion] for c in r["cuts"]] for r in rows]
    ref = np.asarray([[v["target"] for v in pair] for pair in cells],np.float64)
    dry = np.asarray([[v["mix"] for v in pair] for pair in cells],np.float64)
    errors = np.asarray([[[v["error"][k] for k in methods] for v in pair] for pair in cells],np.float64)
    n = len(rows)
    if (ref.shape!=(n,2,4) or dry.shape!=(n,2) or errors.shape!=(n,2,len(methods),4)
            or any((x<0).any() or not np.isfinite(x).all() for x in (ref,dry,errors))):
        raise ValueError("Invalid measured energies")
    sums = ref.sum(1),dry.sum(1),errors.sum(1)
    if not all(np.isfinite(t).all() for t in sums):
        raise ValueError("Overflowed pooled energies")
    return sums


def output_changes(dry,errors):
    floor = np.maximum(1.e-12,1.e-8*dry)[:,None,None]
    return base.gain(errors[:,0:1],errors,floor)


def present(target,dry):
    return (target>np.maximum(1.e-12,1.e-5*dry[:,None])).all(1)


def controlled(panel,rows,methods=METHODS):
    results = {k:{} for k in methods}
    blocks,_ = weights(panel,rows,np.ones(len(rows),bool))
    for name in base.KINDS[1:]:
        y,x,errors = pooled(rows,name,"whole",methods)
        j = ROLES.index(name.split("_")[0])
        if (name.endswith("solo") and np.delete(y,j,axis=1).any()) or (name.endswith("absent") and y[:,j].any()):
            raise ValueError("Improper source intervention")
        delta = []
        for block in blocks:
            err = errors[block].sum(0)
            sums = np.column_stack((err[:,j],np.delete(err,j,axis=1).sum(1)))
            floor = np.maximum(1.e-12,1.e-8*x[block].sum())
            delta.append(base.gain(sums[0],sums,floor))
        changes = np.mean(np.stack(delta),axis=0)
        for k,(named,rest) in zip(methods,changes,strict=True):
            results[k][name] = dict(named=float(named),remaining=float(rest))
    return results


def passage(panel,rows,views,selection=None,methods=METHODS):
    result = {arm:{} for arm in methods}
    for v in views:
        ref,x,err = pooled(rows,v,"whole",methods)
        use = selection if selection is not None else weights(panel,rows,present(ref,x))
        for side in ("whole","first"):
            _,mix,error = (ref,x,err) if side=="whole" else pooled(rows,v,"first",methods)
            scores = summary(output_changes(mix,error).mean(2),use)
            for arm,stat in zip(methods,scores,strict=True):
                result[arm][v+"_"+side] = stat
    return result


def panel_comparisons(panel,rows,pairs,methods,matched):
    """Pool and compare any registered set of streaming outputs on these panels."""
    if (methods[0]!="release" or len(set(methods))!=len(methods) or matched not in methods[1:]):
        raise ValueError("Unmatched arms")
    position = methods.index(matched)
    if (len(rows)!=data.SIZES[panel] or len(pairs)!=len(rows)//2
            or any(sum(r["root"]==key for r in rows)!=n for key,n in data.ROOTS[panel].items())):
        raise ValueError("Unexpected panel size")
    if (len({i for r in pairs for i in r["artists"]})!=2*len(pairs)
            or any(len(r["artists"])!=2 or any(i<0 or i>=len(rows) or rows[i]["root"]!=r["root"]
                   for i in r["artists"]) for r in pairs)):
        raise ValueError("Invalid artist pairing")
    ref,x,err = pooled(rows,"natural","whole",methods)
    for cue in ("cold","jump"):
        observed,mix,_ = pooled(rows,cue,"whole",methods)
        if not np.array_equal(ref,observed) or not np.array_equal(x,mix):
            raise ValueError("Material changed when cueing")
    chosen = weights(panel,rows,present(ref,x))
    gain = output_changes(x,err)
    prefix = gain.mean(2)
    stems = summary(gain.reshape(len(gain),-1),chosen)
    overall = summary(prefix,chosen)
    control = summary(prefix-prefix[:,position:position+1],chosen)
    cues = passage(panel,rows,("natural","cold","jump"),chosen,methods)
    transitions = passage(panel,pairs,data.masks.MODES,methods=methods)
    sources = controlled(panel,rows,methods)
    scores = {}
    for i,arm in enumerate(methods):
        by_source = dict(zip(ROLES,stems[4*i:4*i+4],strict=True))
        scores[arm] = dict(four=overall[i],relative_to_local=control[i],stems=by_source,
                           cues=cues[arm],transitions=transitions[arm],controls=sources[arm])
    return scores,gain,chosen


def decision(trial,spec):
    """Apply the same prespecified tests to a candidate against its own matched control."""
    t,u = trial["four"],trial["relative_to_local"]
    deck = trial["transitions"]
    gates = dict(gain=t["mean"]>=.2 and t["low"]>0.,communication=u["mean"]>=.05 and u["low"]>0.,
        consistency=t["wins"]*3>=t["n"]*2,coverage=t["n"]>=20 and min(t["strata"])>=4,
        stems=min(z["mean"] for z in trial["stems"].values())>=0.,
        cues=min(z["mean"] for z in trial["cues"].values())>=-.02,
        isolated_and_muted=min(z for e in trial["controls"].values() for z in e.values())>=-.10,
        pair_coverage=all(z["n"]>=10 and min(z["strata"])>=2 for z in deck.values()),
        fades=deck["fade_whole"]["mean"]>=.10,cuts=deck["cut_whole"]["mean"]>=0.,
        starts=min(deck[k+"_first"]["mean"] for k in data.masks.MODES)>=-.02,
        compute=spec["added_dense_macs_per_hop"]<=13252672*.06 and spec["lookahead_added_samples"]==0)
    return gates


def panel_score(panel,rows,pairs):
    scores,gain,chosen = panel_comparisons(panel,rows,pairs,METHODS,"local_safe")
    gates = decision(scores[PRIMARY],branch.specification())
    split = summary(marginal(gain[:,:8,3]),chosen)
    for arm in scores.values():
        arm["relative_to_safe_local"] = arm.pop("relative_to_local")
    return dict(scores=scores,marginal_other=dict(zip(ROLES[:3],split,strict=True)),gates=gates,
                passes=all(gates.values()))


def instrumental(rows,methods=METHODS):
    """Retain the eight instrumental recordings even when the Vocal reference is silent."""
    examples = [c["natural"] for r in rows if r["root"]=="instrumental" for c in r["cuts"]]
    if len(examples)!=16:
        raise ValueError("Incomplete instrumental controls")
    mix = sum(v["whole"]["mix"] for v in examples)
    reference = sum(v["whole"]["target"][2] for v in examples)
    power = {arm:sum(v["vocal_energy"][arm] for v in examples) for arm in methods}
    error = {arm:sum(v["whole"]["error"][arm][2] for v in examples) for arm in methods}
    if (not mix>0. or any(not np.isfinite(x) or x<0. for x in (mix,reference,*power.values(),*error.values()))):
        raise ValueError("Invalid instrumental energies")
    eps = max(1.e-12,mix*1.e-8)
    level = lambda value:float(10.*np.log10((value+eps)/(mix+eps)))
    return dict(recordings=8,reference_db=level(reference),
                vocals_db={k:level(v) for k,v in power.items()},
                vocal_error_gain_db={k:level(error["release"])-level(v) for k,v in error.items()})


def report(groups,pairs):
    if (tuple(groups)!=data.PANELS or tuple(pairs)!=data.PANELS
            or len({data.base.key(r["artist"]) for rows in groups.values() for r in rows})!=sum(data.SIZES.values())):
        raise ValueError("Inconsistent artist groups")
    panels = {k:panel_score(k,groups[k],pairs[k]) for k in data.PANELS}
    return dict(panels=panels,instrumental=instrumental(groups["transfer_commercial"]),
                screen=all(x["passes"] for x in panels.values()),
                commercial=all(panels[k]["passes"] for k in ("commercial","transfer_commercial")),
                deployment_qualified=False)

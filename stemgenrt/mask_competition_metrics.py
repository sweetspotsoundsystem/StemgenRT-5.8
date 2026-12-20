"""Hold each pair of distinct artists together for both deck transitions and every resample."""
import numpy as np

from . import mask_competition as model, mask_competition_data as data
from . import specialist_exchange_metrics as base

METHODS = ("release",*model.ARMS)
RULE = base.RULE|dict(primary="joint",secondary="open",minimum_fade_db=.10,minimum_cut_db=0.,
        cut_phase=data.CUT_PHASE,transition_pairs={"studio":20,"commercial":32},
        minimum_pairs=10,minimum_pair_group=2,transitions=list(data.MODES),
        guard_open_matched=False)


def deck_panel(rows,panel):
    """Each recording appears in one pair. Evaluate two directions on disjoint excerpts."""
    labels = np.asarray([x["root"] for x in rows])
    strata = [labels==k for k in base.STRATA[panel]]
    if (len(rows)!=RULE["transition_pairs"][panel]
            or [int(s.sum())*2 for s in strata]!=list(base.COUNTS[panel])
            or sorted(i for r in rows for i in r["artists"])!=list(range(base.N[panel]))
            or any(len(r["artists"])!=2 or len(r["cuts"])!=2 for r in rows)):
        raise ValueError("Expected disjoint complete artist pairs in two strata")
    table = {arm:{} for arm in model.ARMS}
    for mode in data.MODES:
        populations = []
        for part in ("whole","first"):
            cuts = [[cut[mode][part] for cut in row["cuts"]] for row in rows]
            src,mix,errors = base.sum_cuts(cuts,METHODS)
            if part=="whole":
                active = (src>np.maximum(1.e-12,mix[:,None]*RULE["minimum_active_power_ratio"])).all(1)
                populations = [s&active for s in strata]
                weights = base.sample_weights([int(x.sum()) for x in populations])
            gain = base.gain(errors[:,0:1],errors[:,1:],
                    np.maximum(RULE["absolute_floor"],mix*RULE["relative_floor"])[:,None,None])
            changes = gain.mean(-1)
            points = base.paired([changes[mask] for mask in populations],weights)
            for name,v in zip(model.ARMS,points,strict=True):
                table[name][mode+"_"+part] = v
    return table


def report(groups,transitions):
    if (tuple(groups)!=tuple(base.N) or tuple(transitions)!=tuple(groups)
            or len({r["artist"] for rows in groups.values() for r in rows})!=sum(base.N.values())):
        raise ValueError("Changed artist panels")
    scores = {arm:{} for arm in model.ARMS}
    for panel,artists in groups.items():
        paired = transitions[panel]
        if any(artists[i]["root"]!=r["root"] for r in paired for i in r["artists"]):
            raise ValueError("A pair crossed strata")
        summary = deck_panel(paired,panel)
        for arm,cases in summary.items():
            one = base.group(artists,panel,arm,family=model)
            extra = dict(pair_coverage=all(v["n"]>=RULE["minimum_pairs"] and min(v["strata"])>=RULE["minimum_pair_group"]
                                            for v in cases.values()),
                         fade=cases["fade_whole"]["mean"]>=RULE["minimum_fade_db"],
                         cut=cases["cut_whole"]["mean"]>=RULE["minimum_cut_db"],
                         transition_starts=min(cases[k+"_first"]["mean"] for k in data.MODES)>=RULE["minimum_cue_db"])
            one["transitions"] = cases
            one["checks"].update(extra)
            one["passes"] = all(one["checks"].values())
            scores[arm][panel] = one
    return dict(scores=scores,screen=all(x["passes"] for x in scores["joint"].values()),
                secondary=all(x["passes"] for x in scores["open"].values()),deployment_qualified=False)

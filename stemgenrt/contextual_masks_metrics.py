"""Contextual mask comparisons on the original and expanded streaming panels."""
import numpy as np

from . import contextual_masks as model
from . import mask_competition_metrics as prior
from . import protected_drums_metrics as common
from . import protected_drums_data as data

METHODS = ("release",*model.ARMS)
RULE = prior.RULE|dict(transition_pairs=dict(zip(data.PANELS,(20,32,26,28),strict=True)),
          transfer_commercial_weight="equal_artist",methods=list(METHODS),
          matched_control="same stereo frame gates and private projections, no neighboring codes",
          reference_method="joint masks in the frozen four-panel evaluation",
          drum_level_split_db=6.,split_for_description_only=True)


def panel_score(panel,rows,pairs):
    scores,_,_ = common.panel_comparisons(panel,rows,pairs,METHODS,"local")
    grades = {k:common.decision(scores[k],model.specification(k)) for k in model.ARMS}
    passed = {k:all(r.values()) for k,r in grades.items()}
    if passed["local"]:
        raise ArithmeticError("A model cannot beat itself")
    return dict(scores=scores,gates=grades,passes=passed)


def report(groups,pairs):
    if (tuple(groups)!=data.PANELS or tuple(pairs)!=data.PANELS
            or len({data.base.key(r["artist"]) for rows in groups.values() for r in rows})!=sum(data.SIZES.values())):
        raise ValueError("Inconsistent artist groups")
    panels = {k:panel_score(k,groups[k],pairs[k]) for k in data.PANELS}
    return dict(panels=panels,instrumental=common.instrumental(groups["transfer_commercial"],METHODS),
                screen=all(x["passes"]["joint"] for x in panels.values()),
                commercial=all(panels[k]["passes"]["joint"] for k in data.PANELS[1::2]),
                secondary=all(x["passes"]["open"] for x in panels.values()),
                deployment_qualified=False)


def previous_masks(panel,rows,prior_rows):
    """Descriptive comparison with the earlier joint mask model on these same artists."""
    if len(rows)!=data.SIZES[panel] or len(rows)!=len(prior_rows):
        raise ValueError("Missing paired artists")
    for current,prior_row in zip(rows,prior_rows,strict=True):
        if (any(current[k]!=prior_row[k] for k in ("artist","root","offsets","panel","index"))
                or current["panel"]!=panel):
            raise ValueError("Unmatched source or time")
        for a,b in zip(current["cuts"],prior_row["cuts"],strict=True):
            c,p = a["natural"],b["natural"]
            if (c["input"]!=p["input"] or c["aligned"]!=p["aligned"]
                    or c["outputs"]["release"]!=p["outputs"]["release"]):
                raise ValueError("Inputs, targets or reference waveforms changed")
    methods = ("release","joint")
    targets,dry,now = common.pooled(rows,"natural","whole",methods)
    expected,x,before = common.pooled(prior_rows,"natural","whole",methods)
    if not all(np.allclose(a,b,atol=1.e-12,rtol=1.e-10)
               for a,b in ((targets,expected),(dry,x),(now[:,0],before[:,0]))):
        raise ArithmeticError("Incompatible earlier energy reductions")
    selected = common.weights(panel,rows,common.present(targets,dry))
    change = common.output_changes(dry,np.stack((before[:,1],now[:,1]),1))[:,1]
    four,*separate = common.summary(np.column_stack((change.mean(1),change)),selected)
    return dict(four=four,stems=dict(zip(common.ROLES,separate,strict=True)))

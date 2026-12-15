"""Matched filter comparisons on the original and expanded streaming panels."""
import numpy as np

from . import multiscale_remix as model
from . import mask_competition_metrics as prior
from . import protected_drums_metrics as common
from . import protected_drums_data as data

METHODS = ("release",*model.ARMS)
RULE = prior.RULE|dict(transition_pairs=dict(zip(data.PANELS,(20,32,26,28),strict=True)),
          transfer_commercial_weight="equal_artist",methods=list(METHODS),
          matched_control="same frequency features and waveform transform, no hidden peer messages",
          secondary="pooled",multiscale_control="pooled",drum_level_split_db=6.,split_for_description_only=True)


def panel_score(panel,rows,pairs):
    scores,changes,selection = common.panel_comparisons(panel,rows,pairs,METHODS,"local")
    grades = {k:common.decision(scores[k],model.specification(k)) for k in model.ARMS}
    passed = {k:all(r.values()) for k,r in grades.items()}
    if passed["local"]:
        raise ArithmeticError("A model cannot beat itself")
    a,b = METHODS.index("joint"),METHODS.index("pooled")
    # Estimate the effect of local source relationships within each transform.
    delta = changes[:,a]-changes[:,b]
    four,*roles = common.summary(np.column_stack((delta.mean(1),delta)),selection)
    multiscale = dict(four=four,stems=dict(zip(common.ROLES,roles,strict=True)))
    return dict(scores=scores,gates=grades,passes=passed,multiscale=multiscale)


def report(groups,pairs):
    if (tuple(groups)!=data.PANELS or tuple(pairs)!=data.PANELS
            or len({data.base.key(r["artist"]) for rows in groups.values() for r in rows})!=sum(data.SIZES.values())):
        raise ValueError("Inconsistent artist groups")
    panels = {k:panel_score(k,groups[k],pairs[k]) for k in data.PANELS}
    return dict(panels=panels,instrumental=common.instrumental(groups["transfer_commercial"],METHODS),
                screen=all(x["passes"]["joint"] for x in panels.values()),
                commercial=all(panels[k]["passes"]["joint"] for k in data.PANELS[1::2]),
                secondary=all(x["passes"]["pooled"] for x in panels.values()),
                deployment_qualified=False)

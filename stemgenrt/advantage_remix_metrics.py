"""Compare restoration of rejected corrections for a file deck on four artist panels."""
import numpy as np

from . import advantage_remix as model
from . import mask_competition_metrics as prior
from . import protected_drums_metrics as common
from . import protected_drums_data as data

METHODS = ("release",*model.ARMS)
MOVE_ORDER = ("D+V","B+V","D+B+V","D-B+V")
RULE = prior.RULE|dict(transition_pairs=dict(zip(data.PANELS,(20,32,26,28),strict=True)),
          transfer_commercial_weight="equal_artist",methods=list(METHODS),
          matched_control="centered model with both original limits and no relaxation",
          constant_fader_check=list(MOVE_ORDER),constant_fader_check_for_description_only=True,
          graph_alignment=model.DELAY+model.H,live_input=False,requires_completed_stems=True,
          max_extra_analysis_samples=model.DELAY,max_group_one_required_samples=4096,
          secondary="blend",decision_control="blend",drum_level_split_db=6.,split_for_description_only=True,
          moving_error_products=dict(views=["natural","fade","cut"],groups=8,samples=8192,
               order=["D2","B2","V2","DB","DV","BV","D+B+V","D-B+V"],exploratory=True,
               limited_levels=[0.,.5,1.],max_changed_faders=2,max_step=.5,
               large_excess=.01,
               weight="equal_artist",ordinary_comparator="local",extra_comparison="blend"),
          decision_audit=["permitted","full","learned_dry","learned_silence","half_dry","half_silence"],
          proposal_order=["strict","half","full","learned","best","active","predicted_sum","best_sum"],
          exploratory=dict(minimum_commercial_delta_db=.20,nonnegative_studio_delta=True,
               maximum_artist_count_over_one_percent=5,require_all_physical_controls=True,
               fixed_fader_range=[0.,1.],strict_bound="local",growth_above_roundoff_db=.0051),
          secondary_rhythm_error="half the total stereo energy of the difference of the two errors")


def file_decision(scores,spec):
    """Keep the audio tests and separately constrain file prefetch. Live input stays excluded."""
    if spec.get("live_input") is not False or not spec["file_playback"]:
        raise ValueError("Use a file preparation model")
    gates = common.decision(scores,spec)
    gates["compute"] = (spec["added_dense_macs_per_hop"]<=13252672*RULE["maximum_dense_fraction"]
                        and spec["lookahead_added_samples"]<=RULE["max_extra_analysis_samples"]
                        and spec["group_one_required_samples"]<=RULE["max_group_one_required_samples"])
    return gates


def panel_score(panel,rows,pairs):
    scores,changes,selection = common.panel_comparisons(panel,rows,pairs,METHODS,"local")
    grades = {k:file_decision(scores[k],model.specification(k)) for k in model.ARMS}
    passed = {k:all(r.values()) for k,r in grades.items()}
    if passed["local"]:
        raise ArithmeticError("A model cannot beat itself")
    a,b = METHODS.index("joint"),METHODS.index("blend")
    # Compare with restoring half the permitted movement on every block.
    delta = changes[:,a]-changes[:,b]
    four,*roles = common.summary(np.column_stack((delta.mean(1),delta)),selection)
    decision = dict(four=four,stems=dict(zip(common.ROLES,roles,strict=True)))
    return dict(scores=scores,gates=grades,passes=passed,decision=decision)


def report(groups,pairs):
    if (tuple(groups)!=data.PANELS or tuple(pairs)!=data.PANELS
            or len({data.base.key(r["artist"]) for rows in groups.values() for r in rows})!=sum(data.SIZES.values())):
        raise ValueError("Inconsistent artist groups")
    panels = {k:panel_score(k,groups[k],pairs[k]) for k in data.PANELS}
    return dict(panels=panels,instrumental=common.instrumental(groups["transfer_commercial"],METHODS),
                screen=all(x["passes"]["joint"] for x in panels.values()),
                commercial=all(panels[k]["passes"]["joint"] for k in data.PANELS[1::2]),
                secondary=all(x["passes"]["blend"] for x in panels.values()),
                deployment_qualified=False)

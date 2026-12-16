"""Compare final waveform constraints for a file deck on four artist panels."""
import numpy as np

from . import guarded_remix as model
from . import mask_competition_metrics as prior
from . import protected_drums_metrics as common
from . import protected_drums_data as data

METHODS = ("release",*model.ARMS)
MOVE_ORDER = ("D+V","B+V","D+B+V","D-B+V")
RULE = prior.RULE|dict(transition_pairs=dict(zip(data.PANELS,(20,32,26,28),strict=True)),
          transfer_commercial_weight="equal_artist",methods=list(METHODS),
          matched_control="same pair of foreground limits with seven trailing frames",
          constant_fader_check=list(MOVE_ORDER),constant_fader_check_for_description_only=True,
          graph_alignment=model.DELAY+model.H,live_input=False,requires_completed_stems=True,
          max_extra_analysis_samples=model.DELAY,max_group_one_required_samples=4096,
          secondary="solo",distance_control="solo",drum_level_split_db=6.,split_for_description_only=True,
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
    a,b = METHODS.index("joint"),METHODS.index("solo")
    # Compare against centered weights inferred with the distance to the input as the only limit.
    delta = changes[:,a]-changes[:,b]
    four,*roles = common.summary(np.column_stack((delta.mean(1),delta)),selection)
    silence = dict(four=four,stems=dict(zip(common.ROLES,roles,strict=True)))
    return dict(scores=scores,gates=grades,passes=passed,silence=silence)


def report(groups,pairs):
    if (tuple(groups)!=data.PANELS or tuple(pairs)!=data.PANELS
            or len({data.base.key(r["artist"]) for rows in groups.values() for r in rows})!=sum(data.SIZES.values())):
        raise ValueError("Inconsistent artist groups")
    panels = {k:panel_score(k,groups[k],pairs[k]) for k in data.PANELS}
    return dict(panels=panels,instrumental=common.instrumental(groups["transfer_commercial"],METHODS),
                screen=all(x["passes"]["joint"] for x in panels.values()),
                commercial=all(panels[k]["passes"]["joint"] for k in data.PANELS[1::2]),
                secondary=all(x["passes"]["solo"] for x in panels.values()),
                deployment_qualified=False)

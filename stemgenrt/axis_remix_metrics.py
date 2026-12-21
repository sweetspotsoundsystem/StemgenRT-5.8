"""Check tied and independent stereo transfers on the four matched file panels."""
import numpy as np

from . import axis_remix as model
from . import mask_competition_metrics as prior
from . import protected_drums_metrics as common
from . import protected_drums_data as data

METHODS = ("release",*model.ARMS)
MOVE_ORDER = ("D+V","B+V","D+B+V","D-B+V")
RULE = prior.RULE|dict(transition_pairs=dict(zip(data.PANELS,(20,32,26,28),strict=True)),
          transfer_commercial_weight="equal_artist",methods=list(METHODS),
          matched_control="centered stereo-linked transfer with both original limits",
          constant_fader_check=list(MOVE_ORDER),constant_fader_check_for_description_only=True,
          graph_alignment=model.DELAY+model.H,live_input=False,requires_completed_stems=True,
          max_extra_analysis_samples=model.DELAY,max_group_one_required_samples=4096,
          secondary="split",cue_control="split",drum_level_split_db=6.,split_for_description_only=True,
          moving_error_products=dict(views=["natural","fade","cut"],groups=8,samples=8192,
               order=["D2","B2","V2","DB","DV","BV","D+B+V","D-B+V"],exploratory=True,
               limited_levels=[0.,.5,1.],max_changed_faders=2,max_step=.5,
               large_excess=.01,
               weight="equal_artist",ordinary_comparator="local",extra_comparison="split"),
          ceiling_audit=["joint","split","both","joint_only","split_only"],
          axis_audit=dict(views=["natural","fade","cut"],order=["mono","difference"],
                          normalization="half squared sum and half squared difference",
                          columns=["D","B","V","O","D+B","D+V","B+V"],exploratory=True,
                          maximum_mean_mono_loss_db=0.,reference="local"),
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
    a,b = METHODS.index("joint"),METHODS.index("split")
    # Isolate the additional cross-source evidence on the difference axis.
    delta = changes[:,a]-changes[:,b]
    four,*roles = common.summary(np.column_stack((delta.mean(1),delta)),selection)
    coherence = dict(four=four,stems=dict(zip(common.ROLES,roles,strict=True)))
    return dict(scores=scores,gates=grades,passes=passed,coherence=coherence)


def report(groups,pairs):
    if (tuple(groups)!=data.PANELS or tuple(pairs)!=data.PANELS
            or len({data.base.key(r["artist"]) for rows in groups.values() for r in rows})!=sum(data.SIZES.values())):
        raise ValueError("Inconsistent artist groups")
    panels = {k:panel_score(k,groups[k],pairs[k]) for k in data.PANELS}
    return dict(panels=panels,instrumental=common.instrumental(groups["transfer_commercial"],METHODS),
                screen=all(x["passes"]["joint"] for x in panels.values()),
                commercial=all(panels[k]["passes"]["joint"] for k in data.PANELS[1::2]),
                secondary=all(x["passes"]["split"] for x in panels.values()),
                deployment_qualified=False)


def checked_axes(record):
    """Check both projections against measured stereo energies before pooling."""
    whole,entry = record["whole"],record["axis_energy"]
    if tuple(entry["errors"])!=METHODS:
        raise ValueError("Incomplete mono comparison")
    reference = np.asarray(entry["reference"],np.float64)
    errors = np.asarray([entry["errors"][k] for k in METHODS],np.float64)
    if (reference.shape!=(2,5) or errors.shape!=(4,2,7)
            or any((x<0.).any() or not np.isfinite(x).all() for x in (reference,errors))):
        raise ValueError("Invalid axis energy")
    stereo = [[*whole["error"][k],2.*record["rhythm_energy"][k][1],
               *record["mixed_energy"][k][:2]] for k in METHODS]
    if (not np.allclose(reference.sum(0),[whole["mix"],*whole["target"]],rtol=2.e-9,atol=1.e-12)
            or not np.allclose(errors.sum(1),stereo,rtol=2.e-9,atol=1.e-12)):
        raise ValueError("Axis measurements do not recover the stereo totals")
    # Check that arbitrary faders cannot imply a negative error energy.
    d,b,v,_,db,dv,bv = np.moveaxis(errors,-1,0)
    db,dv,bv = .5*(db-d-b),.5*(dv-d-v),.5*(bv-b-v)
    products = np.stack((d,db,dv,db,b,bv,dv,bv,v),-1).reshape(4,2,3,3)
    if (np.linalg.eigvalsh(products)[...,0]<-2.e-9*(d+b+v)-1.e-12).any():
        raise ValueError("Inconsistent mono error products")
    return errors[...,:4]


def axis_scores(panel,rows,view):
    """Keep the stereo population and energy floor even for near-mono songs."""
    target,dry,_ = common.pooled(rows,view,"whole",METHODS)
    chosen = common.weights(panel,rows,common.present(target,dry))
    error = np.asarray([[checked_axes(c[view]) for c in row["cuts"]] for row in rows]).sum(1)
    result = {}
    for j,name in enumerate(RULE["axis_audit"]["order"]):
        changes = common.output_changes(dry,error[:,:,j])
        tab = {}
        for label,candidate,baseline in (("joint","joint","release"),("local","local","release"),
                                         ("split","split","release"),("increment","joint","local"),
                                         ("cues","joint","split")):
            delta = changes[:,METHODS.index(candidate)]-changes[:,METHODS.index(baseline)]
            four,*stems = common.summary(np.column_stack((delta.mean(1),delta)),chosen)
            tab[label] = dict(four=four,stems=dict(zip(common.ROLES,stems,strict=True)))
        result[name] = tab
    return result


def axis_report(groups,pairs):
    if tuple(groups)!=data.PANELS or tuple(pairs)!=data.PANELS:
        raise ValueError("Incomplete axis panels")
    panels = {}
    for k in data.PANELS:
        if len(groups[k])!=data.SIZES[k] or len(pairs[k])!=data.SIZES[k]//2:
            raise ValueError("Unexpected axis sample count")
        panels[k] = {view:axis_scores(k,groups[k] if view=="natural" else pairs[k],view)
                     for view in RULE["axis_audit"]["views"]}
    no_drop = all(p["natural"]["mono"]["increment"]["four"]["mean"]>=0.
                  for p in panels.values())
    return dict(panels=panels,nonnegative_mono=no_drop)

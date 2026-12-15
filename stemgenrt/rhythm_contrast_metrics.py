"""Drums and Bass balance on the original and expanded streaming panels."""
import numpy as np

from .contextual_masks_metrics import previous_masks
from . import rhythm_contrast as model
from .fader_masks_metrics import fader_matrix, fader_range
from . import mask_competition_metrics as prior
from . import protected_drums_metrics as common
from . import protected_drums_data as data

METHODS = ("release",*model.ARMS)
RULE = prior.RULE|dict(transition_pairs=dict(zip(data.PANELS,(20,32,26,28),strict=True)),
          transfer_commercial_weight="equal_artist",methods=list(METHODS),
          matched_control="same loss and harmonic cues, no messages in the transfer head",
          secondary="shuffle",harmonic_control="upper partials moved by four short bins within each group of eight",
          transfer=dict(baseline="joint adaptive filters",minimum_percent=5.,required_lower_bound=0.,
                        natural_nonnegative=["drums","bass"],pair_nonnegative=["fade","cut"],
                        same_vocal_output=True,seconds=65536/44100.),
          mixer_diagnostic=dict(groups=["DB","DV","BV","DBV"],arm="joint",across="all_static_faders",
                                aggregation="energy_by_unit_then_mean_in_group",exploratory=True),
          reference_method="joint masks in the frozen four-panel evaluation",
          drum_level_split_db=6.,split_for_description_only=True)


def panel_score(panel,rows,pairs):
    scores,changes,selection = common.panel_comparisons(panel,rows,pairs,METHODS,"local")
    grades = {k:common.decision(scores[k],model.specification(k)) for k in model.ARMS}
    passed = {k:all(r.values()) for k,r in grades.items()}
    if passed["local"]:
        raise ArithmeticError("A model cannot beat itself")
    a,b = METHODS.index("joint"),METHODS.index("shuffle")
    # The two joint arms differ in the frequency correspondence of the upper partials.
    delta = changes[:,a]-changes[:,b]
    four,*roles = common.summary(np.column_stack((delta.mean(1),delta)),selection)
    robustness = dict(four=four,stems=dict(zip(common.ROLES,roles,strict=True)))
    return dict(scores=scores,gates=grades,passes=passed,robustness=robustness)


def report(groups,pairs):
    if (tuple(groups)!=data.PANELS or tuple(pairs)!=data.PANELS
            or len({data.base.key(r["artist"]) for rows in groups.values() for r in rows})!=sum(data.SIZES.values())):
        raise ValueError("Inconsistent artist groups")
    panels = {k:panel_score(k,groups[k],pairs[k]) for k in data.PANELS}
    return dict(panels=panels,instrumental=common.instrumental(groups["transfer_commercial"],METHODS),
                screen=all(x["passes"]["joint"] for x in panels.values()),
                commercial=all(panels[k]["passes"]["joint"] for k in data.PANELS[1::2]),
                secondary=all(x["passes"]["shuffle"] for x in panels.values()),
                deployment_qualified=False)

def mixer_report(groups,pairs):
    """A development diagnostic on measured errors. No ridge or example filtering."""
    output = {}
    for label in data.PANELS:
        panel = {}
        for view in ("natural","fade","cut"):
            units = (groups if view=="natural" else pairs)[label]
            if not units or any(len(row["cuts"])!=2 for row in units):
                raise ValueError("Incomplete pair of excerpts")
            for span in ("whole","first"):
                levels = {}
                for row in units:
                    name = "all" if label=="transfer_commercial" else row["root"]
                    cuts = [cut[view] for cut in row["cuts"]]
                    dry = sum(c[span]["mix"] for c in cuts)
                    if not np.isfinite(dry) or dry<=0.:
                        raise ValueError("A pair has no finite dry power")
                    block = np.stack([sum(fader_matrix(c[span]["error"][k],c["fader"][span][k])
                                          for c in cuts)/dry for k in METHODS])
                    levels.setdefault(name,[]).append(block)
                if len(levels)!=(1 if label=="transfer_commercial" else 2):
                    raise ValueError("Incomplete studio or commercial groups")
                g = np.mean([np.mean(x,axis=0) for x in levels.values()],axis=0)
                panel[view+"_"+span] = dict(units=len(units),
                    versus_release={k:fader_range(g[0],g[i]) for i,k in enumerate(METHODS) if i},
                    joint_vs_shuffle=fader_range(g[METHODS.index("shuffle")],g[METHODS.index("joint")]))
        output[label] = panel
    return output


def contrast_rows(panel,rows,view):
    """Paired relative changes in contrast, Drums, Bass and their sum against the frozen filter."""
    if view not in ("natural","fade","cut") or not rows:
        raise ValueError("Unregistered comparison or empty panel")
    records=[]
    for item in rows:
        if len(item["cuts"])!=2:
            raise ValueError("Both directions must be present")
        cuts=[r[view] for r in item["cuts"]]
        dry=sum(r["whole"]["mix"] for r in cuts)
        if not np.isfinite(dry) or dry<=0.:
            raise ValueError("The pair has no dry energy")
        a=np.array([[r["rhythm"][key] for key in ("filters",*model.ARMS)] for r in cuts],np.float64)
        if (a.shape!=(2,4,4) or np.any(a<0.) or not np.isfinite(a).all()
                or not np.allclose(a[:,:,0]+.5*a[:,:,3],a[:,:,1]+a[:,:,2],atol=1.e-12,rtol=2.e-10)):
            raise ValueError("Invalid contrast energy decomposition")
        records.append(a.sum(0)/dry)
    values=np.stack(records)
    blocks,draws=common.weights(panel,rows,np.ones(len(rows),dtype=bool))
    x=np.concatenate([values[idx] for idx in blocks])
    center=np.mean([values[idx].mean(0) for idx in blocks],axis=0)
    replicates=(draws@x.reshape(len(rows),-1)).reshape(len(draws),4,4)
    series=np.concatenate((center[None],replicates))
    if (series[:,0]<=0).any() or not np.isfinite(series).all():
        raise ArithmeticError("Missing frozen reference energy")
    ratio=100.*(1.-series[:,1:]/series[:,:1])
    lo,hi=np.quantile(ratio[1:],[.025,.975],axis=0)
    wins=(x[:,1:]<x[:,:1]).sum(0)
    return {name:{key:dict(mean=float(ratio[0,i,j]),low=float(lo[i,j]),high=float(hi[i,j]),
                     n=len(rows),wins=int(wins[i,j])) for j,key in enumerate(("contrast","drums","bass","rhythm"))}
            for i,name in enumerate(model.ARMS)}


def transfer_report(groups,pairs):
    """A separate incremental test. Passing it cannot override the release checks."""
    output={}
    for panel in data.PANELS:
        scores={v:contrast_rows(panel,(groups if v=="natural" else pairs)[panel],v) for v in ("natural","fade","cut")}
        checks={}
        for arm in model.ARMS:
            ordinary=scores["natural"][arm]
            axis=ordinary["contrast"]
            checks[arm]=dict(gain=axis["mean"]>=RULE["transfer"]["minimum_percent"] and axis["low"]>0.,
                    stems=min(ordinary[k]["mean"] for k in ("drums","bass"))>=0.,
                    transitions=min(scores[k][arm]["contrast"]["mean"] for k in ("fade","cut"))>=0.)
        output[panel]=dict(scores=scores,gates=checks,passes={k:all(v.values()) for k,v in checks.items()})
    return dict(panels=output,screen=all(v["passes"]["joint"] for v in output.values()))

"""Grouped fader comparisons on the original and expanded streaming panels."""
import numpy as np

from .contextual_masks_metrics import previous_masks
from . import fader_masks as model
from . import mask_competition_metrics as prior
from . import protected_drums_metrics as common
from . import protected_drums_data as data

METHODS = ("release",*model.ARMS)
RULE = prior.RULE|dict(transition_pairs=dict(zip(data.PANELS,(20,32,26,28),strict=True)),
          transfer_commercial_weight="equal_artist",methods=list(METHODS),
          matched_control="same fader loss and activity gates, no neighboring codes",
          secondary="trace",risk_control="the same joint masks with a first power mean",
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
    a,b = METHODS.index("joint"),METHODS.index("trace")
    # The two joint arms differ only in the power mean used during training.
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
                secondary=all(x["passes"]["trace"] for x in panels.values()),
                deployment_qualified=False)

def fader_matrix(single,sums):
    """Recover all cross products of the three physical errors from seven direct energies."""
    energy = np.array([*single[:3],*sums],dtype=np.float64)
    if energy.shape!=(7,) or not np.isfinite(energy).all() or energy.min()<0.:
        raise ValueError("Invalid fader energy")
    g = np.diag(energy[:3])
    for i,(a,b) in enumerate(((0,1),(0,2),(1,2))):
        g[a,b] = g[b,a] = (energy[3+i]-energy[a]-energy[b])/2
    tolerance = 2.e-9*float(np.trace(g))+1.e-11
    if abs(g.sum()-energy[6])>tolerance or np.linalg.eigvalsh(g)[0]<-tolerance:
        raise ValueError("Inconsistent sum or indefinite error matrix")
    return g


def fader_range(reference,trial):
    """Exact panel limits of the percent reduction for all unequal constant fader levels."""
    if any(m.shape!=(3,3) or not np.isfinite(m).all() or not np.array_equal(m,m.T)
           or np.linalg.eigvalsh(m)[0]<=1.e-10*np.trace(m) for m in (reference,trial)):
        raise ValueError("An aggregate matrix is singular or ill-conditioned")
    a = np.linalg.cholesky(reference)
    b = np.linalg.solve(a,trial)
    u = np.linalg.solve(a,b.T)
    eigen = np.linalg.eigvalsh(.5*(u+u.T))
    return [float(100.*(1.-z)) for z in (eigen[-1],eigen[0])]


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
                    joint_vs_trace=fader_range(g[METHODS.index("trace")],g[METHODS.index("joint")]))
        output[label] = panel
    return output

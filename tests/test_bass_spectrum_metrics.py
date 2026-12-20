"""Control identity, algebraic protections and decision criteria. No model fitting."""
import json
import pytest

from stemgenrt import bass_spectrum_metrics as m
from stemgenrt import bass_spectrum_evaluation as run


def record(kind, dx=.15, by=.2):
    labels = [12.]*4
    if kind.endswith("_solo"):
        labels = [24. if k + "_solo" == kind else 0. for k in m.ROLES]
    if kind.endswith("_absent"):
        labels[m.ROLES.index(kind[:-7])] = 0.
    dry, est = dx < .5, by < .5
    flags = dict(dry=dry,estimate=est,both=dry and est,strong=dry and est,flat_dry=dry)
    error = {k:[1.,3.,1.,1.] for k in m.SYSTEMS}
    for k, flag in flags.items():
        if flag:
            error[k][1] = (.75 if k == "flat_dry" else .2 if k == "strong" else .78)
    high = dict.fromkeys(m.SYSTEMS,.1) if kind == "natural" else {}
    return dict(kind=kind, input_sha256="31"*32, bypass=True, exact_residual=True, input=24.,
                target=labels,error=error,flags=flags,dry_low=dx,bass_low=by,high=high)


@pytest.mark.parametrize("kind", m.KINDS)
@pytest.mark.parametrize("dx,by", [(.51,.51),(.5,.49),(.2,.7),(.49,.49)])
def test_controls_and_input_identity(kind,dx,by):
    r = record(kind, dx, by)
    m.validate(kind,r)
    old = dict(input_sha256="31"*32, mix_energy=24., target_energy=r["target"],
               errors={"five":r["error"]["unchanged"]}, details={"five":[.1]}, exact_residual=True,
               vocal_bypass=True)
    run.original.check_baseline(kind,r,old)
    with pytest.raises(ArithmeticError):
        run.original.check_baseline(kind, r, old | {"mix_energy":22.})


@pytest.mark.parametrize("field", ["bass_low","dry_low","flag","error","high","stems","role","untouched"])
@pytest.mark.parametrize("kind", m.KINDS)
def test_detect_changed_application(kind, field):
    r = record(kind)
    if field in ("bass_low","dry_low"):
        r[field] = float("nan")
    if field == "flag":
        r["flags"]["strong"] = False
    if field == "error":
        r["error"]["both"][1] = .1
    if field == "high":
        r["high"]["both"] = float("inf")
    if field == "stems":
        r["error"]["estimate"][0] = 1.05
    if field == "role":
        r["kind"] = "unknown"
    if field == "untouched":
        r = record(kind,.6,.75)
        r["error"]["strong"][3] = 1.01
    with pytest.raises(ValueError):
        m.validate(kind, r)


@pytest.mark.parametrize("kind", ["drums_solo","vocals_solo","other_solo","bass_absent"])
def test_flat_gain_checks_silent_reference_exactly(kind):
    r = record(kind)
    r["error"]["flat_dry"][1] += 1.e-6
    with pytest.raises(ValueError, match="Flat-gain"):
        m.validate(kind, r)


def test_history_and_error_bound_protect_real_bass():
    cut = {k:record(k) for k in m.KINDS}
    b = cut["bass_solo"] = record("bass_solo", .98, .95)
    x = cut["natural"] = record("natural", .2, .95)
    x["target"][1] = b["input"]
    x["error"]["flat_dry"][1] = 9.
    x["error"]["dry"][1] = 9.
    for tag in ("unchanged","estimate","both","strong"):
        x["error"][tag][1] = .2
    groups = {"synthetic":[[cut,cut]]}
    counts, methods = m.condition_totals(groups)
    assert counts["proved_exclusions"] == counts["known_cost"] == 2
    assert methods["both"]["mix_flags"] == 0 and methods["dry"]["known_costs"] == 2
    x["flags"]["estimate"] = True
    with pytest.raises(ValueError, match="error bound"):
        m.condition_totals(groups)
    x["flags"]["estimate"] = False
    x["error"]["flat_dry"][1] = .19
    with pytest.raises(ValueError, match="norm bound"):
        m.condition_totals(groups)


@pytest.mark.parametrize("name,field,value", [
    ("other_solo/bass","pooled",.499),("other_solo/bass","wins",0),
    ("natural/other","mean",-.021),("natural/bass","worst",-.501),
    ("natural/high","pooled",-.101),("other_absent/other","worst",-1.1e-9),
    ("drums_solo/other","worst",-1.1e-9),("vocals_absent/bass","mean",-.051),
    ("bass_solo/bass","n",24)])
def test_each_safety_boundary(name,field,value):
    test = {name:dict(n=25, wins=1, mean=0., worst=0., pooled=.5)}
    assert not m.failure_list(test)
    test[name][field] = value
    assert m.failure_list(test)


@pytest.mark.parametrize("name,bad", [("optimizer_updates",1),("analytic_fits",1),("fit_device","cuda"),
                    ("score_device","cpu"),("seed",123),("schema","v0"),("expected",{}),("objective",{})])
def test_reject_study_changes_before_model_loading(name, bad, tmp_path):
    plan = dict(schema=m.SCHEMA, objective=m.RULE, expected=m.EXPECTED, seed=m.SEED,
                score_device="cuda", fit_device=None, optimizer_updates=0, analytic_fits=0)
    plan[name] = bad
    path = tmp_path/"case.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        run.validate(plan, path, run.sha(path))

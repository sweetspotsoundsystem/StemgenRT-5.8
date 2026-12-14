"""Synthetic errors and artist counts test the statistics without a model or a recording."""
import numpy as np
import pytest

from stemgenrt import protected_drums_metrics as m
from stemgenrt import protected_drums_data as d


def cases(name,*,instrumental=False,winner=True):
    target = [1.]*4
    if "_" in name:
        kind,action = name.split("_")
        idx = m.ROLES.index(kind)
        target = [float((j==idx)==(action=="solo")) for j in range(4)]
    elif instrumental:
        target[2]=0.
    errors = {}
    for i,k in enumerate(m.METHODS):
        if i<8:
            flags = [(i>>j)&1 for j in range(3)]
            changes = [*(.5*v for v in flags),.25*sum(flags)]
        elif k==m.PRIMARY and winner:
            changes = [1.,0.,0.,1.]
        else:
            changes = [0.]*4
        errors[k] = [.1*10.**(-a/10.) for a in changes]
    side = dict(target=target,mix=4.,error=errors)
    return dict(whole=side,first=side,vocal_energy={k:v[2] for k,v in errors.items()})


def group(panel):
    return [dict(artist=f"{panel}-{root}-{i}",root=root)
            for root,n in d.ROOTS[panel].items() for i in range(n)]


def material(win=True):
    held = {panel:group(panel) for panel in d.PANELS}
    assigned = d.assign(held)
    for rows in held.values():
        for row in rows:
            view = {k:cases(k,instrumental=row["root"]=="instrumental",winner=win) for k in m.base.VIEWS}
            row.update(cuts=[view,view])
    for pairs in assigned.values():
        for row in pairs:
            view = {k:cases(k,instrumental=row["root"]=="instrumental",winner=win) for k in d.masks.MODES}
            row.update(cuts=[view,view])
    return held,assigned


@pytest.fixture(autouse=True)
def short_bootstrap(monkeypatch):
    monkeypatch.setattr(m.base,"REPEATS",32)


@pytest.mark.parametrize("row",[[0.]*8,[0.]*7+[3.],[-1.,1.,1.,1.,1.,1.,1.,5.]])
def test_symmetric_attribution(row):
    assert m.marginal(np.array([row]))[0]==pytest.approx([(row[7]-row[0])/3]*3)


@pytest.mark.parametrize("j",[0,1,2])
@pytest.mark.parametrize("amount",[-3.,.25,4.])
def test_dummy_source_gets_zero(j,amount):
    raw = np.array([[amount if i&(1<<j) else 0. for i in range(8)]])
    assert m.marginal(raw)[0]==pytest.approx(np.eye(3)[j]*amount)


@pytest.mark.parametrize("x",[np.ones(3),np.ones((12,7)),np.full((1,8),np.nan),np.full((3,8),np.inf)])
def test_complete_subset_outcomes_only(x):
    with pytest.raises(ValueError):
        m.marginal(x)


@pytest.mark.parametrize("panel",d.PANELS)
def test_block_weights_and_resampling(panel):
    rows = group(panel)
    n = len(rows)
    selected = np.ones(n,bool)
    blocks,w = m.weights(panel,rows,selected)
    np.testing.assert_allclose(w.sum(1),np.ones(len(w)))
    assert len(blocks)==(1 if panel=="transfer_commercial" else 2)
    values = np.zeros((n,2))
    values[:len(blocks[0]),0] = 3.
    values[:,1] = np.arange(n)
    a,b = m.summary(values,(blocks,w))
    assert a["mean"]==pytest.approx(3./len(blocks))
    assert a["low"]==pytest.approx(a["high"])
    assert b["mean"]==pytest.approx(np.mean([values[ids,1].mean() for ids in blocks]))
    assert b["losses"]==0 and b["wins"]==n-1 and b["n"]==n
    with pytest.raises(ValueError):
        m.weights(panel,rows,~selected)


@pytest.mark.parametrize("win",[False,True])
def test_complete_protocol_and_silent_vocals(win):
    a,b = material(win)
    summary = m.report(a,b)
    assert summary["screen"] is win and summary["commercial"] is win
    assert summary["deployment_qualified"] is False
    extra = summary["panels"]["transfer_commercial"]
    assert extra["scores"][m.PRIMARY]["four"]["n"]==48
    assert extra["scores"][m.PRIMARY]["transitions"]["cut_whole"]["n"]==24
    assert all(z["mean"]==pytest.approx(.25,abs=2.e-6) for z in extra["marginal_other"].values())
    assert summary["instrumental"]["reference_db"]==pytest.approx(-80.)
    assert summary["instrumental"]["vocal_error_gain_db"][m.PRIMARY]==0.


@pytest.mark.parametrize("group_name,view,portion,gate",[
        ("studio","drums_solo","whole","isolated_and_muted"),
        ("studio","other_absent","whole","isolated_and_muted"),
        ("studio","jump","first","cues"),("studio","cold","whole","cues"),
        ("duos","fade","whole","fades"),("duos","cut","whole","cuts"),
        ("duos","cut","first","starts"),("duos","fade","first","starts")])
def test_one_failed_safety_rule_blocks_promotion(group_name,view,portion,gate):
    a,b = material()
    for r in (a if group_name=="studio" else b)["studio"]:
        for c in r["cuts"]:
            meas = c[view][portion]
            c[view][portion] = meas|dict(error=meas["error"]|{m.PRIMARY:[10.]*4})
    result = m.panel_score("studio",a["studio"],b["studio"])
    assert not result["gates"][gate] and not result["passes"]


@pytest.mark.parametrize("fault",["missing","overlap","foreign","quiet","invalid","control","cuts"])
def test_reject_unusable_panel(fault):
    a,b = material()
    rows,pairs = a["studio"],b["studio"]
    if fault=="missing":
        rows.pop()
    elif fault=="overlap":
        pairs[1]["artists"][0]=pairs[0]["artists"][0]
    elif fault=="foreign":
        pairs[0]["root"]="unknown"
    elif fault=="quiet":
        for row in rows:
            row["cuts"][0]["natural"]["whole"]["target"][1]=0.
    elif fault=="invalid":
        rows[0]["cuts"][0]["natural"]["whole"]["error"]["release"][0]=-1.
    elif fault=="control":
        rows[0]["cuts"][0]["drums_solo"]["whole"]["target"][1]=1.
    else:
        pairs[0]["cuts"].pop()
    with pytest.raises(ValueError):
        m.panel_score("studio",rows,pairs)

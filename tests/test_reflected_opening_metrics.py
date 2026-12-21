"""The opening comparison distinguishes mean benefit, worst-case harm and control costs."""
import copy
import math

import pytest

from stemgenrt import reflected_opening_metrics as m


def interval(kind, when):
    a,b=m.lead.INTERVALS[when]
    ref=[1.,2.,3.,4.]
    if kind!="natural":
        role,mode=kind.split("_")
        i=m.ROLES.index(role)
        if mode=="solo":
            ref=[10. if j==i else 0. for j in range(4)]
        else:
            ref[i]=0.
    return dict(mix_energy=10.,target_energy=ref,frames=b-a,
                errors={name:[2. if name=="mirror" else 4.]*4 for name in m.warm.SYSTEMS})


def artist(when="onset"):
    return [{k:interval(k,when) for k in m.KINDS} for _ in range(2)]


def schedule():
    roots=["commercial_training"]*64+["moisesdb_train"]*28+["musdb18hq_train"]*48
    return [dict(root=r,artist=f"artist-{i//2}",id=str(i),frames=200000,offset=0) for i,r in enumerate(roots)]


def uniform():
    return {a+"_vs_"+b:{t:{k:dict(n=30,mean=1.,wins=22,worst=0.,best=2.,ci95=[.3,1.7]) for k in m.METRICS}
                          for t in m.lead.INTERVALS} for a,b in m.PAIRS}


@pytest.mark.parametrize("a,b",m.PAIRS)
@pytest.mark.parametrize("when",m.lead.INTERVALS)
def test_match_effects(a,b,when):
    rows=artist(when)
    values=m.artist(rows,a,b)
    assert len(values)==len(set(m.METRICS))==24 and set(values)==set(m.METRICS)
    for k,v in values.items():
        assert v==pytest.approx(10*math.log10(2) if a=="mirror" else 0.,abs=1.e-6)


@pytest.mark.parametrize("role",m.ROLES)
def test_appropriate_channel_separate_from_spill(role):
    rows=artist()
    i=m.ROLES.index(role)
    for row in rows:
        row[role+"_solo"]["errors"]["mirror"][i]=8.
    gains=m.artist(rows,"mirror","restart")
    assert gains[role+"_solo"]==pytest.approx(-10*math.log10(2),abs=1.e-6)
    assert gains[role+"_spill"]==pytest.approx(10*math.log10(2),abs=1.e-6)
    assert gains[role+"_joint"]==pytest.approx(10*math.log10(16/14),abs=1.e-6)


def test_per_artist_pooling_and_no_inactive_averages():
    rows=artist()
    rows[0]["bass_solo"]["errors"]["mirror"][1]=0.
    rows[1]["bass_solo"]["errors"]["mirror"][1]=20.
    assert m.artist(rows,"mirror","restart")["bass_solo"]==pytest.approx(10*math.log10(8/20),abs=1.e-6)
    for row in rows:
        row["natural"]["target_energy"][1]=0.
        row["drums_solo"].update(mix_energy=0.,target_energy=[0.]*4)
    s=m.artist(rows,"mirror","restart")
    assert s["bass"] is None and s["four_stems"] is None
    assert all(s["drums_"+k] is None for k in ["solo","joint","spill"])
    assert s["bass_absent"]>0.


@pytest.mark.parametrize("when",m.lead.INTERVALS)
@pytest.mark.parametrize("kind",m.KINDS)
def test_reject_wrong_targets_lengths_or_errors(kind,when):
    row=interval(kind,when)
    m.validate(row,kind,when)
    for field,val in [("frames",0),("mix_energy",-1.),("target_energy",[0.,0.,0.]),("errors",{})]:
        with pytest.raises(ValueError):
            m.validate(row|{field:val},kind,when)
    if kind!="natural":
        with pytest.raises(ValueError):
            m.validate(row|dict(target_energy=[5.]*4),kind,when)
    row["errors"]["mirror"][2]=math.nan
    with pytest.raises(ValueError):
        m.validate(row,kind,when)


@pytest.mark.parametrize("metric",m.METRICS)
def test_all_mean_protections(metric):
    table=uniform()
    assert m.criteria(table)["passed"]
    table["mirror_vs_restart"]["middle"][metric]["mean"]=-.030001
    assert not m.criteria(table)["checks"]["mean_preservation"]
    assert not m.criteria(table)["passed"]


@pytest.mark.parametrize("metric",m.GUARDS)
@pytest.mark.parametrize("when",m.lead.INTERVALS)
def test_each_worst_case(metric,when):
    table=uniform()
    table["mirror_vs_restart"][when][metric]["worst"]=-.5
    assert m.criteria(table)["passed"]
    table["mirror_vs_restart"][when][metric]["worst"]=-.500001
    limits=m.criteria(table)
    assert limits["checks"]["opening"] and not limits["checks"]["worst_preservation"]
    assert not limits["passed"]


@pytest.mark.parametrize("key,value,check",[
    ("n",19,"complete"),("mean",.4999,"opening"),("ci95",[0.,2.],"opening"),("wins",17,"opening")])
def test_fresh_primary(key,value,check):
    table=uniform()
    base=table["mirror_vs_restart"]["onset"]["four_stems"]
    base.update(wins=18,mean=.5,ci95=[1.e-12,1.])
    assert m.criteria(table)["passed"]
    base[key]=value
    assert not m.criteria(table)["checks"][check]


@pytest.mark.parametrize("metric",["bass_solo","bass_spill"])
def test_bass_accuracy_and_spill_required(metric):
    table=uniform()
    table["mirror_vs_restart"]["onset"][metric]["mean"]=.49
    result=m.criteria(table)
    assert not result["passed"] and not result["checks"]["bass"]


@pytest.mark.parametrize("reference",["loop","reverse","short_reverse"])
def test_secondary_is_separate(reference):
    table=uniform()
    table["mirror_vs_"+reference]["onset"]["four_stems"]["mean"]=.0999
    result=m.criteria(table)
    assert result["passed"] and not result["reflection_advantage"]
    table["mirror_vs_silence"]["later"]["bass_solo"]["mean"]=-.011
    result=m.criteria(table)
    assert result["checks"]["opening"] and not result["original_checks"]["true_bass"] and not result["passed"]


def test_synthetic_matching_and_summary():
    clips=schedule()
    score={k:dict(exact_residual=True,same_suffix=True,intervals={t:interval(k,t) for t in m.lead.INTERVALS}) for k in m.KINDS}
    results=m.summarize(clips,[score]*140)
    assert set(results)=={"commercial","studio"}
    for panel,n in [("commercial",32),("studio",38)]:
        result=results[panel]
        assert result["passed"] and result["reflection_advantage"]
        for name,sections in result["comparisons"].items():
            for t,details in sections.items():
                for metric,x in details.items():
                    assert x["n"]==n
                    if (name,t,metric) in [("mirror_vs_restart","onset","four_stems"),("mirror_vs_silence","later","other_to_bass")]:
                        assert x["ci95"][0]>0.
                    else:
                        assert x["ci95"] is None
    bad=copy.deepcopy(score)
    bad["bass_solo"]["same_suffix"]=False
    with pytest.raises(ValueError):
        m.summarize(clips,[bad]+[score]*139)
    with pytest.raises(ValueError):
        m.summarize(clips,[score]*139)
    with pytest.raises(ValueError):
        m.summarize(clips[:-1]+[clips[0]],[score]*140)

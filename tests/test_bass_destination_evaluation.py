"""Verify earlier controls remain exact and labels stay out of the decision."""
from copy import deepcopy

import pytest

from stemgenrt import bass_destination as rule
from stemgenrt import bass_destination_metrics as metric


def example(kind):
    target=[5.,1.,7.,3.]
    if kind.endswith("_solo"):
        target=[100. if name+"_solo"==kind else 0. for name in metric.ROLES]
    if kind.endswith("_absent"):
        target[metric.ROLES.index(kind[:-7])]=0.
    state=dict(input=100.,bass=25.,drums=2.,vocals=3.,other=10.,residual=12.,
               other_to_input=90.,residual_to_input=85.,dry_low=.33,bass_low=.31,
               joint_drums=.4,joint_vocals=.4,joint_sha256="a"*64,repeat_sha256="a"*64)
    previous=metric.prior
    original=[2.,25.,3.,90. if kind=="other_solo" else 10.]
    old=dict(kind=kind, target=target, input=100., dry_low=.33, bass_low=.31, exact_residual=True,
             input_sha256="0"*64, bypass=True, flags=dict.fromkeys(previous.rule.ARMS,True),error={},high={})
    for name in previous.SYSTEMS:
        values=original[:]
        if name!="unchanged":
            values[1]=1.8 if name=="strong" else 6.25
            values[3]=85. if kind=="other_solo" else 12.
        old["error"][name]=values
        if kind=="natural":
            old["high"][name]=3. if name!="unchanged" else 7.
    current=deepcopy(old)
    current.update(measurements=state,flags=rule.decide(state),error={},high={})
    for name in metric.SYSTEMS:
        archived="strong" if current["flags"].get(name) else "unchanged"
        current["error"][name]=old["error"][archived][:]
        if kind=="natural":current["high"][name]=old["high"][archived]
    return current,old


@pytest.mark.parametrize("kind",metric.KINDS)
def test_matched_signals(kind):
    current,old=example(kind)
    metric.validate(kind,current,old)
    assert current["flags"]==dict(strong=True,large=True,both_distances=False,same=False,joint_only=True,joint=True)


@pytest.mark.parametrize("kind",metric.KINDS)
@pytest.mark.parametrize("field",["bypass","exact_residual","input","input_sha256","target","dry_low","bass_low"])
def test_changed_control(kind,field):
    curr,old=example(kind)
    curr[field]=None
    with pytest.raises(ValueError):
        metric.validate(kind,curr,old)


@pytest.mark.parametrize("kind",metric.KINDS)
@pytest.mark.parametrize("arm",rule.ARMS)
def test_decision_cannot_be_reversed(kind,arm):
    curr,old=example(kind)
    curr["flags"][arm]=not curr["flags"][arm]
    with pytest.raises(ValueError):
        metric.validate(kind,curr,old)


@pytest.mark.parametrize("name",metric.SYSTEMS)
@pytest.mark.parametrize("idx",range(5))
def test_no_substitution(name,idx):
    curr,old=example("natural")
    if idx==4:
        curr["high"][name]+=1
    else:
        curr["error"][name][idx]+=1.
    with pytest.raises(ValueError):
        metric.validate("natural",curr,old)


@pytest.mark.parametrize("field", ["drums","bass","vocals","other_to_input","residual_to_input"])
def test_mismatched_destination(field):
    curr,old=example("other_solo")
    curr["measurements"][field]-=.25
    with pytest.raises(ValueError):
        metric.validate("other_solo",curr,old)


@pytest.mark.parametrize("field",["residual","other","input","dry_low","bass_low"])
def test_mismatched_energy(field):
    curr,old=example("vocals_solo")
    curr["measurements"][field]-=.01
    with pytest.raises(ValueError):
        metric.validate("vocals_solo",curr,old)


def test_incomplete_coverage():
    with pytest.raises(ValueError):
        metric.summarize({"studio":[]})
    with pytest.raises(ValueError):
        metric.summarize({k:[[]]*n for k,n in metric.PANELS.items()})

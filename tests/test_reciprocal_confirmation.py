import pytest
import torch

from stemgenrt import reciprocal_confirmation as test_views


def test_fold_preserves_center_and_cancels_side_without_changing_length():
    center=torch.linspace(-.25,.8,191)
    side=torch.sin(torch.arange(191,dtype=torch.float32))
    recording=torch.stack((center+side,center-side))
    assert test_views.channels(recording,"stereo") is recording
    actual=test_views.channels(recording,"mono")
    torch.testing.assert_close(actual,center.expand_as(actual))
    torch.testing.assert_close(actual[0],actual[1],rtol=0,atol=0)
    with pytest.raises(ValueError):
        test_views.channels(recording,"left")


def test_drum_decision_requires_each_corpus_and_each_guard():
    tab={k:{"mean":.12,"ci975":[.01,.2],"by_corpus":{"a":.3,"b":.01}} for k in
         ("drums","bass","four_stems","other","solo","absent","drum_solo","drum_absent")}
    assert all(test_views.confirm_drums(tab).values())
    tab["drums"]["by_corpus"]["a"]=-.001
    tab["drum_absent"]["mean"]=-.1001
    rules=test_views.confirm_drums(tab)
    assert not rules["both_corpora"] and not rules["drum_absent"]


def test_teacher_only_batched_guards_preserve_shared_closure(monkeypatch):
    shared={"second_pass":.01,"parent":.02}
    def measured(*args):
        return [{"errors":{"second_pass":[1.],"parent":[2.]},"closure":shared} for _ in range(4)]
    monkeypatch.setattr(test_views.previous,"measure",measured)
    rows=test_views.measure(None,None,None,0,.5,{},"cpu")
    assert shared=={"second_pass":.01,"parent":.02}
    assert all(row["closure"]=={"teacher":.01,"parent":.02} for row in rows)
    assert all(row["errors"]=={"teacher":[1.],"parent":[2.]} for row in rows)

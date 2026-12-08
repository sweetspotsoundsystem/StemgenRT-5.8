from collections import Counter

import torch

from stemgenrt import accompaniment_invariant_vocals as remix, continued_accompaniment_vocals as study


def test_new_background_exposures_are_balanced_disjoint_and_repeatable():
    clips=[dict(id=root+str(i//8),name=str(i),artist=root+str(i%14),root=root,offset=128*i,guard="vocal_solo")
           for root in ("a","b") for i in range(240)]
    rows=study.repeat_pairs(clips,912)
    assert rows==study.repeat_pairs(clips,912)
    assert len(rows)==1024
    identity=lambda v:(v["id"],v["offset"])
    counts=Counter(identity(v) for v in rows)
    assert set(counts.values())=={2,3} and sum(c==3 for c in counts.values())==64
    assert len({(identity(v),identity(v["partner"])) for v in rows})==1024
    assert Counter((v["root"],v["guard"]) for v in rows)=={(r,g):256 for r in ("a","b") for g in ("vocal_solo","vocal_absent")}
    assert all(v["root"]==v["partner"]["root"] and v["artist"]!=v["partner"]["artist"] for v in rows)


def test_natural_control_repeats_the_real_mixture_and_full_other_reference_exactly():
    g=torch.Generator().manual_seed(88)
    make=lambda:{k:torch.randn(2,260,generator=g) for k in ("mixture","other","vocals")}
    a,b=make(),make()
    w,t,o,scale,_=remix.views(a,b,"vocal_solo",128,natural=True)
    assert scale.item()==1 and torch.equal(w[0],w[1]) and torch.equal(o[0],o[1]) and torch.equal(t[0],t[1])
    w,t,_,_,_=remix.views(a,b,"vocal_solo",128)
    assert not torch.equal(w[0],w[1]) and torch.equal(t[0],t[1])

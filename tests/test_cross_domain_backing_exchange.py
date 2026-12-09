from collections import Counter

import pytest
import torch

from stemgenrt import cross_domain_backing_exchange as study


def test_crossed_assignments_preserve_backing_exposures_and_interventions():
    rows=[]
    for i in range(16):
        root="commercial_training" if i%2 else "studio"
        def clip(j):
            return dict(id=str(j), artist="performer"+str(j), root=root, offset=j*128)
        singer=clip(i)|dict(partner=clip(i+32),guard=("vocal_solo","vocal_absent")[i//2%2])
        rows.append(singer|dict(commercial=singer if i%2 else None))
    crossed=study.exchanges(rows,17)
    assert crossed==study.exchanges(rows,17)
    assert crossed!=study.exchanges(rows,91)
    before,after=Counter(),Counter()
    for i,row in enumerate(rows):
        singer=study.active(row)
        pair=crossed[study.key(singer)]
        mate=study.active(rows[pair["mate_index"]])
        assert crossed[study.key(mate)]["mate_index"]==i and singer["guard"]==mate["guard"]
        assert singer["root"]!=mate["root"] and pair["backing"]==mate["partner"]
        before[singer["partner"]["id"]]+=1
        after[pair["backing"]["id"]]+=1
    assert before==after
    with pytest.raises(ValueError):
        study.exchanges(rows[:-1],17)


@pytest.mark.parametrize("guard",["vocal_solo","vocal_absent"])
def test_common_scale_retains_bit_identical_natural_guard_and_vocal_target(guard):
    rng=torch.Generator().manual_seed(46)
    def material():
        v=torch.randn(2,128,generator=rng)*.18
        b=torch.randn(2,128,generator=rng)*.15
        return dict(mixture=v+b,vocals=v,other=b*.5)
    singer,original,opposite=(material() for _ in range(3))
    opposite["mixture"][0,-2]=8.
    a,b,stats=study.matched_views(singer,original,opposite,guard,32)
    assert torch.equal(a[0][[0,2]],b[0][[0,2]]) and torch.equal(a[1],b[1])
    assert torch.equal(a[2][[0,2]],b[2][[0,2]]) and not torch.equal(a[0][1],b[0][1])
    assert stats["common_output_scale"]==stats["cross_output_scale"]<stats["within_output_scale"]
    assert max(a[0].abs().amax(),b[0].abs().amax())<=.950001

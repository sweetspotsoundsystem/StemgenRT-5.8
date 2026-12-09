import pytest
import torch

from stemgenrt import vocal_consensus_oracle as oracle


def test_each_window_stops_at_the_first_minimum_and_retains_disagreements():
    y=torch.zeros(2,16)
    z=torch.ones_like(y)
    z[:,12:]=0.
    v=torch.tensor([.25,2.,-.1,1.]).repeat_interleave(4).repeat(2,1)
    o=torch.tensor([.75,3.,.9,1.]).repeat_interleave(4).repeat(2,1)
    target,stats=oracle.consensus_windows(y,z,v,o,window=4)
    torch.testing.assert_close(stats["fraction"],torch.tensor([.25,1.,0.,0.],dtype=torch.float64))
    torch.testing.assert_close(target[0],stats["fraction"].repeat_interleave(4))
    for name,ref in (("vocals",v),("other",o)):
        err=(target-ref).unflatten(-1,(4,4)).square().sum((0,2))
        torch.testing.assert_close(err,stats[name+"_oracle"])
        assert torch.all(err<=stats[name+"_joint"])
    with pytest.raises(ValueError):
        oracle.consensus_windows(y,z,v,o,window=3)


def test_tiles_clear_overlaps_and_use_two_unique_excerpts_per_artist():
    rows=[{"id":"x","artist":"a","root":"studio","frames":1024},{"id":"y","artist":"b","root":"studio","frames":256}]
    used={"x":{(0,144),(200,256)},"y":{(0,128)}}
    panel, excluded=oracle.fresh_panel(rows,used,741,clip_length=128)
    assert len(panel)==2 and all(p["id"]=="x" and p["offset"]>=256 and p["offset"]%128==0 for p in panel)
    assert len({p["offset"] for p in panel})==2
    assert excluded==[{"root":"studio","artist":"b","available":1}]
    assert oracle.fresh_panel(list(reversed(rows)),used,741,clip_length=128)==(panel,excluded)


def test_coverage_uses_eligible_artists_and_counts_all_training_windows():
    def row(domain, artist, signal):
        keys={k:[1.]*16 for k in ("vocals_joint","other_joint","vocals_signal","other_signal")}
        keys["vocals_signal"]=[signal]*16
        keys.update({k:[.99]*16 for k in ("vocals_balanced","other_balanced","vocals_oracle","other_oracle")})
        keys["fraction"]=[.5]*16
        return dict(item={"root":domain,"artist":str(artist)},window_data=keys)
    cases=[row(domain,i,0. if i==20 else 1.) for domain in ("commercial_training","studio") for i in range(21) for _ in range(2)]
    artists,domains,criteria=oracle.summarize(cases)
    assert len(artists)==42
    assert all(v["eligible"]==20 and v["artists"]==21 and v["jointly_improved"]==20 and v["moved"]==21*32 for v in domains.values())
    assert all(all(v.values()) for v in criteria.values())
    with pytest.raises(ValueError):
        oracle.summarize(cases[:-1])

def test_only_context_can_reuse_earlier_audio_and_selected_clips_remain_disjoint():
    rows=[dict(id="y",artist="b",root="studio",frames=1024)]
    occupied={"y":{(0,256),(384,512),(640,768)}}
    clips,excluded=oracle.fresh_panel(rows,occupied,741,clip_length=256,context=128)
    assert not excluded and len(clips)==2
    a,b=[v["offset"] for v in clips]
    assert abs(a-b)>=256
    for start in (a,b):
        assert all(start+256<=lo or hi<=start+128 for lo,hi in occupied["y"])

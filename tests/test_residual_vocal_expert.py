from collections import Counter

import pytest
import torch

from stemgenrt import residual_vocal_expert as model
from stemgenrt.residual_expert_schedule import make_schedule


def test_physical_vocal_targets_and_null_after_a_known_fader_change():
    voice = torch.linspace(-.2,.3,1024).reshape(2,512)
    other = torch.sin(torch.arange(1024).reshape(2,512)*.02)*.15
    inst = torch.full_like(voice,.03)
    media = dict(mixture=voice+other+inst,vocals=voice,other=other)
    for guard in ("vocal_solo","vocal_absent"):
        waves,target,bg = model.views(media,.25,guard)
        torch.testing.assert_close(waves[1]-waves[0],target[1]-target[0])
        assert torch.equal(target[2],voice if guard=="vocal_solo" else torch.zeros_like(voice))
        fixed = torch.stack((inst,inst,torch.zeros_like(inst) if guard=="vocal_solo" else inst))
        original = target*.8+.01
        residual = waves-(fixed+original)
        extra = (target-original)/.5
        values = model.losses(waves,fixed,original,residual,target,bg,extra,.5)
        assert all(v<1e-9 for v in values)
        # A correction shared by the original and changed mixtures cancels in the fader difference.
        common = torch.ones_like(extra)*.17
        a = model.losses(waves,fixed,original,residual,target,bg,torch.zeros_like(extra),.5)
        b = model.losses(waves,fixed,original,residual,target,bg,common,.5)
        torch.testing.assert_close(a[2],b[2],rtol=1e-5,atol=1e-7)
        assert b[0]>a[0]
    with pytest.raises(ValueError,match="fader"):
        model.views(media,0.,"vocal_solo")


def test_native_schedule_is_balanced_and_excludes_held_sources_titles_and_artist_aliases():
    tracks=[]
    def track(root,artist,title,sha):
        name=artist+" - "+title
        return dict(track_id=root+":"+name,name=name,root_id=root,effective_frames=5000000,
                    vocal_active_seconds=list(range(5,90)),files={"mixture":{"sha256":sha}})
    for root in ("a","b"):
        for i in range(4):
            tracks.append(track(root,root+str(i),root+"song"+str(i),root+str(i)))
    tracks += [track("a","The Chérie","Unseen","z1"),track("a","Eligible","Held Title","z2"),
               track("b","Other Artist","Unique Name","held_sha")]
    held=[dict(artist="cherie",title="heldtitle",files={"mixture":{"sha256":"held_sha"}})]
    rows=make_schedule(tracks,held,478,32,88064,65536)
    assert rows==make_schedule(list(reversed(tracks)),held,478,32,88064,65536)
    assert len({(r["id"],r["offset"]) for r in rows})==32
    assert Counter(r["root"] for r in rows)=={"a":16,"b":16}
    assert len({(r["root"],r["vocal_gain"],r["guard"]) for r in rows})==16
    assert all(r["artist"] in {x+str(n) for x in ("a","b") for n in range(4)} for r in rows)
    assert all(r["offset"]%128==0 and r["offset"]+88064+65536<=5000000 for r in rows)


def test_only_the_additional_vocal_specialist_changes(monkeypatch):
    wave=torch.linspace(-.5,.6,900).reshape(1,2,-1)
    def base(peers,mix,device,gain):
        d,b,v=.1*mix,.24*mix,.18*mix
        return d,.2*mix,b,v,mix-((d+b)+v)
    monkeypatch.setattr(model.residual_vocal,"base_signals",base)
    seen=[]
    def voice(child,x,device):
        seen.append(child)
        return child*x
    monkeypatch.setattr(model.cascade,"stream",voice)
    for coefficient in (.2,.42):
        output=model.render({},coefficient,wave,"cpu",.53,.35)
        d,b,v,o=output.unbind(1)
        assert torch.equal(d,.1*wave) and torch.equal(b,.24*wave)
        before=wave-((d+b)+.18*wave)
        torch.testing.assert_close(v,.18*wave+.35*(coefficient*before))
        assert torch.equal(o,wave-((d+b)+v))
    assert seen==[.2,.42]

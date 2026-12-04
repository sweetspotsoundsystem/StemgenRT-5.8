from types import SimpleNamespace

import numpy as np
import soundfile as sf
import torch

from stemgenrt import fader_null as fader, fader_evaluation as ev, fader_training as train


def test_known_fader_move_uses_shared_gain_and_preserves_stereo():
    t=torch.arange(2400,dtype=torch.float32)
    bass=torch.stack((.4*torch.cos(t/13),-.6*torch.cos(t/13)))
    mix=torch.ones_like(bass)*.98
    waves,delta,common=fader.intervention(mix,bass,{"start":300,"end":2100})
    assert common<1 and torch.max(torch.abs(waves))<=.950001
    np.testing.assert_allclose(waves[1]-waves[0],delta,rtol=0,atol=1.2e-7)
    np.testing.assert_allclose(delta[:,600:1700],bass[:,600:1700]*common*(10**(.15)-1),rtol=2e-7,atol=1e-7)
    assert not delta[:,:301].any() and not delta[:,2099:].any()
    sham,zero,_=fader.intervention(mix,bass,{"start":300,"end":2100},db=0)
    assert torch.equal(sham[0],sham[1]) and not zero.any()


def test_note_requires_a_coincident_low_drum_attack():
    length=44100*4
    bass=np.zeros((2,length),np.float32);drums=np.zeros_like(bass)
    for start in (30000,55000,80000):
        t=np.arange(7000)/44100
        bass[:,start:start+7000]=.5*np.sin(2*np.pi*110*t)*np.exp(-12*t)
        drums[:,start:start+2200]=.5*np.cos(2*np.pi*65*t[:2200])*np.exp(-50*t[:2200])
    event=fader.find_event(bass,drums,0)
    assert event is not None and event["start"]<=event["drum_attack"]<event["end"]
    assert event==fader.find_event(-bass,-drums,0) and fader.find_event(bass,drums*0,0) is None


def test_null_scores_known_change_and_ordinary_supervision_independently():
    n=4096;mix=torch.zeros(2,n);bass=torch.ones_like(mix)*.1
    move={"start":1024,"end":3072};views,delta,_=fader.intervention(mix,bass,move)
    waves=torch.cat((views,views[:1]));out=torch.zeros(3,4,2,n)
    out[1,1]=delta
    s=fader.null_statistics(out,waves,delta,move,0)
    assert sum(s["error_energy"])==0 and s["bass_dot"]==s["target_energy"] and s["sham_max"]==0
    truth=out.clone();out[1,0]=delta/4;out[1,1]-=delta/4
    s=fader.null_statistics(out,waves,delta,move,0)
    ordinary,null=train.losses(out,truth,delta,torch.ones(3,4))
    assert ordinary>0 and abs(null.item()-1/8)<1e-7
    np.testing.assert_allclose(np.array(s["error_energy"])/s["target_energy"],[1/16,1/16,0,0],atol=1e-7)


def test_complete_song_keeps_state_and_scores_partial_eof(tmp_path):
    rng=np.random.default_rng(452);n=1029
    m=rng.normal(0,.03,(n,2)).astype("float32")
    class Delay:
        def __init__(self,factor):self.factor=factor
        def render(self,x,state=None):
            prev=torch.zeros_like(x[...,:128]) if state is None else state
            delayed=torch.cat((prev,x),-1)[...,:x.shape[-1]]
            return SimpleNamespace(delayed_mixture=delayed,deployed=(delayed*self.factor)[:,None],state=x[...,-128:])
    files={}
    for src,frac in zip(("mixture",*fader.SOURCES),(1,.5,.25,.125,.125),strict=True):
        path=tmp_path/(src+".wav");sf.write(path,m*frac,44100,subtype="FLOAT");files[src]=SimpleNamespace(path=path)
    group=dict(zip(fader.SOURCES[:3],map(Delay,(.5,.25,.125)),strict=True))
    track=SimpleNamespace(effective_frames=n,files=files)
    a=ev.full_song(track,{"reference":group},"cpu",block=256);b=ev.full_song(track,{"reference":group},"cpu",block=1024)
    assert a["frames"]==b["frames"]==n and max(a["errors"]["reference"])<1e-13
    np.testing.assert_allclose(a["signal"],b["signal"],atol=1e-13)
    np.testing.assert_allclose(a["signal"],[np.square(m.astype("float64")*f).sum() for f in (.5,.25,.125,.125)],atol=1e-13)

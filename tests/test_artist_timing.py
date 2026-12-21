"""Use invented references to test a training-only time correction."""
from pathlib import Path
import runpy
import pytest
import torch

from stemgenrt import artist_timing as timing, artist_catalogue as catalogue
from stemgenrt import aligned_balance as aligned
from stemgenrt import studio_balance as studio

ROLES = catalogue.stems.ROLES
N = timing.LENGTH
LEFT, RIGHT = 65536, 655360


def media():
    item = dict(source_sha256="test data", frames=2000000, offsets=[LEFT,RIGHT],
                stream_frames={k:2000000 + (2048 if k != "mixture" else 0) for k in ROLES})
    proof = dict(source="test data", result=dict(shift=2048, uncertain=[500000,502048]), proofs={})
    clips = []
    for at in item["offsets"]:
        t = torch.arange(N+2048,dtype=torch.float32)
        full = {k:torch.stack((t+i+at,-t-i-at)) for i,k in enumerate(ROLES)}
        clips.append(full)
        old = {k:v[:,:N].clone() for k,v in full.items()}
        aligned_cut = {k:(v[:,2048:] if k!="mixture" and at==RIGHT else v[:,:N]).clone()
                       for k,v in full.items()}
        proof["proofs"][str(at)] = dict(original=catalogue.digest(old),aligned=catalogue.digest(aligned_cut))
    return item,proof,clips


def test_delayed_label_read_leaves_both_mix_channels_unchanged(monkeypatch):
    item,proof,clips = media()
    def inspect(p,tracks,chosen,length):
        assert length == N+2048 and item==chosen
        return clips
    monkeypatch.setattr(timing.balanced,"training_audio",inspect)
    early,late = timing.corrected_recording({}, {}, item, N, proof)
    for role in ROLES:
        assert torch.equal(early[role],clips[0][role][:,:N])
        expected = clips[1][role][:,:N] if role=="mixture" else clips[1][role][:,2048:]
        assert torch.equal(late[role],expected)


@pytest.mark.parametrize("at",[LEFT-4096,LEFT+1,False,491520,409600])
def test_reject_positions_near_switch_or_off_grid(at):
    _,proof,_ = media()
    with pytest.raises(ValueError):
        timing.shift(proof,at)


@pytest.mark.parametrize("change",["plan","length","geometry","unknown","original","aligned"])
def test_reject_altered_recording_or_evidence(change,monkeypatch):
    item,proof,clips = media()
    if change=="plan":
        proof["source"]="different"
    elif change=="length":
        item["frames"]-=1
    elif change=="geometry":
        item["stream_frames"]["bass"]+=32
    elif change=="unknown":
        item["offsets"]=[LEFT+4096]
    else:
        proof["proofs"][str(RIGHT)][change]="wrong"
    monkeypatch.setattr(timing.balanced,"training_audio",lambda *args:clips)
    with pytest.raises(ValueError):
        timing.corrected_recording({}, {}, item, N, proof)


def test_donor_mask_depends_on_actual_visit():
    _,proof,_=media()
    rows=[dict(id="other",offset=LEFT,donor=None) for _ in range(1120)]
    rows[2]["id"]="with-change"
    rows[3]["donor"]=2
    rows[4]["donor"]=5
    template=[dict(id=r["id"]) for r in rows]
    template[5]={}
    values=[[LEFT]*1120 for _ in range(4)]
    values[2][2]=RIGHT
    p=dict(stage="balance",schedule=rows,template=dict(template=template),affected_id="with-change",repair=proof,
           visits=dict(offsets=values),order=[[i,i+1] for i in range(0,280,2)]*4)
    assert aligned.retained_indices(p,0)==set(range(280))-{4,5}
    assert aligned.retained_indices(p,2)==set(range(280))-{2,3,4,5}
    assert aligned.retained_indices(p,3)==set(range(280))-{4,5}
    p["stage"]="attention"
    assert aligned.retained_indices(p,0)==set(range(280))-{4,5}


def test_both_arms_preserve_control_schedule_and_budget():
    data=runpy.run_path(str(Path(__file__).with_name("test_artist_breadth.py")))
    ref,previous,new=data["example"]()
    table=aligned.table_from_reference(ref,previous,[])
    control=aligned.corpus(table)
    assert control["order"]==ref["order"] and control["schedule"]==ref["schedule"]
    assert control["visits"]==ref["visits"]
    assert all("offsets"not in s for s in control["fit_songs"])
    for stage in aligned.STAGES:
        q=aligned.config(stage,control)
        assert q["training"]["commercial_songs"]==32
        assert q["updates_per_arm"]==2240 and q["live_contract"]["delay"]==255
        assert q["fit_device"]=="cuda"
    ref["forbidden_artists"].append(ref["fit_songs"][0]["artist"])
    with pytest.raises(ValueError):
        aligned.table_from_reference(ref,previous,[])


def test_no_training_on_cpu_or_preview_selection(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    plan=tmp_path/"experiment-plan.json"
    plan.write_text("{}")
    with pytest.raises(RuntimeError,match="GPU"):
        aligned.fit(plan,"test")
    p=dict(study=aligned.STUDY,stage="balance",training=dict(preview_steps=[],select_on_preview=False))
    assert aligned.FinalOnly.verify(p,"test",tmp_path,0,methods=studio.balance.PREVIEW)==[]
    p["training"]["select_on_preview"]=True
    with pytest.raises(ValueError):
        aligned.FinalOnly.verify(p,"test",tmp_path,0,methods=studio.balance.PREVIEW)

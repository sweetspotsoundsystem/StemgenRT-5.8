import copy
import json

import pytest
import torch

from stemgenrt import checkpoint, vocal_objective_transport as method
from stemgenrt.banded import BandSeparator


def test_transport_subtracts_common_optimizer_motion_and_preserves_buffers():
    torch.manual_seed(215)
    base = BandSeparator(sources=("vocals",), band_width=16, global_width=16, layers=1)
    models = {k:copy.deepcopy(base) for k in ("physical","reference")}
    before = checkpoint.state_sha256(base.state_dict())
    params = dict(base.named_parameters())
    with torch.no_grad():
        for k,model in models.items():
            for name,p in model.named_parameters():
                p.add_(.125)
                if k=="physical":
                    p.add_(.03125)
    identities = {k:{"arm":k, "state_sha256":checkpoint.state_sha256(m.state_dict()),"midpoint_state_sha256":before}
                  for k,m in models.items()}
    for role,scale in method.SCALES.items():
        out = method.compose(base,models,identities,role)
        for name,p in out.named_parameters():
            a,b = (dict(models[k].named_parameters())[name] for k in method.training.ARMS)
            expect = (params[name].double()+scale*(a.double()-b.double())).to(p.dtype)
            assert torch.equal(p,expect)
        assert all(torch.equal(v,dict(out.named_buffers())[k]) for k,v in base.named_buffers())
        assert out.provenance["vocal_objective_transport"]["scale"]==scale
    assert checkpoint.state_sha256(base.state_dict())==before
    stats = method.direction_statistics(base,models)
    assert stats["objective_difference_l2"]>0 and .9999 < stats["cosine"] <= 1.00001
    with pytest.raises(ValueError,match="differs"):
        method.compose(base,models,identities | {"physical":identities["physical"] | {"midpoint_state_sha256":"e"*64}},"forward")


def test_training_contrast_aborts_on_different_remix_or_incomplete_journal(tmp_path):
    rows = [{"step":step, "ema_updates":step, "lr":.01, "first_sample_index":method.training.START+(step-1)*16,
             "next_sample_index":method.training.START+step*16, "pitch_tempo_recipes":[],
             "before_remix_audio_sha256":str(step)*64, "after_remix_audio_sha256":str(step+4)*64}
            for step in range(1,4)]
    paths = [tmp_path/k for k in ("physical","ref1","ref2")]
    def write(path, records):
        path.write_text("".join(json.dumps(r)+"\n" for r in records))
    write(paths[0],rows);write(paths[1],rows[:2]);write(paths[2],rows[1:])
    assert len(method.matched_journals(paths[:1],paths[1:],3))==64
    write(paths[2],[rows[-1] | {"after_remix_audio_sha256":"b"*64}])
    with pytest.raises(ValueError,match="different"):
        method.matched_journals(paths[:1],paths[1:],3)
    write(paths[2],[])
    with pytest.raises(ValueError,match="Incomplete"):
        method.matched_journals(paths[:1],paths[1:],3)

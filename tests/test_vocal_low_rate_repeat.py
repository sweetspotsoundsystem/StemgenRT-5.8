import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from stemgenrt import checkpoint, vocal_low_rate_repeat as repeat
from stemgenrt.banded import BandSeparator


def test_low_rate_replicates_require_disjoint_matching_training(monkeypatch):
    parent=BandSeparator(sources=("vocals",),band_width=16,global_width=16,layers=1,feature_n_fft=1024)
    parent.provenance["training_updates"]=40000
    state_hash=checkpoint.state_sha256(parent.state_dict())
    child=BandSeparator(sources=("vocals",),band_width=16,global_width=16,layers=1,feature_n_fft=1024)
    child.load_state_dict(parent.state_dict())
    child.provenance.update(parent_training_updates=40000,training_updates=48000)
    starts={"a":8640000,"b":9000000}
    def load(path,**kwargs):
        start=starts[path]
        cfg={"data_start":start,"steps":8000,"batch_size":16,"precision":"fp32","lr":3e-5,"min_lr":3e-6,"target_source":"vocals"}
        ema=SimpleNamespace(base_state_sha256=state_hash,decay=.995,updates=8000,inference_copy=lambda _:child)
        return SimpleNamespace(config=cfg,data_identity={"train":"identity"},ema=ema,step=8000,model=child,next_sample_index=start+128000)
    monkeypatch.setattr(checkpoint,"load_training_checkpoint",load)
    refs={a:{"path":v,"sha256":v*64} for a,v in zip(repeat.ARMS,"ab",strict=True)}
    models,ids=repeat.load_endpoints(parent,refs)
    assert set(models)==set(repeat.ARMS) and ids["repeat"]["data_range"]==[9000000,9128000]
    starts["b"]=8640016
    with pytest.raises(ValueError,match="disjoint"):
        repeat.load_endpoints(parent,refs)


def test_calibration_report_can_read_cuda_records_cpu_only(tmp_path):
    from stemgenrt import vocal_continuation_average as avg
    root=Path(__file__).resolve().parents[1]
    def write(f,v):
        f.write_text(json.dumps(v))
        return hashlib.sha256(f.read_bytes()).hexdigest()
    held=[{"id":"song","artist":"a","root":"library","offsets":[0]}]
    p={"schema":avg.SCHEMA,"strengths":avg.STRENGTHS,"fit":[],"transfer":held,"seed":12,"source_bindings":{},"input_bindings":{}}
    plan=tmp_path/"plan.json";h=write(plan,p)
    weights=write(tmp_path/"weights.json",{"arms":{"four_recipe":{"strength":0}}})
    folder=tmp_path/"transfer/cuda";folder.mkdir(parents=True)
    write(folder/"000.json",dict(held[0],plan_sha256=h,device="cuda",weights_sha256=weights,active=[0,0,0]))
    subprocess.run([sys.executable,str(root/"scripts/fit_vocal_continuations.py"),"report","--plan",str(plan),
                    "--sha256",h,"--output",str(tmp_path),"--device","cuda"],check=True,env=os.environ|{"CUDA_VISIBLE_DEVICES":""})
    assert json.loads((folder/"result.json").read_text())["checks"]=={"coverage":False}

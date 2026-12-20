"""Render a qualified offline ensemble with the four graphs in a portable bundle."""
from hashlib import file_digest
import json
from pathlib import Path
import tempfile

import numpy as np

from .rate_shift_ensemble import offline_views


STEMS=("drums","bass","vocals","other")


def stream(host,wave):
    """Reset and align one complete performance of a two-hop native separator."""
    if host.graph_alignment_samples!=256 or host.flush_hops!=2:
        raise ValueError("Unexpected native model alignment")
    host.reset()
    frames=wave.shape[-1]
    out=np.empty((4,2,frames),np.float32)
    block=np.zeros((1,2,128),np.float32)
    for at in range(0,frames+256,128):
        block.fill(0.)
        current=wave[:,at:at+128]
        length=current.shape[-1]
        block[0,:,:length]=current
        result=host.step(block,length)[0]
        pos=at-256
        if pos<0:
            if np.any(result):raise ValueError("Unexpected native audio in the alignment interval")
            continue
        count=min(128,frames-pos)
        if np.any(result[...,count:]):raise ValueError("Unexpected audio after the final frame")
        out[...,pos:pos+count]=result[...,:count]
    return out


def separate(source, destination, manifest_path, expected_sha256, *, correction=None, whole_track=None):
    """Run an offline mode identified by an authenticated model bundle."""
    import soundfile as sf
    import torch
    from .parallel_residual_vocals import ParallelSession

    if correction is not None and whole_track is not None:
        raise ValueError("Choose a single playback processor")
    manifest_path=Path(manifest_path);dest=Path(destination)
    if dest.exists() or dest.is_symlink():raise FileExistsError(f"Choose a new output directory. {dest} already exists")
    with manifest_path.open("rb") as f:
        if file_digest(f,"sha256").hexdigest()!=expected_sha256:raise ValueError("Changed bundle manifest")
    manifest=json.loads(manifest_path.read_bytes())
    recipe=manifest["offline_ensemble"];mode=recipe["method"]
    if mode not in ("rate","offset","uniform","adaptive") or recipe["model"]!="remix" or not manifest["vocal_projection"]["refine_roundoff"]:
        raise ValueError("Unknown offline ensemble or vocal projection")
    cfg=manifest["models"][recipe["model"]]
    graphs={}
    for role,rec in (("parent",manifest["parent"]),("bass",manifest["bass"]),("donor",cfg["graph"])):
        path=(manifest_path.parent/rec["file"]).resolve()
        if not path.is_relative_to(manifest_path.parent.resolve()):raise ValueError("Graph path leaves the bundle directory")
        graphs[role]={"path":str(path),"sha256":rec["sha256"]}
    with sf.SoundFile(source) as audio:
        if audio.channels!=2 or audio.samplerate!=44100 or len(audio)<1:
            raise ValueError("Expected nonempty stereo audio at 44,100 Hz")
        mix=audio.read(dtype="float32",always_2d=True).T.copy()
    knots=torch.tensor(manifest["correction_knots"],dtype=torch.float64)
    with torch.inference_mode(), ParallelSession.from_graphs(graphs,manifest["bass_gain"],knots,cfg["origin_key"],cfg["provenance"],refine_roundoff=True) as host:
        if whole_track is not None:
            from .rate_shift_ensemble import checked_render
            stems=checked_render(mix,lambda dry:whole_track(dry,lambda w:stream(host,w)))
        elif correction is not None:
            correction.reset()
            stems=correction.process(mix,stream(host,mix))
        elif mode in ("uniform","adaptive"):
            from .sample_origin_consensus import separated_views
            stems=separated_views(mix,lambda w:stream(host,w),(mode,))[mode]
        else:
            stems=offline_views(mix,lambda w:stream(host,w),(mode,))[mode]
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".offline-stems-") as dirname:
        stage=Path(dirname);fmt="RF64" if mix.shape[-1]*8+1024>=2**32 else "WAV"
        for name,wave in zip(STEMS,stems,strict=True):
            sf.write(stage/(name+".wav"),wave.T,44100,subtype="FLOAT",format=fmt)
        dest.mkdir()
        moved=[]
        try:
            for name in STEMS:
                target=dest/(name+".wav");(stage/target.name).rename(target);moved.append(target)
        except BaseException:
            for target in moved:target.unlink()
            if not any(dest.iterdir()):dest.rmdir()
            raise
    return mix.shape[-1]

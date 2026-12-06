"""Render an authenticated conditioned-Bass teacher on a local stereo recording."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import drum_conditioned_bass as method,fader_null
from .joint_teacher_training import configure
from .peer_readout_training import read,sha
from .vocal_symmetry_training import systems


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","checkpoint","audio","output"):cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--plan-sha256",required=True);cli.add_argument("--checkpoint-sha256",required=True)
    cli.add_argument("--arm",choices=("second_pass","direct"),default="second_pass")
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.plan_sha256 or p["schema"]!="drum-conditioned-bass-v1":raise ValueError("Changed model plan")
    if not torch.cuda.is_available():raise RuntimeError("The cascade renderer requires CUDA")
    configure(p["seed"],"cuda")
    with sf.SoundFile(a.audio) as handle:
        if handle.samplerate!=44100 or handle.channels!=2 or not len(handle):raise ValueError("Use stereo 44.1 kHz audio")
        wave=torch.from_numpy(np.ascontiguousarray(handle.read(dtype="float32",always_2d=True).T))[None]
    weights=method.calibrated(p,a.checkpoint,a.checkpoint_sha256,"cuda",plan_sha256=a.plan_sha256)
    peers=fader_null.peer_models(systems(p,"cuda"))
    outputs=method.render(peers,wave,"cuda",weights,a.arm)[0]
    a.output.mkdir(parents=True,exist_ok=False)
    for stem,samples in zip(fader_null.SOURCES,outputs,strict=True):
        sf.write(a.output/(stem+".wav"),samples.numpy().T,44100,subtype="FLOAT")

if __name__=="__main__":main()

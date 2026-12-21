"""Read the five stereo ALAC streams in a Native Instruments stem container at native level."""
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from .peer_readout_training import sha

ROLES = ("mixture","drums","bass","other","vocals")


def geometry(path):
    result = subprocess.run(["ffprobe","-v","error","-select_streams","a","-show_entries",
        "stream=codec_name,sample_rate,channels","-of","json",str(path)],check=True,capture_output=True,timeout=180)
    streams = json.loads(result.stdout)["streams"]
    if len(streams) != len(ROLES) or any(s.get("codec_name")!="alac" or int(s.get("sample_rate",0))!=44100
                                        or s.get("channels")!=2 for s in streams):
        raise ValueError("Expected five stereo 44.1 kHz ALAC streams in NI order")


def decode(path, expected_sha256, *, expected_frames=None):
    path = Path(path)
    if sha(path) != expected_sha256:
        raise ValueError("Changed commercial stem container")
    geometry(path)
    audio = {}
    lengths = {}
    for number,role in enumerate(ROLES):
        raw = subprocess.run(["ffmpeg","-v","error","-nostdin","-threads","1","-i",str(path),"-map",f"0:a:{number}",
            "-f","f32le","-c:a","pcm_f32le","pipe:1"],check=True,capture_output=True,timeout=600).stdout
        if not raw or len(raw)%8:
            raise ValueError("Incomplete stereo PCM stream")
        values = np.frombuffer(raw,dtype="<f4").reshape(-1,2).T
        audio[role] = torch.from_numpy(np.array(values,dtype=np.float32,order="C",copy=True))
        lengths[role] = values.shape[1]
        del values,raw
    if expected_frames is not None and lengths != expected_frames:
        raise ValueError("Commercial source sample counts changed")
    common = min(lengths.values())
    return {role:values[...,:common] for role,values in audio.items()}, lengths

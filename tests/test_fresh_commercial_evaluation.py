import subprocess

import numpy as np
import pytest
import soundfile as sf

from stemgenrt import fresh_commercial_evaluation as study, ni_stem_audio
from stemgenrt.peer_readout_training import sha


def test_ni_audio_stream_roles_level_and_length(tmp_path):
    raw = np.random.default_rng(7)
    cmd = ["ffmpeg","-v","error","-nostdin"]
    expected = {}
    for role in ni_stem_audio.ROLES:
        path = tmp_path/(role+".wav")
        pcm = raw.integers(-24000,24000,(8193,2),dtype=np.int16)
        sf.write(path,pcm,44100,subtype="PCM_16")
        expected[role] = (pcm.astype("float32")/32768).T
        cmd.extend(("-i",str(path)))
    for i in range(5):
        cmd.extend(("-map",f"{i}:a:0"))
    container = tmp_path/"synthetic.stem.m4a"
    subprocess.run([*cmd,"-c:a","alac",str(container)],check=True)
    decoded,lengths = ni_stem_audio.decode(container,sha(container))
    assert lengths == {k:8193 for k in expected}
    for role in expected:
        np.testing.assert_array_equal(decoded[role].numpy(),expected[role])
    with pytest.raises(ValueError,match="sample counts"):
        ni_stem_audio.decode(container,sha(container),expected_frames={k:1 for k in expected})
    with pytest.raises(ValueError,match="container"):
        ni_stem_audio.decode(container,"0"*64)


def test_missing_quality_subset_and_stricter_confirmation():
    empty = study.table([],"teacher","parent",23)
    assert all(m["mean"] is None for m in empty.values()) and not any(study.decision(empty).values())
    good = study.summarize({"instrumental":[.12],"vocal_rich":[.12]},23)
    table = {k:dict(good) for k in study.METRICS}
    assert all(study.decision(table,table).values())
    table["solo"]["mean"] = -.08
    assert study.decision(table)["solo"] and not study.decision(table,table)["projected_solo"]

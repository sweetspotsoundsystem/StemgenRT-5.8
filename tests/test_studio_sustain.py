import io
import hashlib

import numpy as np
import pytest
import soundfile as sf

from stemgenrt import studio_sustain_audio as audio


@pytest.mark.parametrize("bits,rate", [(16,44100),(24,48000)])
def test_studio_decode_authenticates_pcm_and_resamples_known_tone(bits, rate):
    t = np.arange(rate) / rate
    signal = np.column_stack((.32*np.sin(2*np.pi*97*t),.23*np.cos(2*np.pi*182*t)))
    buf = io.BytesIO()
    sf.write(buf, signal, rate, format="FLAC", subtype=f"PCM_{bits}")
    raw = buf.getvalue()
    member = dict(bits=bits, channels=2, frames=rate, rate=rate, pcm_md5=raw[26:42].hex())
    assert member["pcm_md5"] != "0"*32
    v = audio.decode(raw, member)
    expected = np.vstack((.32*np.sin(2*np.pi*97*np.arange(44100)/44100),
                          .23*np.cos(2*np.pi*182*np.arange(44100)/44100)))
    assert v.shape == (2,44100) and v.dtype == np.float32
    np.testing.assert_allclose(v[:,500:-500],expected[:,500:-500],atol=4e-4,rtol=0)
    with pytest.raises(ValueError,match="PCM"):
        audio.decode(raw, member | {"pcm_md5": hashlib.md5(b"wrong").hexdigest()})


def test_assembled_passages_have_disjoint_offsets_and_exact_mixture_accounting():
    warm, scored = 2048, 24576
    n = 9*(warm+scored)
    rng = np.random.default_rng(47)
    waves = {k:rng.normal(0,.03,size=(1 if k=="bass" else 2,n)).astype("float32") for k in audio.ROLES}
    clips, address, gains = audio.passages(waves,warm,scored)
    assert len(clips) == 8
    assert all(b["offset"]-a["offset"] >= warm+scored for a,b in zip(address,address[1:]))
    for c,point in zip(clips,address,strict=True):
        start = point["offset"]; back = waves["back"][:,start:start+warm+scored]*np.float32(gains["back"])
        np.testing.assert_allclose(c["mixture"].numpy(),c["drums"].numpy()+c["bass"].numpy()+back,rtol=0,atol=0)

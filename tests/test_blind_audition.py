"""Synthetic offline listening cases only. The output contains no human responses."""
import base64
import json

import numpy as np
import pytest

from stemgenrt import blind_audition as player


def material(n=512):
    rng = np.random.default_rng(883)
    return [rng.standard_normal((2,n)).astype(np.float32)*v for v in (.08,.11,.29)]


def decode(text):
    part = text.split('<script id="source" type="application/json">')[1]
    return json.loads(part.split("</script>",1)[0])


@pytest.mark.parametrize("n",[128,513,65536])
def test_roundtrip_preserves_all_float32_samples(tmp_path,n):
    a,b,c = material(n)
    signals = (a,b[:,::-1],c)
    case = player.prepare_case("Tone","Mute",*signals)
    page = tmp_path/"private.html"
    player.save(page,[case])
    text = page.read_text(encoding="utf-8")
    decoded = decode(text)
    assert decoded==dict(rate=44100,cases=[case],labels=["Release","Candidate"])
    assert case["frames"]==n and len(case["tracks"])==3
    assert "connect-src 'none'" in text and "fetch(" not in text and "localStorage" not in text
    for encoded,source in zip(case["tracks"],signals,strict=True):
        assert base64.b64decode(encoded,validate=True)==source.astype("<f4").tobytes()
        assert np.abs(source).max()*case["scale"]<.881
    with pytest.raises(FileExistsError):
        player.save(page,[case])
    assert page.read_text(encoding="utf-8")==text


@pytest.mark.parametrize("index",[0,1,2])
@pytest.mark.parametrize("fault",["mono","length","integer","nan","inf"])
def test_malformed_signals(index,fault):
    arrays = material()
    if fault=="mono":arrays[index]=arrays[index][:1]
    if fault=="length":arrays[index]=arrays[index][:,:-5]
    if fault=="integer":arrays[index]=arrays[index].astype(np.int16)
    if fault=="nan":arrays[index][1,3]=np.nan
    if fault=="inf":arrays[index][0,0]=np.inf
    with pytest.raises(ValueError):player.prepare_case("X","Y",*arrays)


def test_safe_labels_and_local_answers():
    label = '</script><button onclick="oops()">X & <Y></button>'
    case = player.prepare_case(label,label,*material())
    raw = player.document([case],labels=[label,"Two"])
    assert label not in raw and raw.count("</script>")==2
    assert decode(raw)["cases"][0]["group"]==label
    assert decode(raw)["labels"]==[label,"Two"]
    assert 'innerHTML' not in raw
    assert "responses" not in decode(raw)


def test_silence_missing_case_and_duplicate_labels(tmp_path):
    zero = np.zeros((2,128),np.float32)
    with pytest.raises(ValueError):player.prepare_case("A","B",zero,zero,zero)
    with pytest.raises(ValueError):player.document([])
    case = player.prepare_case("A","B",*material())
    with pytest.raises(ValueError):player.document([case],["Same","Same"])
    with pytest.raises(ValueError):player.save(tmp_path/"page.txt",[case])
    with pytest.raises(ValueError):player.document([case|{"tracks":case["tracks"][:2]}])
    assert not list(tmp_path.iterdir())


def test_swap_labels_does_not_change_gain_or_reference():
    reference,one,two = material()
    a = player.prepare_case("C","D",reference,one,two)
    b = player.prepare_case("C","D",reference,two,one)
    assert a["scale"]==b["scale"] and a["tracks"][0]==b["tracks"][0]
    assert a["tracks"][1:]==b["tracks"][1:][::-1]

"""The proposed warm-up may read only the observed stereo opening."""
import numpy as np
import pytest

from stemgenrt import reflected_opening as warm

N = warm.OPENING
START = warm.lead.PREFIX
SIZE = warm.lead.WIDTH


def example(n):
    r = np.arange(n, dtype=np.float32) / np.float32(2**18)
    return np.stack([r, -r-.125])


def render(wave):
    # State depends on both position and prior input. Keep a bit-exact residual.
    drums = np.roll(wave, 1, axis=-1)
    drums[:, 0] = 0.
    bass = np.broadcast_to(np.arange(wave.shape[-1], dtype=np.float32)/np.float32(2**20), wave.shape)
    vocals = wave/4
    return np.stack([drums, bass, vocals, wave-((drums+bass)+vocals)])


@pytest.mark.parametrize("mode,pattern", [("mirror", "RFR"), ("loop", "FFF"), ("reverse", "RRR"), ("short_reverse", "R")])
@pytest.mark.parametrize("n", [N, N+1, warm.lead.TAIL, 240129])
def test_exact_slice_per_channel(mode, pattern, n):
    audio = example(n)
    before = audio.copy()
    result = warm.prepend(audio, mode)
    assert result.flags.c_contiguous and result.dtype == np.float32
    assert not np.shares_memory(audio, result)
    assert result.shape == (2, n+N*len(pattern))
    for i, key in enumerate(pattern):
        expected = audio[:, :N] if key == "F" else audio[:, N-1::-1]
        assert expected.tobytes() == result[:, N*i:N*(i+1)].tobytes()
    assert result[:, -n:].tobytes() == audio.tobytes() == before.tobytes()
    if mode == "mirror":
        for cut in (N, 2*N, 3*N):
            assert result[:, cut-1].tobytes() == result[:, cut].tobytes()
    audio[:, N:] *= -1.
    assert result[:, :-n].tobytes() == warm.prepend(audio, mode)[:, :-n].tobytes()


@pytest.mark.parametrize("n", [N, N+1, 55296, 3*N, 192001])
@pytest.mark.parametrize("boundary", [True, False])
def test_crop_once(n, boundary):
    t = START if boundary else 0
    suffix = np.ascontiguousarray(example(n)[:, ::-1])
    x = np.pad(suffix, ((0,0),(t,0)))
    expected = warm.prepend(suffix, "mirror")
    calls = []

    def check(data):
        calls.append(data.shape)
        assert data.tobytes() == expected.tobytes()
        return render(data)

    y = warm.offline(x, check, after_silence=boundary)
    assert calls == [expected.shape]
    assert not np.any(y[..., :t])
    assert y[..., t:].tobytes() == render(expected)[..., 3*N:].tobytes()
    assert y.shape == (4,2,n+t)


@pytest.mark.parametrize("n", [1, 128, N-1, N, START-1, START, START+1, START+N-1])
def test_no_short_boundary(n):
    x = np.zeros((2,n), np.float32)
    assert np.array_equal(warm.offline(x,render,after_silence=True),render(x))
    if n<N:
        assert np.array_equal(warm.offline(x,render),render(x))
        with pytest.raises(ValueError):
            warm.prepend(x, "mirror")


@pytest.mark.parametrize("position", [0, 1, 127, 128, N-1, N, START-2, START-1])
@pytest.mark.parametrize("channel", [0,1])
def test_never_drop_quiet_audio(channel, position):
    x = np.zeros((2,START+N+1), np.float32)
    x[channel,position] = np.finfo(np.float32).tiny
    y = warm.offline(x,render,after_silence=True)
    assert y.tobytes() == render(x).tobytes()


@pytest.mark.parametrize("mode", [None, "", "sliding", "recorded", "restart"])
def test_invalid_warmup(mode):
    with pytest.raises(ValueError):
        warm.prepend(example(N),mode)


@pytest.mark.parametrize("key", warm.SYSTEMS)
@pytest.mark.parametrize("i", [-1, -warm.lead.TAIL+1])
def test_refuse_changed_observation(key,i):
    waves = {k:v.copy() for k,v in warm.trials(example(SIZE)).items()}
    waves[key][1,i] += 1
    with pytest.raises(ValueError):
        warm.check_inputs(waves)


@pytest.mark.parametrize("arm", ["short","silence",*warm.PATTERNS])
def test_bad_warmup_rejected(arm):
    waves = warm.trials(example(SIZE))
    waves[arm][0,128] += .01
    with pytest.raises(ValueError):
        warm.check_inputs(waves)


def test_negative_zero_and_stereo_order():
    x = example(SIZE)
    x[0,warm.lead.ORIGIN] = np.float32(-0.)
    waves = warm.trials(x)
    warm.check_inputs(waves)
    assert np.signbit(waves["mirror"][0,3*N-1:3*N+1]).all()
    waves["mirror"][0,3*N-1] = np.float32(0.)
    with pytest.raises(ValueError):
        warm.check_inputs(waves)


def test_four_lane_control_order_and_output_validation():
    x=example(SIZE)
    histories=warm.trials(x)
    calls=[]

    def many(inputs):
        calls.append([len(v[0]) for v in inputs])
        return [render(v) for v in inputs]

    values=warm.matched(histories,many)
    assert calls==[[153600,186368,55296,88064],[153600,153600,153600,88064]]
    assert tuple(values)==warm.SYSTEMS
    assert values["mirror"][...,-warm.lead.TAIL:].tobytes()==warm.offline(histories["restart"],render).tobytes()
    assert values["mirror"][...,-warm.lead.TAIL:].tobytes()==warm.offline(histories["silence"],render,after_silence=True)[...,START:].tobytes()
    with pytest.raises(ValueError):
        warm.matched(histories,lambda inputs:many(inputs)[:-1])
    with pytest.raises(ValueError):
        warm.matched(dict(reversed(list(histories.items()))),many)
    with pytest.raises(ValueError):
        warm.offline(x,lambda data:np.zeros((4,*data.shape),np.float32))


@pytest.mark.parametrize("shape", [(2,0), (1,SIZE), (3,SIZE), (2,SIZE-1), (2,SIZE+1), (SIZE,2)])
def test_geometry(shape):
    with pytest.raises(ValueError):
        warm.trials(np.zeros(shape,np.float32))


@pytest.mark.parametrize("bad", [0,1,None,0.1,"leading"])
def test_explicit_boundary(bad):
    with pytest.raises(TypeError):
        warm.offline(example(N),render,after_silence=bad)


@pytest.mark.parametrize("bad", [np.nan,np.inf,-np.inf])
def test_invalid_samples(bad):
    x=example(SIZE)
    x[1,-1]=bad
    with pytest.raises(ValueError):
        warm.prepend(x,"mirror")

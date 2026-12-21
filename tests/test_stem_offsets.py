"""Check timing selection, sample correspondence and the training-only loss."""
import math

import pytest
import torch

from stemgenrt import stem_offsets as task


@pytest.fixture(scope="module")
def recordings():
    gen = torch.Generator().manual_seed(211)
    t = torch.randn((2, 4, 2, task.STOP), generator=gen)
    extra = torch.randn((2, 2, task.STOP), generator=gen)*.05
    audio = torch.zeros(7, 2, task.STOP)
    audio[:4:2] = t.sum(1)+extra
    audio[1:4:2] = audio[:4:2].flip(-1)
    return audio, t


def test_contract():
    cfg = task.config()
    assert cfg["training_context"] == 176*128
    assert cfg["target_stop"] == 88064
    assert cfg["gradient_hops"] == 520
    assert cfg["alignment_length"] == 64512 and cfg["loss_dc"]
    assert cfg["delay_increment"] == 32 and cfg["maximum_delay"] == 1024
    assert cfg["minimum_gap"] == 128 and cfg["below_hz"] == 250
    assert cfg["first_augmented_update"] == 2 and len(cfg["logged"]) == 22
    assert cfg["logged"][:2] == list(task.prefix.COLUMNS)
    assert task.STEPS == 2240 and task.RATE == 44100
    assert task.TARGET+2*task.MAXIMUM <= task.FFT


def test_focus_window_exhaustive_time_order_and_shape(recordings):
    _, t = recordings
    start, window = task.active_window(t)
    k, hop = task.FRAME, task.FRAME//2
    assert window.shape == (2, task.TARGET) and window.dtype == torch.float64
    frames = t[:, :2, :, task.PRE:].double().unfold(-1, k, hop)
    w = torch.sin((torch.arange(k, dtype=frames.dtype)+.5)*(math.pi/k))
    f = torch.fft.fftfreq(k, d=1./44100, dtype=w.dtype)
    p = torch.fft.fft(frames*w).abs()[..., f.abs()<250.].square().sum((2, 4))/k**2
    a, b = p.unbind(1)
    truth = (2.*a*b/(a+b)).argmax(1)*hop
    assert torch.equal(start, truth)
    for i, offset in enumerate(start.tolist()):
        assert torch.equal(window[i, offset:offset+k], w.square())
        assert window[i].count_nonzero().item() == k


@pytest.mark.parametrize("sample", [0, 8240, 44742, 65535])
def test_choose_real_samples_including_both_edges(sample):
    x = torch.zeros(2, 4, 2, task.STOP)
    x[0, :2, :, task.PRE+sample] = 1.
    x[1, 0, :, task.PRE+sample] = 1.
    start, w = task.active_window(x)
    assert 0 <= start[0] <= sample < start[0]+task.FRAME <= task.TARGET
    assert start[1] == 0 and w[0, sample] > 0.
    _, positions = task.lag_scores(x, return_positions=True)
    assert positions == start.tolist()


def test_loud_instrument_alone_cannot_force_target_window():
    x = torch.zeros(2, 4, 2, task.STOP)
    x[:, 0, :, task.PRE+1000] = 1000.
    x[:, 1, :, task.PRE+30000] = 1000.
    x[:, :2, :, task.PRE+48000] = .2
    start, mask = task.active_window(x)
    assert (start <= 48000).all() and (start+task.FRAME > 48000).all()
    assert mask[:, 48000].min() > 0. and mask[:, 1000].max() == 0.


def test_relative_instrument_level_changes_which_window_is_strongest():
    x = torch.zeros(2, 4, 2, task.STOP)
    x[:, 0, :, task.PRE+10240] = 4.
    x[:, 1, :, task.PRE+10240] = 1.
    x[:, 0, :, task.PRE+43008] = 1.
    x[:, 1, :, task.PRE+43008] = 4.
    x[0, 0] *= 4.
    x[1, 1] *= 4.
    positions, _ = task.active_window(x)
    assert positions.tolist() == [40960, 8192]


def test_signed_correlation_by_independent_projection(recordings):
    _, t = recordings
    n = task.FFT
    start = task.PRE-task.MAXIMUM
    v = torch.zeros((2, 2, 2, n), dtype=torch.float64)
    _, weights = task.active_window(t)
    v[:, 0, :, task.PRE:task.STOP] = t[:, 0, :, task.PRE:]*(1.+8.*weights[:, None])
    v[:, 1, :, start:task.STOP] = t[:, 1, :, start:]
    f = torch.fft.fftfreq(n, d=1./44100, dtype=v.dtype).abs()
    u = torch.fft.ifft(torch.fft.fft(v)*((f>0.) & (f<250.))).real
    a, b = u.unbind(1)
    norm = a.square().sum((1, 2)).sqrt()*b.square().sum((1, 2)).sqrt()
    truth = [(a*torch.roll(b, d, -1)).sum((1, 2))/norm for d in range(0, 1025, 32)]
    torch.testing.assert_close(task.lag_scores(t), torch.stack(truth, 1), atol=4e-13, rtol=0.)


@pytest.mark.parametrize("lag", [32, 128, 544, 992, 1024])
def test_delayed_drums_need_positive_bass_offset(lag):
    x = torch.zeros(2, 4, 2, task.STOP)
    first = task.PRE+70
    x[:, 1, :, first] = torch.tensor([2., -3.])
    x[:, 0, :, first+lag] = torch.tensor([2., -3.])
    x[1, 0].neg_()
    scores = task.lag_scores(x)
    assert scores[0, lag//32].item() == pytest.approx(1., abs=1.e-12)
    assert scores[1, lag//32].item() == pytest.approx(-1., abs=1.e-12)
    delays, report = task.select(scores)
    assert delays[0][0] == delays[1][1] == lag
    assert report[0] == pytest.approx(1.) and report[3] == pytest.approx(-1.)


def test_unused_sources_and_outside_times_do_not_affect_decision(recordings):
    _, t = recordings
    copy = t.flip(2).clone()
    copy[:, 2:] = 1.e5
    copy[:, 0, :, :task.PRE] = 1.e3
    copy[:, 1, :, :task.PRE-task.MAXIMUM] = -1.e3
    copy[:, :2] *= 2.
    torch.testing.assert_close(task.lag_scores(copy), task.lag_scores(t), rtol=0., atol=1.e-12)


@pytest.mark.parametrize("seed", [13, 24, 35, 46, 57])
def test_exhaustive_selection_including_ties(seed):
    scores = torch.randint(-4, 5, (2, 33), generator=torch.Generator().manual_seed(seed)).double()*.25
    delays, measured = task.select(scores)
    task.check_delays(delays)
    for k, row in enumerate(scores.tolist()):
        _, neg_i, j = max((row[i]-row[j], -i, j) for i in range(1, 33)
                          for j in range(1, 33) if abs(i-j) >= 4)
        assert delays[k] == [-neg_i*32, j*32]
        assert measured[2*k:2*k+2] == [row[-neg_i], row[j]]
    assert measured[-2:] == scores[:, 0].tolist()


@pytest.mark.parametrize("fault", ["nan", "inf", "large", "small", "float", "grad", "length", "rank"])
def test_invalid_scores(fault):
    scores = torch.zeros((2, 33), dtype=torch.float64)
    if fault in ("nan", "inf", "large", "small"):
        scores[0, 1] = {"nan": math.nan, "inf": math.inf, "large": 1.01, "small": -1.01}[fault]
    if fault == "float":
        scores = scores.float()
    if fault == "grad":
        scores.requires_grad_()
    if fault == "length":
        scores = scores[:, 1:]
    if fault == "rank":
        scores = scores[None]
    with pytest.raises(ValueError):
        task.select(scores)


def test_ties_silence_and_a_single_active_source(recordings):
    audio, t = recordings
    for selected in ((), (0,), (1,)):
        example = torch.zeros_like(t)
        for source in selected:
            example[:, source] = t[:, source]
        scores = task.lag_scores(example)
        assert torch.count_nonzero(scores) == 0
        assert task.select(scores) == ([[32, 1024], [32, 1024]], [0.]*6)
        _, details = task.training_batch(audio, example, 2)
        y = torch.zeros(11, 4, 2, task.TARGET)
        _, cost, logged = task.additional(y, example[..., task.PRE:], details, 2)
        assert torch.isfinite(cost)
        task.check_log(2, 0, [.2, .1]+logged)
        if not selected:
            assert cost.item() == 0.


@pytest.mark.parametrize("row", [[32, 32], [128, 32], [0, 128], [33, 1024], [32, 1056],
                                  [32., 192], [True, 1024], [128], None, (32, 1024)])
def test_reject_misaligned_or_too_similar_offsets(row):
    for bad in ([row, [32, 1024]], [[32, 1024], row]):
        with pytest.raises(ValueError):
            task.check_delays(bad)


@pytest.mark.parametrize("delays", [[[32, 1024], [512, 640]], [[192, 64], [1024, 32]]])
def test_sample_identity_and_residual(recordings, delays):
    audio, t = recordings
    source = audio[:4:2]
    extra, labels = task.companions(source, t, delays)
    assert extra.shape == (4, 2, task.STOP)
    for i, row in enumerate(delays):
        residual = source[i]-t[i].sum(0)
        for j, d in enumerate(row):
            changed = extra[2*i+j]
            fixed = source[i]-t[i, 1]
            assert torch.equal(changed[..., :d], fixed[..., :d])
            assert torch.equal(changed[..., d:], fixed[..., d:]+t[i, 1, :, :-d])
            assert torch.equal(labels[i, j, 1], t[i, 1, :, task.PRE-d:-d])
            assert torch.equal(labels[i, j, [0, 2, 3]], t[i, [0, 2, 3], :, task.PRE:])
            torch.testing.assert_close(changed[..., task.PRE:]-labels[i, j].sum(0),
                                       residual[..., task.PRE:], atol=2.e-6, rtol=0.)


def test_first_update_has_no_extra_rows(recordings):
    audio, t = recordings
    same, details = task.training_batch(audio, t, 1)
    assert same is audio and details is None
    y = torch.zeros(7, 4, 2, task.TARGET)
    _, cost, logged = task.additional(y, t[..., task.PRE:], details, 1)
    assert cost is None and logged == [0.]*20
    task.check_log(1, 1, [.3, .4]+logged)
    with pytest.raises(ArithmeticError):
        task.check_log(1, 1, [.3, .4]+logged[:-1]+[1.])


@pytest.mark.parametrize("invalid", [True, 0, 2241, 5., None])
def test_invalid_update(invalid):
    with pytest.raises(ValueError):
        task.augmented(invalid)


@pytest.mark.parametrize("step", [2, 141, 1121, 2101, 2240])
def test_perfect_predictions_include_the_original_bass_history(recordings, step):
    audio, t = recordings
    stereo, data = task.training_batch(audio, t, step)
    assert stereo.shape == (11, 2, task.STOP)
    assert torch.equal(stereo[:7], audio)
    labels, delays, scores, windows = data
    assert (delays, scores) == task.select(task.lag_scores(t))
    y = torch.zeros(11, 4, 2, task.TARGET)
    y[:4:2] = t[..., task.PRE:]
    y[7:] = labels.flatten(0, 1)
    _, cost, logged = task.additional(y, t[..., task.PRE:], data, step)
    task.check_log(step, 0, [.3, .1]+logged)
    assert cost.item() == 0. and logged[10:15] == [0.]*5 and logged[16:18] == [0., 0.]
    assert logged[18:] == windows == task.active_window(t)[0].tolist()


def test_signed_band_power_against_two_sided_fft(recordings):
    _, t = recordings
    x = t[:, 0, :, -task.TARGET:].double()
    k = task.FRAME
    padded = torch.nn.functional.pad(x, (k//2, k//2))
    patches = padded.unfold(-1, k, k//2)
    win = torch.cos((torch.arange(k, dtype=x.dtype)+.5-k/2)*math.pi/k)
    spec = torch.fft.fft(patches*win, dim=-1, norm="ortho")
    low = torch.fft.fftfreq(k, d=1./task.RATE).abs() < 250.
    total = spec.abs()[..., low].square().sum(dim=(1, 3))/k
    expected = torch.cat((total[:, 1::2], total[:, ::2]), 1)
    torch.testing.assert_close(task.low_power(x), expected, atol=3e-15, rtol=5.e-14)


@pytest.mark.parametrize("frequency", [43., 86., 156., 1700.])
def test_filter_response(frequency):
    x = torch.sin(torch.arange(task.TARGET, dtype=torch.float64)*2*math.pi*frequency/task.RATE)
    band = task.low_power(torch.stack((x, x))).sum()*task.FRAME/(2*task.TARGET)
    if frequency < 250.:
        assert .49 < band < .51
    else:
        assert band < 1.e-4


def test_contrast_is_sensitive_to_swapping_energy_between_sources(recordings):
    audio, t = recordings
    _, (labels, delays, _, _) = task.training_batch(audio, t, 2)
    original = t[..., task.PRE:]
    wave = torch.sin(torch.arange(task.TARGET)*2*math.pi*68./44100)*.3
    def compare(sign):
        full, pair = original.clone(), labels.clone()
        full[:, 0] += wave
        full[:, 1] += wave*sign
        return task.terms(full, pair, original, labels, delays)
    a, same = compare(1.)
    b, swap = compare(-1.)
    assert b > a and swap[1] > .1 and same[1] < 1.e-9
    assert torch.equal(swap[0], same[0]) and swap[0].item() == 0.
    assert torch.isclose(swap[2], same[2])
    assert swap[3] > .08 and swap[4] == 0.


def test_alignment_excludes_unpaired_bass_boundaries(recordings):
    audio, t = recordings
    _, (labels, delays, _, _) = task.training_batch(audio, t, 2240)
    full = t[..., task.PRE:].clone()
    pair = labels.clone()
    n = task.TARGET-task.MAXIMUM
    for i, row in enumerate(delays):
        for j, lag in enumerate(row):
            pair[i, j, 1, :, :lag] = 999.
            pair[i, j, 1, :, lag+n:] = 999.
    assert torch.count_nonzero(task.alignment(full, pair, delays)) == 0
    pair[0, 0, 1, 0, delays[0][0]] += 7.
    loss = task.alignment(full, pair, delays)
    assert loss[0, 0, 1] > 0. and torch.count_nonzero(loss) == 1


def test_output_derivative_with_detached_labels(recordings):
    audio, t = recordings
    _, details = task.training_batch(audio, t, 141)
    labels, _, _, _ = details
    y = torch.zeros(11, 4, 2, task.TARGET, dtype=torch.float64)
    y[:4:2] = t[..., task.PRE:]*.9
    y[7:] = labels.flatten(0, 1)*.95
    y.requires_grad_()
    fixed = (labels.double(), *details[1:])
    def loss(v):
        return task.additional(v, t[..., task.PRE:].double(), fixed, 141)[1]
    derivative, = torch.autograd.grad(loss(y), y)
    assert torch.isfinite(derivative).all()
    assert torch.count_nonzero(derivative[[1, 3, 4, 5, 6]]) == 0
    assert (derivative[[0, 2, 7, 8, 9, 10]].abs().sum((1, 2, 3)) > 0.).all()
    direction = torch.zeros_like(y)
    direction[0, 0] = t[0, 0, :, task.PRE:]
    finite = (loss(y.detach()+direction*1e-5)-loss(y.detach()-direction*1e-5))/(2.e-5)
    torch.testing.assert_close((derivative*direction).sum(), finite, atol=2.e-8, rtol=1.e-6)


@pytest.mark.parametrize("index,value", [(2, 64.5), (3, 32.), (4, 0.), (5, 1056.), (6, -1.1),
                                         (7, .21), (8, -.5), (11, math.nan), (12, -.2), (19, -1.),
                                         (20, 1.), (21, 63488.), (20, -2048.), (21, 1024.)])
def test_reject_invalid_measurements(index, value):
    values = [.1, .3, 32., 1024., 800., 192., .2, -.1, -.2, -.3, .35, .1]+[.6]*8+[0., 61440.]
    task.check_log(2, 1, values)
    values[index] = value
    with pytest.raises(ArithmeticError):
        task.check_log(2, 1, values)


@pytest.mark.parametrize("issue", ["short", "extra", "grad", "dtype", "labels", "wrong", "missing"])
def test_invalid_training_batch(recordings, issue):
    audio, t = recordings
    if issue == "short":
        audio = audio[..., 1:]
    if issue == "extra":
        audio = audio[:4]
    if issue == "grad":
        t = t.clone().requires_grad_()
    if issue == "dtype":
        audio = audio.double()
    if issue == "labels":
        t = t[:1]
    if issue in ("wrong", "missing"):
        y = torch.zeros(7 if issue == "wrong" else 11, 4, 2, task.TARGET)
        with pytest.raises(ValueError):
            task.additional(y, t[..., task.PRE:], None, 2)
    else:
        with pytest.raises(ValueError):
            task.training_batch(audio, t, 2)

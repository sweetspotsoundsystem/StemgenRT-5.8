"""Frozen arithmetic checks for postprocessing replay. CUDA speed is measured separately."""
import numpy as np
import pytest
import torch

from stemgenrt import complete_block_replay as scores
from stemgenrt import vocal_postprocessing_replay as post


def check_bytes(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype and x.numpy().tobytes() == y.numpy().tobytes()


@pytest.mark.parametrize("scale", (0., 1.e-12, .04, 2.0))
@pytest.mark.parametrize("n", (1, 128, 1027, 131072))
def test_final_vocal_replay(scale, n):
    generator = torch.Generator().manual_seed(n)
    def wave():
        return scale * torch.randn((1, 2, n), generator=generator)
    mix, voice, extra, drums, bass = [wave() for _ in range(5)]
    history = torch.rand((1, 2, post.shrink.WINDOW - 1), dtype=torch.float64, generator=generator)
    knots = torch.full((3,), .75, dtype=torch.float64)
    args = (mix, voice, extra, history, drums, bass, knots)
    expected, state = post.eager(*args)
    result, following, valid = post.corrected(*args)
    assert valid.tolist() == [True] * 5
    check_bytes(result, expected)
    check_bytes(following, state)


def test_rare_feasibility_and_history():
    gen = torch.Generator().manual_seed(175)
    raw = torch.randn((1, 2, 1536), generator=gen)
    knots = torch.tensor([0., .95, 1.], dtype=torch.float64)
    history = torch.zeros((1, 2, post.shrink.WINDOW - 1), dtype=torch.float64)
    for value in (0., 1., .01, .5, 2.):
        voice = raw * value
        mix = raw + 2.e-7 * torch.randn(raw.shape, generator=gen)
        args = (mix, voice, -raw, history, raw, voice, knots)
        y, state = post.eager(*args)
        result, history, valid = post.corrected(*args)
        assert valid.all()
        check_bytes(result, y)
        check_bytes(history, state)


def test_check_rejects_impossible_silence_and_solo():
    mix = torch.ones(1, 2, 129)
    silence = torch.zeros_like(mix)
    assert post.bound_check(mix, mix, mix)
    assert not post.bound_check(mix, silence, mix)
    assert not post.bound_check(mix, mix, silence)


@pytest.mark.parametrize("case", ("silent", "muted", "normal", "unchanged", "near"))
def test_combined_reductions(case):
    gen = torch.Generator().manual_seed(179)
    n = scores.BLOCK
    def signal():
        return .07 * torch.randn(2, n, generator=gen)
    x = signal() if case != "silent" else torch.zeros(2, n)
    def estimates():
        d, b, v = [signal() for _ in range(3)]
        if case == "muted":
            b.zero_()
        return torch.stack((d, b, v, x - ((d + b) + v)))
    parent, raw, first = [estimates() for _ in range(3)]
    if case == "unchanged":
        raw = parent.clone()
    if case == "near":
        raw = torch.nextafter(parent, raw)
        raw[3] = x - ((raw[0] + raw[1]) + raw[2])
    truth = estimates().double()
    if case == "muted":
        truth[1].zero_()
    args = (x, parent, raw, first, truth)
    reference = scores.eager(*args)
    result = scores.paired(*args)
    for a, b in zip(reference, result, strict=True):
        check_bytes(a, b)
    audio, stats, status = result
    assert stats.shape == (25,) and status.shape == (5,)
    hashes = scores.full.audio_digest()
    scores.update(hashes, audio.numpy())
    doc = scores.summarize(n, stats.tolist(), status.tolist(), hashes)
    assert doc["mix_energy"] == x.double().square().sum()
    assert doc["target_energy"] == truth.square().sum((-1, -2)).tolist()
    assert doc["certificate"]["source_inequalities"] == 256
    assert doc["legacy_certificate"]["source_inequalities"] == 256
    for k, y in zip(scores.ARMS, audio, strict=True):
        assert doc["errors"][k] == (truth - y.double()).square().sum((-1, -2)).tolist()
        assert doc["hashes"][k][1][0] == scores.baseline.hashlib.sha256(y[1, 0].numpy()).hexdigest()


def test_reductions_reject_truncated_last_block():
    with pytest.raises(ValueError):
        scores.paired(torch.zeros((2, 3)), None, None, None, None)


@pytest.mark.parametrize("field", (0, 1, 2, 3, 4))
def test_invalid_proof_counts(field):
    counts = [0] * 5
    counts[field] = 2
    with pytest.raises(ArithmeticError):
        scores.summarize(17, [1.] * 25, counts, scores.full.audio_digest())


def test_invalid_source_energy():
    with pytest.raises(ArithmeticError):
        scores.summarize(1024, [1.] * 24 + [np.nan], [0] * 5, scores.full.audio_digest())


def test_cpu_graph_fails_closed():
    with torch.inference_mode(), pytest.raises(ValueError):
        post.Replay(lambda x: x)(torch.ones(1))


@pytest.mark.parametrize("speeds,winner", [
    ((1.1,) * 6, True), ((2., 2., 2., 1., 1., 1.), False), ((1.09,) * 6, False),
    ((.8, .8, 1.3, 1.4, 1.8, 1.9), True),
])
def test_prospective_timing_choice(speeds, winner):
    from stemgenrt import postprocessing_trial as trial
    times = {"four": list(speeds), scores.KEY: [1.] * 6}
    record = trial.decision(times)
    assert record["method"] == (scores.KEY if winner else "four")
    assert record["wins"] == sum(factor > 1 for factor in speeds)


@pytest.mark.parametrize("time", (float("nan"), 0., -1., float("inf")))
def test_invalid_timing_cannot_select_an_implementation(time):
    from stemgenrt import postprocessing_trial as trial
    with pytest.raises(ValueError):
        trial.decision({"four": [2.] * 6, scores.KEY: [1.] * 5 + [time]})


def test_preflight_demands_both_graphs_and_tails():
    from stemgenrt import postprocessing_trial as trial
    coverage = dict(voice=4, voice_checked=2, voice_tail=1, measurements=5,
                    measurements_checked=2, measurement_tail=1)
    trial.check_counts(coverage)
    for k in coverage:
        with pytest.raises(ValueError):
            trial.check_counts(coverage | {k: 0})


def test_reference_replay_restores_previous_method_even_on_error():
    from types import SimpleNamespace
    actor = scores.Engine.__new__(scores.Engine)
    actor.multi = SimpleNamespace(enabled=False)
    actor.choose(scores.KEY)
    with pytest.raises(ArithmeticError):
        with actor.original():
            assert actor.key == "four" and not actor.multi.enabled
            raise ArithmeticError("fixture")
    assert actor.key == scores.KEY and actor.multi.enabled
    with pytest.raises(ValueError):
        actor.choose("unverified")


def test_changed_reference_proof_rejected(tmp_path):
    from stemgenrt import postprocessing_trial as trial
    ref = tmp_path / "proof.json"
    ref.write_text("{}")
    with pytest.raises(ValueError):
        trial.approval({}, {}, "identity", tmp_path, ref, "corrupt")


@pytest.mark.parametrize("ratio", (1.05, 1.35))
def test_unapproved_recordings_cannot_use_postprocessing(tmp_path, monkeypatch, ratio):
    import json
    from stemgenrt import postprocessing_trial as trial

    def save_file(path, value):
        path.write_text(json.dumps(value))
        return trial.sha(path)
    root = tmp_path / "parent"
    candidate = tmp_path / "timed"
    root.mkdir()
    candidate.mkdir()
    record = dict(hashes={k: k for k in scores.ARMS}, exact_residual=True)
    old = dict(warmup={"eager": record}, examples={str(j): {"result": {"eager": record}}
                                                   for j in range(len(trial.trial.PROBES))})
    save_file(root / "timing.json", old)
    monkeypatch.setattr(trial.trial, "historical", lambda p, i: dict(views={k: record
                        for k in scores.full.pilot.KINDS}))
    monkeypatch.setattr(trial.trial, "anchor", lambda p, d, i: {"waveform_sha256": "reference"})
    counters = dict(voice=4, voice_checked=2, voice_tail=4,
                    measurements=7, measurements_checked=2, measurement_tail=1)
    table = {k: record for k in trial.METHODS}
    cases = [dict(case=list(row), order=list(trial.METHODS if i%2 == 0 else reversed(trial.METHODS)),
                  results=table, seconds={"four": ratio, scores.KEY: 1.})
             for i, row in enumerate(trial.trial.PROBES)]
    choices = trial.decision({"four": [ratio] * len(cases), scores.KEY: [1.] * len(cases)})
    timing = dict(plan_sha256="id", device="cuda:0", optimizer_updates=0, warmup=table, cases=cases,
                  counters=counters, selection=choices)
    digest = save_file(candidate / "timing.json", timing)
    p = dict(replay=dict(evidence=str(root), sha256="prior"),
             objective=dict(postprocessing=trial.protocol(), time_verifier="verify"),
             input_bindings={"verify": "independent"})
    if choices["method"] == scores.KEY:
        with pytest.raises(FileNotFoundError):
            trial.proof_summary(p, {}, "id", candidate)
        for i, (index, kind) in enumerate(trial.trial.REPLAYS):
            whole = dict(plan_sha256="id", recording=index, kind=kind, device="cuda:0",
                         verified_stereo="reference" if kind == "natural" else None, method=scores.KEY,
                         timing_sha256=digest, seconds=12., counters=counters, stats=record | {"frames": 23})
            save_file(candidate / f"whole-{i:02}.json", whole)
        record["frames"] = 23
        # Probe results are taken from independent stored inputs and retain their original shape.
    result = trial.proof_summary(p, {}, "id", candidate)
    h = save_file(candidate / "result.json", result)
    proof = tmp_path / "proof.json"
    manifest = dict(plan_sha256="id", result_sha256=h, optimizer_updates=0, verifier_sha256="independent",
                    selected=choices["method"], channels=result["complete_channels"])
    sig = save_file(proof, manifest)
    assert trial.approval(p, {}, "id", candidate, proof, sig) == choices["method"]
    assert result["complete_channels"] == (400 if ratio > 1.1 else 0)
    changed = save_file(proof, manifest | {"channels": 399})
    with pytest.raises(ValueError):
        trial.approval(p, {}, "id", candidate, proof, changed)

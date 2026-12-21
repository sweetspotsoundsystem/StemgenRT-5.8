"""Check the native file queue against direct indices and a separate file clock."""
import os
from pathlib import Path
import random
import shutil
import subprocess

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "examples" / "native_independent"
GROUPS = (1, 2, 4, 8, 16, 32)
HOP = 128


@pytest.fixture(scope="module")
def clock(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++17 compiler unavailable")
    folder = tmp_path_factory.mktemp("file-deck")
    executable = folder / ("clock.exe" if os.name == "nt" else "clock")
    subprocess.run([compiler, "-std=c++17", "-O2", "-pthread",
                    str(SOURCE / "file_deck_checks.cpp"), "-o", str(executable)],
                   cwd=folder, env={**os.environ, "TMPDIR": str(folder)}, check=True, timeout=100)
    return executable


def execute(clock, *args, lines=()):
    process = subprocess.run([clock, *map(str, args)], cwd=clock.parent,
                             input="".join(" ".join(map(str, line))+"\n" for line in lines),
                             capture_output=True, text=True, timeout=60)
    assert process.returncode == 0, process.stderr
    return [tuple(map(int, line.split())) for line in process.stdout.splitlines()]


@pytest.mark.parametrize("group", GROUPS)
def test_sequence_endpoints(clock, group):
    assert not execute(clock, "sequence", group)


@pytest.mark.parametrize("mode", ("bounds", "concurrent"))
def test_thread_and_bounds(clock, mode):
    assert not execute(clock, mode)


def reference(lines, samples, group, history, lead):
    # An unbounded list of logical hop numbers with a moving read limit.
    # The first output has index -1 and is always discarded.
    length = (samples + HOP - 1) // HOP
    wanted, sent, consumed = lead, 0, 0
    for jobs, *indices in lines:
        for _ in range(jobs):
            if max(0, sent - 1) < min(wanted, length):
                sent += group
        available = max(0, min(length, sent - 1))
        newest, oldest = max(indices), min(indices)
        if oldest < 0 or newest >= length:
            state = 4
        elif oldest < consumed - history:
            state = 2
        elif newest >= wanted or newest - oldest >= history:
            state = 3
        else:
            consumed = max(consumed, newest + 1)
            wanted = consumed + lead
            state = int(newest >= available)
        output = []
        for k in indices:
            output.extend(((k + 2) * 31, (k + 2) * 31 + 15) if state == 0 else (0, 0))
        yield (state, available, *output)


def compare(clock, lines, samples, group, history, lead):
    expected = list(reference(lines, samples, group, history, lead))
    actual = execute(clock, "trace", group, samples, history, lead, lines=lines)
    assert actual == expected
    return [r[0] for r in actual]


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("lead", (1, 8, 23, 32))
@pytest.mark.parametrize("history", (1, 13, 181))
def test_cache_wrap_and_worker_stalls(clock, group, lead, history):
    rng = random.Random(7409 + group * lead + history)
    files = 1341
    lines = []
    for i in range(files + 11):
        # Include arbitrary index order, duplicates, pauses and rejected seeks.
        j = rng.randint(0, 8)
        if j == 0:
            probes = (i - history - 1, i, i - 1, i)
        elif j == 1:
            probes = (i, i + lead + 1, i, i)
        elif j == 2:
            probes = (i, i - history + 1, i, i)
        else:
            probes = (i,) * 4
        lines.append((rng.choice((0, 0, 1, 2, 3)), *probes))
        # Let the playhead advance even after a deliberate invalid probe.
        lines.append((rng.choice((0, 1, 1, 2)), i, i, i, i))
    statuses = compare(clock, lines, files * HOP - 11, group, history, lead)
    assert 0 in statuses and 4 in statuses and 3 in statuses


def motion(move, n):
    start = 620 * HOP
    for k in range(n):
        t = k * HOP
        if move in ("slower", "faster"):
            speed = 23 if move == "slower" else 27
            first = (start + speed*t//25 - 64) // HOP
            last = (start + speed*(t + HOP - 1)//25 + 64) // HOP
            yield first, min(first+1, last), min(first+2, last), last
        elif move == "reverse":
            yield ((start - t - 1)//HOP,) * 4
        else:
            length = 22050 if move == "beat" else 11025
            # Include both ends of a seam and the outgoing crossfade.
            pos = t % length
            first = (start - length + pos)//HOP
            last = (start - length + (pos + HOP - 1) % length)//HOP
            yield first, min(first+1, (start - 1)//HOP), last, start//HOP


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("move", ("slower", "faster", "reverse", "beat", "half_beat"))
def test_playhead_changes_without_advance_notice(clock, group, move):
    lines = [(32, i, i, i, i) for i in range(620)]
    lines += [(32, *indices) for indices in motion(move, 448)]
    status = compare(clock, lines, 1200 * HOP, group, 453, 8)
    assert status == [0] * len(lines)


@pytest.mark.parametrize("group", GROUPS)
def test_seek_needs_new_history(clock, group):
    lines = [(256, i, i, i, i) for i in range(640)]
    lines += [(256, 619, 638, 637, 636), (256, 730, 730, 730, 730), (256, 640, 640, 640, 640)]
    assert compare(clock, lines, 1000 * HOP, group, 20, 8)[-3:] == [2, 3, 0]


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("mode", ("alternating", "early", "late"))
@pytest.mark.parametrize("numerator", (23, 27))
def test_shared_tempo_splices(clock, group, mode, numerator):
    # The selected grains follow deck_tempo. Test the extreme offsets so
    # the queue also sees jumps larger than a steady-speed read would use.
    cue = 620 * HOP
    locations = [cue]
    for k in range(1, 57):
        nominal = cue + (1024 * k * numerator + 12) // 25
        early = mode == "early" or (mode == "alternating" and k % 2 == 1)
        locations.append(nominal - 384 if early else nominal + 384)

    lines = [(32, i, i, i, i) for i in range(620)]
    for t in range(0, 57344, HOP):
        grain, j = divmod(t, 1024)
        start = locations[grain] + j
        prev = locations[grain-1] + 1024 + j if grain else start
        taps = (start//HOP, (start+HOP-1)//HOP, prev//HOP, (prev+HOP-1)//HOP)
        lines.append((32, *taps))
    statuses = compare(clock, lines, 1200 * HOP, group, 16, 8)
    assert statuses == [0] * len(lines)

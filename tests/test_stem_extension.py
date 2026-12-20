"""Check the second pass using synthetic addresses and stereo signals."""
from collections import Counter
import copy

import pytest
import torch

from stemgenrt import stem_extension as task


@pytest.fixture(scope="module")
def catalogue():
    songs, rows = {}, []
    for i in range(1120):
        artist = i % 70
        key = f"{artist}-{(i//70) % (3 if artist < 35 else 2)}"
        song = dict(id=key, artist=artist, frames=10**9)
        songs[key] = song
        donor = i//280*280+(i+1)%280 if i%2 else None
        mode = "fade" if i%4 == 1 else "cut"
        rows.append(dict(id=key, artist=artist, offset=65536+i*155648, donor=donor,
                         view=mode if i%2 else "bass_absent"))
    offsets = [[r["offset"] + 155648*1120*v if v != 3 or i >= 520 else r["offset"]
                for i,r in enumerate(rows)] for v in range(4)]
    order = [[i,i+1] for shard in range(4) for _ in range(4)
             for i in range(280*shard, 280*(shard+1), 2)]
    return dict(warmup_samples=88064, scored_samples=65536, fit_songs=list(songs.values()),
                schedule=rows, visits=dict(offsets=offsets), order=order, forbidden_artists=[],
                held={"example":[dict(artist=71)]}, excluded={k:[] for k in songs})


def test_coverage(catalogue):
    assert task.coverage(catalogue) == dict(artists=70, songs=175, appearances=4480,
                                            distinct=3960, distinct_target_samples=3960*65536)
    assert task.PRE == 176*128 and task.STOP-task.PRE == task.LENGTH-task.STOP == 512*128
    assert task.config()["gradient_hops"] == 520


def test_each_transition_keeps_both_songs_and_the_context(catalogue):
    counts = Counter()
    for step, (i,j) in enumerate(catalogue["order"], 1):
        view = task.address(catalogue, step)
        index = catalogue["schedule"][j]["donor"]
        offsets = catalogue["visits"]["offsets"][((step-1)//140)%4]
        assert view["starts"] == [offsets[k]+22528 for k in (i,j,index)]
        assert view["donor"] == index
        assert view["mode"] == catalogue["schedule"][j]["view"]
        counts[view["mode"]] += 1
    assert counts == {"cut":1120, "fade":1120}


@pytest.mark.parametrize("issue", ["warmup","samples","source","artist","overlap","excluded",
                                    "forbidden","held","first","bounds","count","noninteger"])
def test_bad_coverage(catalogue, issue):
    p = copy.deepcopy(catalogue)
    song = p["fit_songs"][0]
    first = p["schedule"][0]
    if issue == "warmup":
        p["warmup_samples"] -= 128
    if issue == "samples":
        p["scored_samples"] -= 1
    if issue == "source":
        song["artist"] += 1
    if issue == "artist":
        first["artist"] += 1
    if issue == "overlap":
        p["visits"]["offsets"][1][0] = first["offset"]+4096
    if issue == "excluded":
        p["excluded"][song["id"]] = [[first["offset"]+88063, first["offset"]+88064]]
    if issue == "forbidden":
        p["forbidden_artists"].append(song["artist"])
    if issue == "held":
        p["held"]["example"].append(dict(artist=song["artist"]))
    if issue == "first":
        first["offset"] += 4096
    if issue == "bounds":
        song["frames"] = first["offset"] + task.LENGTH + 32767
    if issue == "count":
        p["visits"]["offsets"][1][0] = first["offset"]
    if issue == "noninteger":
        p["visits"]["offsets"][1][0] = float(first["offset"])
    with pytest.raises(ValueError):
        task.coverage(p)


@pytest.mark.parametrize("step", [0, -1, 2241, True, False, 1., "2", None])
def test_invalid_cursor(catalogue, step):
    with pytest.raises(ValueError):
        task.address(catalogue, step)


@pytest.mark.parametrize("issue", ["self","other","duplicate","null","late","missing","bool",
                                    "invalid","donor_artist","base_artist","range","first"])
def test_invalid_partner(catalogue, issue):
    p = copy.deepcopy(catalogue)
    first, second, donor = p["schedule"][:3]
    if issue in ("self","other","null","late","bool"):
        second["donor"] = dict(self=1, other=0, null=None, late=280, bool=True)[issue]
    if issue == "duplicate":
        p["order"][0] = [1,1]
    if issue == "missing":
        second["view"] = "drums_absent"
    if issue == "invalid":
        p["order"][0][1] = 1.
    if issue == "donor_artist":
        donor["artist"] = second["artist"]
    if issue == "base_artist":
        first["artist"] = second["artist"]
    if issue == "range":
        p["order"][0][0] = 280
    if issue == "first":
        first["donor"] = 2
    with pytest.raises(ValueError):
        task.address(p, 1)


@pytest.fixture(scope="module")
def views():
    generator = torch.Generator().manual_seed(708)
    pairs = []
    for _ in range(3):
        t = torch.randn(2,4,2,task.LENGTH,generator=generator)
        x = t.sum(1) + .01*torch.randn(2,2,task.LENGTH,generator=generator)
        # The original target, old mixed transition and unused incoming
        # intervention are inaccessible to the supervised prefix.
        for v in (x,t):
            v[...,task.STOP:] = torch.nan
            if pairs:
                v[1] = torch.nan
        pairs.append((x,t))
    return pairs


@pytest.mark.parametrize("mode", ["cut","fade"])
def test_new_physical_control(views, mode):
    first, second, incoming = views
    data = task.rebuild(*views, mode)
    for i, value in enumerate(data):
        assert value.shape == ((4,2,88064) if i == 0 else (4,4,2,88064))
        assert torch.isfinite(value).all()
        assert torch.equal(value[:2], first[i][...,:88064])
        old, new = (pair[i][0,...,:88064] for pair in (second,incoming))
        assert torch.equal(value[2], old)
        assert torch.equal(value[3,...,:22528], old[...,:22528])
        if mode == "cut":
            boundary = 22528+63
            assert torch.equal(value[3,...,:boundary], old[...,:boundary])
            assert torch.equal(value[3,...,boundary:], new[...,boundary:])
        else:
            assert torch.equal(value[3,...,22528], old[...,22528])
            assert torch.equal(value[3,...,-1], new[...,-1])
            t = torch.arange(65536,dtype=torch.float64)*torch.pi/(2*65535)
            target = old[...,22528:]*t.cos() + new[...,22528:]*t.sin()
            torch.testing.assert_close(value[3,...,22528:].double(), target, rtol=1.e-6, atol=1.5e-6)
    for pair in views:
        assert all(torch.isnan(z[...,task.STOP:]).all() for z in pair)


@pytest.mark.parametrize("mode", ["Cut","",None,0,"full"])
def test_reject_other_trajectories(views, mode):
    with pytest.raises(ValueError):
        task.rebuild(*views, mode)


@pytest.mark.parametrize("position", range(3))
@pytest.mark.parametrize("index", range(2))
@pytest.mark.parametrize("error", ["short","channels","double","grad","inference","view"])
def test_protect_reference_geometry(views, position, index, error):
    rows = [list(pair) for pair in views]
    x = rows[position][index]
    if error == "short":
        x = x[...,:task.STOP]
    if error == "channels":
        x = x[...,:1,:]
    if error == "double":
        x = x.double()
    if error == "grad":
        x = x.detach().requires_grad_(True)
    if error == "inference":
        with torch.inference_mode():
            x = x.clone()
    if error == "view":
        x = x[:1]
    rows[position][index] = x
    with pytest.raises(ValueError):
        task.rebuild(*rows, "cut")


@pytest.mark.parametrize("a", [0., .01, 1., 3.5])
@pytest.mark.parametrize("b", [0., .01, 1., 3.5])
def test_louder_instance(a, b):
    choice = int(b > a)
    task.check_log(choice, [a,b])
    with pytest.raises(ArithmeticError):
        task.check_log(1-choice, [a,b])


@pytest.mark.parametrize("which", [True,False,2,0.,None])
def test_exact_choice_type(which):
    with pytest.raises(ArithmeticError):
        task.check_log(which, [1.,.2])


@pytest.mark.parametrize("values", [[], [0.], [0.,0.,0.], [1,0.], [False,0.], [1.,-1.],
                                    [1.,float("nan")], [float("inf"),0.]])
def test_invalid_powers(values):
    with pytest.raises(ArithmeticError):
        task.check_log(0, values)

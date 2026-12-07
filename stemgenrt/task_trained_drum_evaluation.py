"""Score adapted Drums and both Bass passes against their matched full-song controls."""
import torch

from . import drum_conditioned_bass as cascade, fader_null, reciprocal_training as reciprocal
from . import task_trained_drums as method
from .peer_readout_training import read, save, sha


@torch.inference_mode()
def measure(peers, models, mix, truth, start, gain, device):
    bass = cascade.stream(peers["bass"], mix, device)
    vocals = cascade.stream(peers["vocals"], mix, device)
    gate = cascade.activity(mix, bass, device)[:, None]
    mass = torch.zeros(len(mix), dtype=torch.float64, device=device)
    signal = torch.zeros(len(mix), 4, dtype=torch.float64, device=device)
    scores, closure = {}, {}
    for role, model in [("teacher", peers["drums"]), *models.items()]:
        drums = cascade.stream(model, mix, device)
        second = cascade.stream(peers["bass"], mix - drums, device)
        roles = ("parent", "teacher") if role == "teacher" else (role,)
        for name in roles:
            errors, peak = torch.zeros_like(signal), 0.
            for left in range(start, mix.shape[-1], cascade.BLOCK):
                sl = slice(left, left + cascade.BLOCK)
                m, d, b, v = (x[..., sl].to(device) for x in (mix, drums, bass, vocals))
                if name != "parent":
                    b = b + gain * (gate[..., sl].to(device) * (second[..., sl].to(device) - b))
                targets = torch.stack([truth[s][..., sl].to(device) for s in fader_null.SOURCES], 1).double()
                outputs = torch.stack((d, b, v, m - ((d + b) + v)), 1).double()
                errors += (outputs - targets).square().sum((2, 3))
                peak = max(peak, float((outputs.sum(1) - m).abs().amax()))
                if name == "parent":
                    signal += targets.square().sum((2, 3))
                    mass += m.double().square().sum((1, 2))
            if peak > 2e-6 or not torch.isfinite(errors).all():
                raise ArithmeticError("Invalid native Drums waveform or residual closure")
            scores[name], closure[name] = errors.tolist(), peak
        del drums, second
    return [dict(frames=mix.shape[-1] - start, signal=signal[i].tolist(), mix_energy=float(mass[i]),
                 errors={k: values[i] for k, values in scores.items()}, closure=closure) for i in range(len(mix))]


def assess(p, digest, out, children, label):
    peers = fader_null.peer_models(children)
    device = next(peers.parameters()).device
    end = read(out / "endpoint.json")
    if end["plan_sha256"] != digest or end["device"] != "cuda":
        raise ValueError("Mismatched native Drums scoring endpoint")
    models = {arm: method.load_deployed(p, digest, peers, out / "paired.pt", end["checkpoint_sha256"], arm)["drums"]
              for arm in method.RECIPE.arms}
    def evaluate(mix, truth, start):
        return measure(peers, models, mix, truth, start, p["teacher_gain"], device)
    reciprocal.score_panel(p, digest, out, children, label, device, evaluate)


def report(p, digest, out):
    ep = out / "endpoint.json"
    end = read(ep)
    if end["plan_sha256"] != digest or end["checkpoint_sha256"] != sha(out / "paired.pt"):
        raise ValueError("Native Drums scoring endpoint changed")
    arms = method.RECIPE.arms
    pairs = tuple((arm, control) for arm in arms for control in ("parent", "teacher")) + (("teacher", "parent"), ("cascade", "reference"))
    files, panels, coverage = {}, {}, {}
    for label in ("development", "transfer"):
        docs = []
        for i, item in enumerate(p[label]):
            path = out / label / f"{i:03}.json"
            row = read(path)
            if row["item"] != item or row["plan_sha256"] != digest or row["endpoint_sha256"] != sha(ep) or row["device"] != "cuda:0":
                raise ValueError("Incomplete native Drums catalogue")
            files[label + "/" + path.name] = sha(path)
            docs.append(row)
        panels[label] = {a + "_vs_" + b: reciprocal.summarize(docs, a, b, p["seed"]) for a, b in pairs}
        coverage[label] = dict(songs=len(docs), frames=sum(doc["song"]["frames"] for doc in docs))
    def at_least(table, metric, threshold):
        value = table[metric]["mean"]
        return value is not None and value >= threshold
    criteria = {}
    for arm in arms:
        tab = panels["transfer"][arm + "_vs_teacher"]
        dev = panels["development"][arm + "_vs_teacher"]
        lower = tab["bass"]["ci975"][0]
        criteria[arm] = dict(bass=at_least(tab, "bass", .04) and lower is not None and lower > 0,
                             parent_bass=at_least(panels["transfer"][arm + "_vs_parent"], "bass", .10),
                             development=at_least(dev, "bass", 0), drums=at_least(tab, "drums", -.03),
                             other=at_least(tab, "other", -.03), four=at_least(tab, "four_stems", .01),
                             **{g: at_least(tab, g, -.10) for g in ("solo", "absent", "drum_solo", "drum_absent")})
    passed = {arm: all(row.values()) for arm, row in criteria.items()}
    lower = panels["transfer"]["cascade_vs_reference"]["bass"]["ci95"][0]
    save(out / "result.json", dict(plan_sha256=digest, endpoint_sha256=sha(ep), panels=panels, coverage=coverage,
                                  files=files, qualified_arms=passed, criteria=criteria, qualifies=any(passed.values()),
                                  downstream_benefit=lower is not None and lower > 0, fit_device=end["device"]))
    print("Full-song native Drums results", passed, flush=True)

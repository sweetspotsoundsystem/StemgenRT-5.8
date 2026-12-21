"""Train both stages of the Balanced data comparison on studio references only.

The attention stage starts with a fresh head and the original three workers.
The second stage loads only the final joint EMA from that new run. The old
mixed-catalogue trials supply numeric fingerprints of unchanged cache entries.
Neither their checkpoints nor their audio panels participate in this fit.
"""
import argparse
from collections import Counter
from pathlib import Path

from . import checkpoint, rhythm_frozen, studio_schedule as sampling
from . import stem_attention_remix_training as attention
from . import stem_balance_training as balance, stem_balance_export as export
from . import stem_blends_training as blends
from .peer_readout_training import allowed, read, record_lock, sha

STUDY = "studio-balanced-replacement-v1"
STAGES = ("attention", "balance")
ROLES = ("drums", "bass", "vocals")
TABLE_KEYS = ("fit_songs", "schedule", "order")
COMMON = ("models", "manifest", "training_runtime", "gpu_uuid", "parent_hashes", "warmup_samples",
          "scored_samples", "live_contract", "template", "source_bindings", "protocol", *TABLE_KEYS)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def corpus(table):
    """Both stages use the same first visit, donors, controls and update order."""
    x = sampling.replace(table)
    labels = Counter(line["view"] for line in x["schedule"])
    expected = {a+"_"+kind:70 for a in (*ROLES, "other") for kind in ("absent", "solo")}
    require(labels == expected | {"cut":280, "fade":280}, "Physical views changed")
    require(sum(sampling.unchanged(table, i) for i in range(sampling.N)) == 476,
            "Unexpected number of retained reference passes")
    return x


def config(stage, material):
    require(stage in STAGES, "Unknown studio stage")
    learner = attention if stage == "attention" else balance
    training = learner.TRAINING | dict(songs=143, artists=38)
    if stage == "balance":
        rows = material["schedule"]
        pairs = {tuple(sorted((rows[i]["artist"], rows[j]["artist"]))) for i,j in material["order"]}
        training = training | dict(appearances_per_artist=None, distinct_artist_pairs=len(pairs),
                                   preview_steps=[], preview_artists=0, commercial_reader=None,
                                   require_both_page_replays=False, unchanged_control=None)
    identity = learner.CONFIG | dict(training=training, study=STUDY, stage=stage,
                                      live_contract=balance.LIVE, parent_hashes=attention.data.RELEASE)
    if stage == "balance":
        identity.update(control="published_balanced")
    return identity


def safe_audio(p, tracks, item, length):
    """Explicitly reject custom decoders, injected paths and non-studio roots."""
    row = {k:v for k,v in item.items() if k != "offsets"}
    require(sampling.valid_song(row) and row in p["fit_songs"], "Unexpected recording")
    require(length == sampling.L and all(type(a) is int and a % 4096 == 0 and a >= 65536
            and a+length+32768 <= row["frames"] for a in item["offsets"]), "Bad excerpt")
    track = tracks[row["id"]]
    require(track.root_id == row["root"] and track.effective_frames == row["frames"], "Changed track")
    return rhythm_frozen.read_song(p, tracks, item, length)


def validate_media(p):
    manifest = p["manifest"]
    require(sha(manifest["path"]) == manifest["sha256"], "Changed training inventory")
    doc = read(manifest["path"])
    roots = {v["id"]:Path(v["path"]).resolve(strict=True) for v in doc["roots"]}
    require(len(doc["roots"]) == 2 and set(roots) == set(sampling.ROOTS), "Unexpected dataset")
    require(doc["split"] == "train" and doc["sample_rate"] == 44100 and doc["channels"] == 2,
            "Expected stereo training audio")
    available = {u["track_id"]:u for u in doc["tracks"]}
    require(len(available) == len(doc["tracks"]) and all(v["root_id"] in roots for v in available.values()),
            "Invalid studio manifest")
    for row in p["fit_songs"]:
        require(sampling.valid_song(row), "Only studio references are allowed")
        song = available[row["id"]]
        require((song["root_id"],song["name"],song["effective_frames"]) ==
                (row["root"],row["name"],row["frames"]), "Mismatched training identity")
        require(set(song["files"]) == {"mixture", *ROLES, "other"}, "Missing audio")
        root = roots[row["root"]]
        for file in song["files"].values():
            audio = root/file["path"]
            require(audio.resolve(strict=True) == audio and audio.is_relative_to(root)
                    and audio.stat().st_size == file["bytes"] and len(file["sha256"]) == 64,
                    "Untrusted studio audio")
    # The shared reader checks SHA-256 over every full WAV before extracting cuts.


def check_sources(p):
    require(bool(p["source_bindings"]), "Unbound training source")
    for file,key in p["source_bindings"].items():
        require(Path(file).resolve() == Path(file) and sha(file) == key, "Training source changed")


def check_pages(p, page, rows):
    """Verify unchanged references on both natural and altered stereo inputs."""
    shard = page if p["stage"] == "attention" else page // sampling.visits.VISITS
    first = sampling.visits.PER_SHARD * shard
    require([r["index"] for r in rows] == list(range(first,first+sampling.visits.PER_SHARD)),
            "Incorrect cache index")
    retained = {str(r["index"]):r["sha256"] for r in rows if sampling.unchanged(p["template"],r["index"])}
    require(retained == p["retained"][page], "An unchanged excerpt or transition no longer matches")
    return len(retained)


def identify(p, expected):
    return all(k in p and p[k] == v for k,v in expected.items()) and (
        attention.engine.seal({k:p[k] for k in expected}) == attention.engine.seal(expected))


class FinalOnly:
    """No preview audio or checkpoint selection in this fixed-endpoint comparison."""
    MARKS = ()
    study = STUDY

    @classmethod
    def verify(cls,p,h,out,upto,endpoint=None,*,methods):
        require(p["study"] == cls.study and p["stage"] == "balance" and not p["training"]["preview_steps"]
                and not p["training"]["select_on_preview"] and not p.get("held")
                and methods == balance.PREVIEW and not list(out.glob("trajectory-*.json")),
                "This run allows final-only measurements")
        return []


class StudioTrial(balance.BalanceTrial):
    """Share the sealed two-stage protocol across catalogue comparisons."""
    monitor = FinalOnly
    expected_matches = 476
    common = COMMON
    corpus = staticmethod(corpus)
    config = staticmethod(config)
    validate_media = staticmethod(validate_media)
    reader = staticmethod(safe_audio)
    compare_page = staticmethod(check_pages)
    extra_bindings = ()

    @classmethod
    def expected_count(cls, p):
        return cls.expected_matches * (1 if p["stage"] == "attention" else 4)

    @classmethod
    def attention_page(cls,p,peers,shard):
        cache,rows = attention.data.prepare(p,peers,shard,reader=cls.reader)
        print("Matched cache",shard,cls.compare_page(p,shard,rows),flush=True)
        return cache,rows

    def prepare_page(self,p,h,out,peers,page):
        cache,pin = balance.data.prepare(p,h,out,peers,page,reader=self.reader)
        rows = read(out/f"features-{page}.json")["clips"]
        print("Matched cache",page,self.compare_page(p,page,rows),flush=True)
        return cache,pin

    def update(self,p,peers,cache,systems,step):
        # Reuse the entire Balanced optimizer. Its original first-batch equality
        # test is inapplicable because the input and starting attention changed.
        row = blends.BlendTrial.update(self,p,peers,cache,systems,step)
        balance.task.check_log(step,row["values"]["balance"][9:])
        return row

    @classmethod
    def check_seed(cls,p, path):
        start = path.parent.parent/"attention/experiment-plan.json"
        records = start.parent/"records"
        require(p["seeds"] == {"start":dict(path=str(start),sha256=sha(start))}, "Wrong attention seed")
        q = read(start)
        require(q["stage"] == "attention" and all(q[k] == p[k] for k in cls.common), "Seed is from a different study")
        cls.validate(q,start,sha(start))
        state = cls.endpoint(q, records, sha(start))
        require("joint" in state["ema"], "The warm start requires the joint moving average")
        return {str(t):sha(t) for t in (start,records/"endpoint.json",records/"recovery.pt")}

    @classmethod
    def validate(cls,p, path, h):
        allowed(p)
        require(sha(path) == h and read(path) == p and path.resolve() == path, "Unregistered experiment")
        require(path.name == "experiment-plan.json" and path.parent.name == p["stage"], "Wrong study directory")
        require(p["stop_files"] and not p.get("identity_check_only") and not p.get("held"),
                "No mixed development panels are allowed")
        material = cls.corpus(p["template"])
        identity = cls.config(p["stage"],material)
        require(identify(p,identity) and all(p[k] == material[k] for k in TABLE_KEYS), "Mismatched protocol")
        require(p["warmup_samples"] == 88064 and p["scored_samples"] == 65536, "Changed segment geometry")
        require(tuple(p["models"]) == ROLES and all(x["step"] == 40000 for x in p["models"].values()),
                "Unexpected parent checkpoints")
        require(p["training_runtime"]["device"] == "cuda" and p["fit_device"] == "cuda",
                "The study is CUDA-only")
        inputs = [*p["models"].values(), p["manifest"]]
        inputs.extend(p["references"][key] for key in cls.extra_bindings)
        expected = {x["path"]:x["sha256"] for x in inputs}
        require(len(expected) == len(inputs), "Repeated input path")
        if p["stage"] == "attention":
            require("seeds" not in p and "visits" not in p and len(p["retained"]) == 4,
                    "Expected a fresh attention head")
        else:
            require(p["visits"] == material["visits"] and len(p["retained"]) == 16,
                    "Use all 16 training pages")
            expected.update(cls.check_seed(p, path))
        require(p["input_bindings"] == expected, "Unapproved weights or inventory")
        for name,key in expected.items():
            require(Path(name).resolve() == Path(name) and sha(name) == key, "An input changed")
        check_sources(p)
        cls.validate_media(p)

    @classmethod
    def endpoint(cls,p,out,h):
        tag = p["stage"]
        learner = attention if tag == "attention" else balance
        end = read(out/"endpoint.json")
        state = learner.checked(out/"recovery.pt",end["recovery_sha256"],h)
        expected = p["training"]["replay"]
        require(state["history"] and [r["batch"] for r in state["history"]] == p["order"]
                and end["plan_sha256"] == h and end["parents"] == p["parent_hashes"]
                and end["optimizer_updates"] == p["optimizer_updates"] and state["step"] == 2240
                and end["device"] == "cuda:0" and end["gpu_uuid"] == p["gpu_uuid"]
                and end["logical_state"] == attention.engine.seal(state)
                and end["replays"] == state["replays"] and [t["step"] for t in end["replays"]] == expected
                and end["repeated_updates"] == len(learner.ARMS)*len(expected)
                and end["ema"] == {k:checkpoint.state_sha256(v) for k,v in state["ema"].items()},
                "Invalid final checkpoint")
        if tag == "attention":
            pins = attention.signature(out,h,2240)
            require(all(sha(out/f"before-{r['step']}.pt") == r["checkpoint"] for r in end["replays"]),
                    "Changed attention replay checkpoint")
        else:
            pins = balance.data.inventory(p,h,out,2240)
            require(end["trajectory"] == [] and all(r["after"] == r["repeat"] for r in end["replays"]),
                    "Unexpected checkpoint selection or failed replay")
            for i,row in enumerate(state["history"],1):
                balance.task.check_log(i,row["values"]["balance"][9:])
        require(pins == state["cache"] == end["feature_sha256"], "Invalid audio fingerprint ledger")
        same = sum(cls.compare_page(p,j,read(out/f"features-{j}.json")["clips"]) for j in range(len(p["retained"])))
        require(same == cls.expected_count(p), "Incorrect number of matched inputs")
        return state

    @classmethod
    def fit_stage(cls,path,h):
        p = read(path)
        attention.require_cuda(p)
        rhythm_frozen.configure_gpu(p)
        cls.validate(p,path,h)
        out = path.parent/"records"
        require(out.resolve() == out and not (out/"endpoint.json").exists(), "Sealed or invalid output")
        with record_lock(out/"run.lock"):
            peers = attention.data.load_peers(p)
            if p["stage"] == "attention":
                attention.shards.fit(p,h,out,peers,recipe=attention.RECIPE,prepare=cls.attention_page)
            else:
                cls().fit(p,h,out,peers,trajectory=cls.monitor)
            attention.require_cuda(p)
            attention.data.verify_parents(peers)
            cls.endpoint(p,out,h)
            check_sources(p)
            attention.require_cuda(p)

    @classmethod
    def assembled(cls,path,h,endpoint_digest):
        p = read(path)
        out = path.parent/"records"
        require(p["stage"] == "balance" and sha(out/"endpoint.json") == endpoint_digest, "Wrong endpoint")
        cls.validate(p,path,h)
        state = cls.endpoint(p,out,h)
        peers = {name:checkpoint.load_model(v["path"],expected_sha256=v["sha256"],role="ema",device="cpu")
                 for name,v in p["models"].items()}
        balance.core.data.verify_parents(peers)
        start = balance.core.seed_head(p,"start","cpu")
        return export.build(peers,start,state["ema"],"balance")

    @classmethod
    def cli(cls, description):
        parser = argparse.ArgumentParser(description=description)
        parser.add_argument("task",choices=["check","fit","export"])
        parser.add_argument("--plan",type=Path,required=True)
        parser.add_argument("--sha256",required=True)
        parser.add_argument("--endpoint-sha256")
        parser.add_argument("--output",type=Path)
        args = parser.parse_args()
        path,h = args.plan.absolute(),args.sha256
        if args.task == "check":
            cls.validate(read(path),path,h)
        elif args.task == "fit":
            cls.fit_stage(path,h)
        else:
            require(args.output is not None and not args.output.exists() and args.endpoint_sha256, "Set a fresh output")
            model = cls.assembled(path,h,args.endpoint_sha256)
            print(export.export_fp32(model,args.output))


# Preserve the public studio-only entry points and the strict studio reader.
check_seed = StudioTrial.check_seed
validate = StudioTrial.validate
attention_page = StudioTrial.attention_page
endpoint = StudioTrial.endpoint
fit = StudioTrial.fit_stage
assembled = StudioTrial.assembled


def main():
    StudioTrial.cli(__doc__)


if __name__ == "__main__":
    main()

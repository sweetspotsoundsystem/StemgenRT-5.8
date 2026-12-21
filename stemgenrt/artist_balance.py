"""Compare 32 and 128 commercial artists with the same Balanced training budget."""
from collections import defaultdict
from pathlib import Path
import hashlib
import os
import tempfile

import numpy as np
import torch

from . import artist_catalogue as catalogue, artist_schedule as schedule
from . import studio_balance as studio
from .peer_readout_training import allowed, read, sha
from .studio_balance import require

STUDY = "balanced-artist-breadth-v1"
ROLE_ORDER = catalogue.stems.ROLES
LENGTH = schedule.visits.LENGTH
MATCHES = 613
STAGES, TABLE_KEYS = studio.STAGES, studio.TABLE_KEYS


def corpus(table):
    material = schedule.build(table)
    count = sum(schedule.studio.unchanged(table, i) for i in range(schedule.visits.ANCHORS))
    require(count == MATCHES, "Expected the original Balanced transition layout")
    return material


def config(stage, material):
    result = studio.config(stage, material)
    result["study"] = STUDY
    result["training"].update(songs=271, artists=166, commercial_songs=128, studio_songs=143,
                              commercial_reader="verified-native-cuts-v1")
    return result


def offsets(material):
    """Return all distinct commercial excerpts, including first visits."""
    groups = defaultdict(set)
    keys = {s["id"] for s in material["fit_songs"] if schedule.commercial(s)}
    for i, r in enumerate(material["schedule"]):
        if r["id"] in keys:
            groups[r["id"]].update(row[i] for row in material["visits"]["offsets"])
    return dict(groups)


def recording(item, length, proof):
    source = Path(item["path"])
    require(length == LENGTH and source.is_absolute() and source.resolve(strict=True) == source
            and source.stat().st_size == proof["bytes"] and item["source_sha256"] == proof["source"]
            and item["mixture_fingerprint"] == proof["fingerprint"]
            and set(item["stream_frames"]) == set(ROLE_ORDER)
            and min(item["stream_frames"].values()) == item["frames"] >= 120*44100,
            "Changed commercial source")
    times = item["offsets"]
    require(isinstance(times, list) and times and len(set(times)) == len(times)
            and all(type(i) is int and i >= 65536 and i % 4096 == 0 and i+length+32768 <= item["frames"]
                    and str(i) in proof["cuts"] for i in times), "Unregistered commercial excerpt")


def validate_media(p):
    studio.validate_media(p | {"fit_songs":[s for s in p["fit_songs"] if not schedule.commercial(s)]})
    files = p["references"]
    require(set(files) == {"original", "earlier", "enrollment"}, "Incomplete training provenance")
    for entry in files.values():
        path = Path(entry["path"])
        require(path.resolve(strict=True) == path and sha(path) == entry["sha256"], "Changed training provenance")
    ref, prior, evidence = (read(files[k]["path"]) for k in ("original","earlier","enrollment"))
    require(ref["schedule_source"] == files["earlier"] and ref["manifest"] == p["manifest"]
            and p["models"] == ref["models"] and p["seed"] == ref["seed"], "Changed control")
    table = schedule.table_from_reference(ref, prior, evidence["additional"])
    require(table == p["template"] and p["audio"] == evidence["proofs"], "Changed training addresses")
    selected = offsets(corpus(table))
    require(set(selected) == set(p["audio"]), "Incomplete training proofs")
    require(len(set(u["source"] for u in p["audio"].values())) == 128, "Duplicate input bytes")
    for row in p["fit_songs"]:
        if not schedule.commercial(row):
            continue
        uid = row["id"]
        proof = p["audio"][uid]
        recording(row | dict(offsets=sorted(selected[uid])), LENGTH, proof)
        require(set(proof["cuts"]) == set(map(str,selected[uid])) and
                all(type(x) is str and len(x) == 64 and set(x) <= set("0123456789abcdef")
                    for x in proof["cuts"].values()), "Invalid cut evidence")
    if p["cache_dir"] is not None:
        folder = Path(p["cache_dir"])
        require(folder.resolve() == folder and folder.name == "commercial-cuts", "Untrusted cache path")


def load_cut(file, expected):
    """Use only bit-identical samples from the authenticated full decode."""
    require(file.is_file() and file.resolve() == file and file.stat().st_size == len(ROLE_ORDER)*2*LENGTH*4,
            "Bad commercial cut")
    raw = file.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, "Changed commercial cut")
    values = np.frombuffer(raw, dtype="<f4").reshape(len(ROLE_ORDER),2,LENGTH).copy()
    return {key:torch.from_numpy(values[i]) for i,key in enumerate(ROLE_ORDER)}


def training_audio(p, tracks, item, length):
    """Read a studio WAV or a verified native stereo mixture and its four reference streams."""
    if not schedule.commercial(item):
        return studio.safe_audio(p,tracks,item,length)
    row = {k:v for k,v in item.items() if k != "offsets"}
    require(row in p["fit_songs"], "Unapproved commercial recording")
    proof = p["audio"][item["id"]]
    recording(item, length, proof)
    hashes = [proof["cuts"][str(i)] for i in item["offsets"]]
    paths = [] if not p["cache_dir"] else [Path(p["cache_dir"])/(key+".f32") for key in hashes]
    if paths and all(f.exists() for f in paths):
        return [load_cut(path, key) for path,key in zip(paths,hashes,strict=True)]
    cuts = studio.balance.training_audio(p,tracks,item,length)
    require([catalogue.digest(cut) for cut in cuts] == hashes, "Crop differs from the full decode")
    return cuts


def prefetch(p):
    """Optional local cache, built before training. Reconstruction never replaces the mix."""
    folder = Path(p["cache_dir"])
    require(folder.resolve(strict=True) == folder and folder.name == "commercial-cuts", "Bad cache directory")
    for row in p["fit_songs"]:
        if not schedule.commercial(row):
            continue
        allowed(p)
        proof = p["audio"][row["id"]]["cuts"]
        wanted = sorted(int(i) for i,key in proof.items() if not (folder/(key+".f32")).exists())
        if wanted:
            item = row | dict(offsets=wanted)
            clips = training_audio(p | dict(cache_dir=None), {}, item, LENGTH)
            for i,clip in zip(wanted,clips,strict=True):
                target = folder/(proof[str(i)]+".f32")
                if not target.exists():
                    with tempfile.NamedTemporaryFile(dir=folder) as stream:
                        for role in ROLE_ORDER:
                            stream.write(clip[role].contiguous().numpy().astype("<f4", copy=False).tobytes())
                        stream.flush()
                        os.fsync(stream.fileno())
                        os.link(stream.name, target)
        for key in proof.values():
            load_cut(folder/(key+".f32"),key)


class FinalOnly(studio.FinalOnly):
    study = STUDY


class ArtistTrial(studio.StudioTrial):
    monitor = FinalOnly
    expected_matches = MATCHES
    extra_bindings = ("original", "earlier", "enrollment")
    common = studio.COMMON + ("references", "audio", "cache_dir")
    corpus = staticmethod(corpus)
    config = staticmethod(config)
    validate_media = staticmethod(validate_media)
    reader = staticmethod(training_audio)


check_seed = ArtistTrial.check_seed
validate = ArtistTrial.validate
endpoint = ArtistTrial.endpoint
fit = ArtistTrial.fit_stage
assembled = ArtistTrial.assembled


if __name__ == "__main__":
    ArtistTrial.cli(__doc__)

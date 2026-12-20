"""Select distinct commercial artists from a frozen Native Instruments container inventory."""
from collections import Counter
from difflib import SequenceMatcher
import hashlib
from pathlib import Path
import re
import subprocess
import unicodedata

from .ni_stem_audio import decode
from .peer_readout_training import read, save, sha


def key(v):
    return "".join(c for c in unicodedata.normalize("NFKD", v).casefold().replace("_", " ") if c.isalnum())


def artist_key(v):
    return key(re.sub(r"^the[ _]+", "", v, flags=re.I))


def related(a, b):
    if a == b:
        return True
    if min(len(a),len(b)) < 6:
        return False
    if a in b or b in a:
        return True
    if min(len(a),len(b))/max(len(a),len(b)) < .78:
        return False
    return SequenceMatcher(None,a,b,autojunk=False).ratio() >= .88


def fingerprint(path):
    raw = subprocess.run(["ffmpeg","-v","error","-nostdin","-threads","1","-i",str(path),"-map","0:a:0",
                          "-t","120","-f","chromaprint","-fp_format","raw","-"],check=True,capture_output=True,timeout=300).stdout
    if len(raw) < 100:
        raise ValueError("Too few mixture fingerprint landmarks")
    return hashlib.sha256(raw).hexdigest()


def rank(inventory, seed):
    return sorted(inventory, key=lambda uid: hashlib.sha256((seed+" "+uid).encode()).hexdigest())


def reference_vocal_fraction(voice, mixture):
    """Compute the full stereo vocal energy fraction from aligned, unscaled reference stems."""
    if voice.ndim!=2 or voice.shape[0]!=2 or voice.shape!=mixture.shape or voice.shape[-1]<1:
        raise ValueError("Expected nonempty, equally long stereo reference streams")
    voice_energy=backing_energy=0.
    for at in range(0,voice.shape[-1],262144):
        sl=slice(at,at+262144)
        v=voice[...,sl].double()
        background=mixture[...,sl].double()-v
        voice_energy+=v.square().sum().item()
        backing_energy+=background.square().sum().item()
    total=voice_energy+backing_energy
    return voice_energy/total if total>0 else 0.


def level_strata(songs):
    if not songs or len({v["id"] for v in songs})!=len(songs) or any(not 0<=v["reference_vocal_fraction"]<=1 for v in songs):
        raise ValueError("Require distinct records with measured reference vocal levels")
    order=sorted(songs,key=lambda v:(v["reference_vocal_fraction"],v["id"]))
    lower={v["id"] for v in order[:len(songs)//2]}
    return [v|{"root":"lower_vocal_level" if v["id"] in lower else "higher_vocal_level"} for v in songs]


def select(inventory, ordered, excluded, folder, warmup, scored, check_stop, *, target=96, reference_levels=False):
    """Inspect source bytes in fixed rank order. Save decoded lengths for safe resume."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    used = {k: set(v) for k,v in excluded.items()}
    decisions, songs = {}, []
    for uid in ordered:
        check_stop()
        if len(songs) == target:
            break
        row = inventory[uid]
        if row.get("roles") != ["vocal_candidate"] or row.get("probe_problems") or not row.get("source_path") or row.get("duration_seconds",0) < 120:
            decisions[uid] = "activity or technical screen"
            continue
        meta = row["metadata"]
        names = (artist_key(row["artist_key"]), artist_key(meta["artist"]))
        title = key(meta["title"])
        isrc = (meta.get("isrc") or "").strip().upper()
        if uid in used["ids"] or not all(names) or not title or title in used["titles"] or isrc and isrc in used["isrcs"]:
            decisions[uid] = "previous or ambiguous recording identity"
            continue
        if any(related(candidate, prior) for candidate in names for prior in used["artists"]):
            decisions[uid] = "previous artist or related name"
            continue
        original = Path(row["source_path"])
        record = folder/(uid+".json")
        if original.stat().st_size != row["source_size"]:
            raise ValueError("Changed catalogue file size")
        digest = sha(original)
        if record.exists():
            probe = read(record)
            if probe["uid"] != uid or probe["source_sha256"] != digest:
                raise ValueError("Changed cached container identity")
        else:
            probe = dict(uid=uid, source_sha256=digest, mixture_fingerprint=fingerprint(original))
        fp = probe["mixture_fingerprint"]
        if digest in used["hashes"] or fp in used["fingerprints"]:
            decisions[uid] = "duplicate or previous audio"
            if not record.exists():
                save(record,probe)
            continue
        if "technical_exclusion" in probe:
            decisions[uid] = probe["technical_exclusion"]
            continue
        if "stream_frames" not in probe or reference_levels and "reference_vocal_fraction" not in probe:
            try:
                wav, lengths = decode(original, digest)
            except (ValueError, subprocess.CalledProcessError) as exc:
                if isinstance(exc, ValueError) and str(exc) not in ("Expected five stereo 44.1 kHz ALAC streams in NI order",
                                                                    "Incomplete stereo PCM stream"):
                    raise
                probe["technical_exclusion"] = "invalid original stream geometry or decode"
                save(record,probe)
                decisions[uid] = probe["technical_exclusion"]
                continue
            if reference_levels:
                probe["reference_vocal_fraction"]=reference_vocal_fraction(wav["vocals"],wav["mixture"])
            del wav
            probe["stream_frames"] = lengths
            save(record,probe)
        n = min(probe["stream_frames"].values())
        available = n-warmup-scored
        if n < 120*44100 or available <= 0:
            decisions[uid] = "insufficient decoded length"
            continue
        offsets = [(i*available//3)//128*128 for i in (1,2)]
        songs.append(dict(id=uid, artist=names[0], title=title, root="vocal_rich", frames=n, offsets=offsets, path=str(original),
                          source_sha256=digest, mixture_fingerprint=fp, stream_frames=probe["stream_frames"]))
        if reference_levels:songs[-1]["reference_vocal_fraction"]=probe["reference_vocal_fraction"]
        used["ids"].add(uid)
        used["artists"].update(names)
        used["titles"].add(title)
        used["hashes"].add(digest)
        used["fingerprints"].add(fp)
        if isrc:
            used["isrcs"].add(isrc)
        print("Selected prospective artist",len(songs),uid,flush=True)
    if len({s["artist"] for s in songs}) != len(songs):
        raise ValueError("Duplicate prospective artist")
    return dict(songs=songs, skipped=decisions, coverage=dict(Counter(x["root"] for x in songs)), quota=target)

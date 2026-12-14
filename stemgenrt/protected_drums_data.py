"""Create an artist-disjoint transfer check for both frozen streaming studies."""
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import specialist_exchange_data as base
from . import mask_competition_data as masks
from .peer_readout_training import read, sha
from .rhythm_measurements import ROLES

SEED = 2026121427
PANELS = ("studio","commercial","transfer_studio","transfer_commercial")
SIZES = dict(zip(PANELS,(40,64,53,56),strict=True))
ROOTS = dict(studio={"moisesdb_train":14,"musdb18hq_train":26},
        commercial={"lower_vocal_level":32,"higher_vocal_level":32},
        transfer_studio={"moisesdb":12,"musdb18hq":41},
        transfer_commercial={"vocal_rich":48,"instrumental":8})
LENGTH = base.LENGTH


def positions(record,reserved):
    """Select a complete cut in each half using metadata only, including pre-roll."""
    n = record["frames"]
    anchor = record.get("rank") or record["source_sha256"]
    def rank(at):
        return hashlib.sha256(f"{SEED}|{anchor}|{at}".encode()).digest()
    addresses = []
    for lo,hi in ((65536,n//2),(n//2,n-32768)):
        legal = [i for i in range(((lo+4095)//4096)*4096,hi-LENGTH+1,4096)
                 if all(i>=b or i+LENGTH<=a for a,b in reserved)]
        if not legal:
            raise ValueError("Missing fresh transfer passage")
        addresses.append(min(legal,key=rank))
    return addresses


def transfer(studio,commercial,earlier):
    if len(earlier)!=len(studio):
        raise ValueError("Missing prior studio addresses")
    result = {"transfer_studio":[],"transfer_commercial":[]}
    for item,used in zip(studio,earlier,strict=True):
        reserved = [(t,t+311296) for t in item["offsets"]]+[(t,t+220544) for t in used]
        if len(reserved)!=6:
            raise ValueError("Incomplete studio exclusions")
        result["transfer_studio"].append(item|dict(offsets=positions(item,reserved)))
    for item in commercial:
        reserved = [(t,t+264576) for t in item["offsets"]]
        if len(reserved)!=2:
            raise ValueError("Incomplete commercial exclusions")
        result["transfer_commercial"].append(item|dict(offsets=positions(item,reserved)))
    return result


def fingerprints(items):
    return {x["mixture_fingerprint"] for x in items if "mixture_fingerprint" in x}


def titles(items):
    return {base.key(r.get("title") or r["name"].split(" - ",1)[-1]) for r in items}


def verify_people(previous,new):
    artists = lambda items:{base.key(r["artist"]) for r in items}
    if (len(new)!=109 or len(artists(new))!=109 or artists(previous)&artists(new)
            or titles(previous)&titles(new) or fingerprints(previous)&fingerprints(new)):
        raise ValueError("Transfer recordings overlap by artist, title or fingerprint")


def assign(held):
    """Use the original pairs. For an odd stratum leave only the last ranked artist unpaired."""
    groups = masks.pairs({k:held[k] for k in PANELS[:2]})
    for k in PANELS[2:]:
        groups[k] = []
        for root in ROOTS[k]:
            ids = [i for i,row in enumerate(held[k]) if row["root"]==root]
            order = sorted(ids,key=lambda i:hashlib.sha256(
                           f"{SEED}|{k}|{held[k][i]['artist']}".encode()).digest())
            groups[k].extend(dict(root=root,artists=[a,b]) for a,b in zip(order[::2],order[1::2]))
    return groups


def bound(plan,reference):
    path = reference["path"]
    if reference["sha256"]!=plan["input_bindings"].get(path) or sha(path)!=reference["sha256"]:
        raise ValueError("Changed or unbound transfer metadata")
    return read(path)


def protocol(band,mask,studio,commercial,earlier,reserved):
    if (band["held"]!=mask["held"] or band["fit_songs"]!=mask["fit_songs"]
            or band["models"]!=mask["models"] or band["parent_hashes"]!=mask["parent_hashes"]
            or band["parent_hashes"]!=base.RELEASE or len(reserved)!=19):
        raise ValueError("Unmatched parents or artist inventories")
    new = transfer(studio,commercial,earlier)
    prior = [*band["fit_songs"],*band["held"]["studio"],*band["held"]["commercial"],*reserved]
    verify_people(prior,sum(new.values(),[]))
    held = band["held"]|new
    if (tuple(held)!=PANELS or any(Counter(t["root"] for t in held[k])!=ROOTS[k] for k in PANELS)
            or len({base.key(r["artist"]) for rows in held.values() for r in rows})!=sum(SIZES.values())):
        raise ValueError("Incorrect strata or repeated artists")
    source = band["manifest"]
    if sha(source["path"])!=source["sha256"]:
        raise ValueError("Studio manifest changed")
    lengths = {t["track_id"]:t["effective_frames"] for t in read(source["path"])["tracks"]}
    for rows in held.values():
        for row in rows:
            frames = row["frames"] if "frames" in row else lengths[row["id"]]
            a,b = sorted(row["offsets"])
            if a<0 or a%128 or b%128 or b-a<LENGTH or b+LENGTH>frames:
                raise ValueError("Overlapping or misaligned cuts")
    pairs = assign(held)
    if any(pairs[k]!=mask["pairs"][k] for k in mask["pairs"]):
        raise ValueError("Development pairing changed")
    return dict(held=held,pairs=pairs,**{k:band[k] for k in ("manifest","models","warmup_samples",
           "scored_samples","allocation","training_runtime","gpu_uuid","parent_hashes")})


def catalogue(p,training,reserved):
    """Compare file hashes across all fitting, development, reserve and transfer items."""
    tracks = base.corpus.tracks(p)
    past = base.inputs([*training,*reserved],tracks)
    development = base.inputs([*p["held"]["studio"],*p["held"]["commercial"]],tracks)
    transfer = base.inputs(p["held"]["transfer_commercial"],tracks)
    for entry in p["held"]["transfer_studio"]:
        if set(entry["files"])!={"mixture",*ROLES}:
            raise ValueError("Missing isolated source")
        for file in entry["files"].values():
            if not Path(file["path"]).is_absolute() or file["path"] in transfer:
                raise ValueError("Repeated or relative file")
            transfer[file["path"]] = file["sha256"]
    if (len(set(transfer.values()))!=321 or len(set(development.values()))!=264
            or set(transfer.values())&set((past|development).values()) or set(development.values())&set(past.values())
            or set(past)&set(development) or set(transfer)&set(past|development)):
        raise ValueError("Incorrect recording hashes or overlap with fitting material")
    return development|transfer


def validate(p):
    band,mask = (bound(p,p["trained"][k]["plan"]) for k in ("bands","masks"))
    studio,commercial,earlier,reserved = (bound(p,p["catalogues"][k]) for k in (
        "studio","commercial","earlier","reserved"))
    expected = protocol(band,mask,studio["assessments"]["external"]["songs"],commercial["songs"],
                        earlier["offsets"],reserved["songs"])
    if any(p[k]!=v for k,v in expected.items()):
        raise ValueError("The source panel or one of its offsets changed")
    files = catalogue(p,band["fit_songs"],reserved["songs"])
    for item in (*p["models"].values(),p["manifest"]):
        files[item["path"]] = item["sha256"]
    if any(p["input_bindings"].get(f)!=h for f,h in files.items()):
        raise ValueError("Unbound recording or model")


def audio(p,tracks,panel,item):
    if panel!="transfer_studio":
        return base.rhythm_frozen.read_song(p,tracks,item,LENGTH)
    import soundfile as sf
    cuts = [{},{}]
    for key,source in item["files"].items():
        if sha(source["path"])!=source["sha256"]:
            raise ValueError("Changed studio source")
        with sf.SoundFile(source["path"]) as handle:
            if (handle.samplerate!=44100 or handle.channels!=2 or len(handle)!=source["frames"]
                    or handle.subtype!=source["subtype"] or len(handle)<item["frames"]):
                raise ValueError("Incorrect recording layout")
            for result,offset in zip(cuts,item["offsets"],strict=True):
                handle.seek(offset)
                samples = handle.read(LENGTH,dtype="float32",always_2d=True)
                if samples.shape!=(LENGTH,2) or not np.isfinite(samples).all():
                    raise ValueError("Incomplete studio passage")
                result[key] = torch.from_numpy(np.ascontiguousarray(samples.T))
    return cuts

"""Artist-disjoint data, causal feature cache, and physical source interventions."""
import hashlib
import unicodedata
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from . import checkpoint, feasible_rhythm_data as corpus, rhythm_frozen
from . import specialist_exchange as link, specialist_exchange_stream as stream
from .peer_readout_training import allowed, read, sha
from .perpendicular_bass_training import require_cuda
from .rhythm_measurements import KINDS, ROLES, intervention

DEVICE = torch.device("cuda:0")
WARM, SAMPLES, LENGTH = corpus.WARM, corpus.SCORED, corpus.LENGTH
HOP, BLOCK = link.HOP, 32768
RELEASE = {
    "drums":"923701361e50db8418e1b9e17f5b3f1728857e1707024ca1c3820d459f708cf6",
    "bass":"5973ee18cc9d808f28879aaaa2f9b443dd43fd6e803139ff0a2affecce2b0a43",
    "vocals":"8cc9049fcd80875249e2d1e9b116397eb7f218897a9598d8d6166f09371b744e",
}
RECIPE = "013f9a4aa277b2fcbef0816cfa9779a637d24bc9b8d59c13a594fd0427c15cb9"
CORE = ("models","manifest","fit_songs","schedule","order","forbidden_artists","excluded","held",
        "training_runtime","gpu_uuid","allocation","warmup_samples","scored_samples")
PANELS = ("studio","commercial")


def key(name):
    value = "".join(x for x in unicodedata.normalize("NFKD",name).casefold() if x.isalnum())
    if not value:
        raise ValueError("An artist identifier is empty")
    return value


def disjoint(fit,test):
    a,b = ({key(t["artist"]) for t in group} for group in (fit,test))
    if a&b or {t["id"] for t in fit}&{t["id"] for t in test}:
        raise ValueError("Artist or recording overlap")
    return len(a),len(b)


def inputs(items,tracks):
    result = {}
    for item in items:
        if "path" in item:
            files = [(item["path"],item["source_sha256"])]
        else:
            track = tracks[item["id"]]
            rhythm_frozen.check_track(track,item)
            if set(track.files)!={"mixture",*ROLES}:
                raise ValueError("Incomplete source recording")
            files = [(str(v.path),v.sha256) for v in track.files.values()]
        for path,digest in files:
            if not Path(path).is_absolute() or result.setdefault(path,digest)!=digest:
                raise ValueError("Missing or conflicting absolute source address")
    return result


def catalogue(p):
    """Bind every recording that supplies a training or scoring sample."""
    ids = {v["id"] for v in p["schedule"]}
    selected = [s for s in p["fit_songs"] if s["id"] in ids]
    held = [r for k in PANELS for r in p["held"][k]]
    if (len(selected)!=97 or len(ids)!=97 or len(held)!=104 or disjoint(selected,held)!=(70,104)
            or [len(p["held"][name]) for name in PANELS]!=[40,64]
            or any(len(x["offsets"])!=2 for x in held)):
        raise ValueError("Changed membership")
    tracks = corpus.tracks(p)
    a,b = (inputs(x,tracks) for x in (selected,held))
    if (len(set(a.values()))!=357 or len(set(b.values()))!=264 or set(a)&set(b)
            or set(a.values())&set(b.values())):
        raise ValueError("A source file appeared in both groups or coverage changed")
    return a|b


def validate(p):
    ref = p["schedule_source"]
    if (sha(ref["path"])!=RECIPE or ref["sha256"]!=RECIPE
            or p["input_bindings"].get(ref["path"])!=RECIPE):
        raise ValueError("Different training reference")
    prior = read(ref["path"])
    if (any(prior[k]!=p[k] for k in CORE) or p["parent_hashes"]!=RELEASE
            or p["warmup_samples"]!=WARM or p["scored_samples"]!=SAMPLES
            or p["schedule"]!=corpus.schedule(p["fit_songs"],set(p["forbidden_artists"]),p["excluded"])
            or len(p["schedule"])!=280 or Counter(x["guard"] for x in p["schedule"])!={k:35 for k in KINDS[1:]}
            or p["order"]!=corpus.order(p["schedule"]) or len(p["order"])!=1120):
        raise ValueError("Unregistered training or score addresses")
    files = catalogue(p)
    for item in (*p["models"].values(),p["manifest"]):
        files[item["path"]] = item["sha256"]
    if any(p["input_bindings"].get(file)!=value for file,value in files.items()):
        raise ValueError("Unbound source or model")
    allowed(p)


def verify_parents(peers):
    stream.verify(peers)
    if {k:checkpoint.state_sha256(m.state_dict()) for k,m in peers.items()}!=RELEASE:
        raise ValueError("A frozen specialist changed")


def load_peers(p):
    require_cuda(p)
    peers = corpus.parent_models(p)
    verify_parents(peers)
    return peers


def example(media,kinds):
    if (not kinds or len(set(kinds))!=len(kinds) or set(media)!={"mixture",*ROLES}
            or any(x.shape!=(2,LENGTH) or x.device.type!="cpu" or x.dtype!=torch.float32
                   or not torch.isfinite(x).all() for x in media.values())):
        raise ValueError("Incorrect physical recording")
    pairs = [intervention(media,k) for k in kinds]
    return tuple(torch.stack(t) for t in zip(*pairs,strict=True))


def _capture(peers,dry,refs,start,guard,*,observe=None):
    """Retain one overlap frame and, if available, the preceding message.

    The first scored sample is emitted one hop after start. The preceding
    synthesis tail comes from the frame ending at start+128. Its messages
    must therefore include the frame ending at start.
    """
    n = dry.shape[-1]
    batch = dry.shape[0]
    if (type(start) is not int or start<0 or start%HOP or not start<n or n%HOP
            or dry.shape!=(batch,2,n) or refs.shape!=(batch,4,2,n) or batch<1
            or any(x.dtype!=torch.float32 or x.device!=dry.device or x.requires_grad for x in (dry,refs))):
        raise ValueError("Wrong crop or alignment")
    padded = F.pad(dry,(0,HOP))
    state = stream.begin(peers,batch)
    parts = [[],[],[],[],[]]
    extra = []
    first = start//HOP
    keep = max(0,first-1)
    for left in range(0,n+HOP,BLOCK):
        guard()
        x = padded[...,left:left+BLOCK]
        if observe is None:
            bands,spectrum,wave,state = stream.analyze(peers,x,state)
        else:
            bands,spectrum,wave,state,long = stream.analyze(peers,x,state,return_long=True)
        past = left//HOP
        h = max(0,keep-past)
        s = max(0,first-past)
        if h<bands[0].size(1):
            for i,z in enumerate(bands):
                parts[i].append(z[:,h:])
        if s<spectrum.size(2):
            parts[3].append(spectrum[:,:,s:])
            parts[4].append(wave[...,HOP*s:])
            if observe is not None:
                extra.append(observe(spectrum[:,:,s:],long[:,:,s:]))
    rows = [torch.cat(v,dim=axis).contiguous() for v,axis in zip(parts,(1,1,1,2,2),strict=True)]
    if observe is not None:
        rows.append(torch.cat(extra,dim=1).contiguous())
    rows.extend((dry[...,start:].clone(memory_format=torch.contiguous_format),
                 refs[...,start:].clone(memory_format=torch.contiguous_format)))
    return tuple(rows)


@torch.no_grad()
def capture(p,peers,dry,refs,start=WARM):
    require_cuda(p)
    if torch.is_inference_mode_enabled() or dry.device!=DEVICE or refs.device!=DEVICE:
        raise ValueError("Training and scored caches require ordinary CUDA storage")
    rows = _capture(peers,dry,refs,start,lambda:require_cuda(p))
    check(rows,dry.shape[0],dry.shape[-1]-start,bool(start))
    return rows


def check(rows,batch,frames,preceding):
    steps = frames//HOP+1
    shapes = [(batch,steps+int(preceding),k,w) for k,w in zip(link.BANDS,link.WIDTHS)]
    shapes.extend([(batch,2,steps,513),(batch,2,frames+HOP),(batch,2,frames),(batch,4,2,frames)])
    if (len(rows)!=7 or frames<=0 or frames%HOP or batch<1 or
            any(t.shape!=s or t.device!=DEVICE or t.requires_grad or t.is_inference() or not t.is_contiguous()
                or t.dtype!=(torch.complex64 if i==3 else torch.float32) or not torch.isfinite(t).all()
                for i,(t,s) in enumerate(zip(rows,shapes,strict=True)))):
        raise ArithmeticError("Invalid CUDA feature record")


def predict(peers,rows,adapter=None,*,batched_grad=False):
    """The previous arm shifts messages before discarding the extra context frame."""
    bands,spectrum,wave,dry = rows[:3],rows[3],rows[4],rows[5]
    if adapter is not None:
        bands,_ = adapter(bands,adapter.initial(dry.shape[0]))
    nsteps = spectrum.size(2)
    if any(x.size(1) not in (nsteps,nsteps+1) for x in bands):
        raise ValueError("The cached context is incomplete")
    selected = tuple(t[:,-nsteps:] for t in bands)
    zeros = dry.new_zeros((dry.size(0),1,2,HOP))
    out,_ = stream.decode(peers,selected,spectrum,wave,(zeros,)*3,batched_grad=batched_grad)
    return stream.combine(dry,[t[...,HOP:] for t in out])


def digest(rows):
    h = hashlib.sha256()
    for x in rows:
        h.update(str((tuple(x.shape),x.dtype)).encode())
        h.update(x.detach().contiguous().cpu().numpy())
    return h.hexdigest()


def prepare(p,peers):
    require_cuda(p)
    tracks = corpus.tracks(p)
    songs = {s["id"]:s for s in p["fit_songs"]}
    grouped = {}
    for idx,row in enumerate(p["schedule"]):
        grouped.setdefault(row["id"],[]).append((idx,row))
    cache,receipts = [None]*len(p["schedule"]),[None]*len(p["schedule"])
    for j,(song,items) in enumerate(grouped.items(),1):
        require_cuda(p)
        desc = songs[song]|dict(offsets=[v["offset"] for _,v in items])
        cuts = rhythm_frozen.read_song(p,tracks,desc,LENGTH)
        for material,(idx,address) in zip(cuts,items,strict=True):
            require_cuda(p)
            if cache[idx] is not None or desc["artist"]!=address["artist"]:
                raise ArithmeticError("Duplicated example or wrong artist")
            items_gpu = [t.to(DEVICE) for t in example(material,("natural",address["guard"]))]
            rows = capture(p,peers,*items_gpu)
            cache[idx] = rows
            receipts[idx] = dict(index=idx,sha256=digest(rows))
        print("Frozen features",j,len(grouped),torch.cuda.memory_allocated(),flush=True)
    if len(grouped)!=97 or any(v is None for v in cache):
        raise ArithmeticError("Partial training schedule")
    fingerprint = hashlib.sha256("".join(t["sha256"] for t in receipts).encode()).hexdigest()
    return cache,receipts,fingerprint

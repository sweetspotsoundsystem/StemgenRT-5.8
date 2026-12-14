"""No-update CUDA evaluation on the original material and separate transfer artists."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import tempfile

import torch

from . import mask_competition_training as mask_train
from . import protected_drums_data as data, protected_drums_metrics as metrics
from . import protected_drums_playback as play
from . import rhythm_frozen, specialist_exchange_evaluation as original
from . import specialist_exchange_training as band_train
from .peer_readout_training import read,record_lock,save,sha
from .rhythm_measurements import intervention

DEV = play.DEV
require_cuda = data.base.require_cuda
CONFIG = dict(schema="drum-message-transfer-v1",primary=metrics.PRIMARY,control="local_safe",
              fit_device="cuda",score_device="cuda",models_frozen=True,optimizer_updates=0,
              repeated_updates=0,analytic_fits=0,seed=data.SEED,reset_after_seek=True,
              methods=list(metrics.METHODS),views=list(original.VIEWS),transitions=list(data.masks.MODES))


def compressed(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing evaluation evidence")
    return json.loads(gzip.decompress(path.read_bytes()))


def persist(path,record):
    """Only expose a completed and recoverable pair of cuts."""
    if path.exists() or path.is_symlink():
        raise ValueError("Refusing to replace a measured result")
    content = gzip.compress(json.dumps(record,separators=(",",":"),allow_nan=False).encode(),
                            compresslevel=6,mtime=0)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=".pending-",delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        if compressed(tmp)!=record:
            raise ArithmeticError("Compressed measurements changed")
        os.replace(tmp,path)
        fd = os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def validate(p):
    if (any(p.get(k)!=v or type(p[k]) is not type(v) for k,v in CONFIG.items()) or p["objective"]!=metrics.RULE
            or not p["stop_files"] or not p["input_bindings"] or not p["source_bindings"]):
        raise ValueError("Altered transfer protocol")
    data.validate(p)
    for k,expected in (("bands",104),("masks",156)):
        item = p["trained"][k]
        plan,fit,result = (data.bound(p,item[name]) for name in ("plan","endpoint","result"))
        digest = item["plan"]["sha256"]
        if (plan["parent_hashes"]!=p["parent_hashes"] or plan["gpu_uuid"]!=p["gpu_uuid"]
                or plan["training_runtime"]!=p["training_runtime"] or result["plan_sha256"]!=digest
                or fit["plan_sha256"]!=digest or fit["parents"]!=p["parent_hashes"]
                or fit["gpu_uuid"]!=p["gpu_uuid"] or fit["device"]!="cuda:0"
                or result["endpoint_sha256"]!=item["endpoint"]["sha256"] or len(result["files"])!=expected
                or result["device"]!="cuda:0" or not result["exact_residual"]):
            raise ValueError("Training and original measurements must refer to the same frozen endpoint")
        records = Path(item["plan"]["path"]).resolve().parent/"records"
        if (str(records/"endpoint.json")!=item["endpoint"]["path"]
                or str(records/"result.json")!=item["result"]["path"]
                or p["input_bindings"].get(str(records/"recovery.pt"))!=fit["recovery_sha256"]
                or any(p["input_bindings"].get(str(records/f))!=h for f,h in result["files"].items())):
            raise ValueError("Unbound source controls")


def previous(p,family,relative):
    study = p["trained"][family]
    path = Path(study["result"]["path"]).parent/relative
    if sha(path)!=p["input_bindings"][str(path)]:
        raise ValueError("Prior record changed")
    row = read(path)
    if (row["plan_sha256"]!=study["plan"]["sha256"] or row["endpoint_sha256"]!=study["endpoint"]["sha256"]):
        raise ValueError("Unmatched prior record")
    return row


def compare(record,reference,keys):
    items = ("artists",) if "artists" in record else ("artist","offsets")
    if any(record[k]!=reference[k] for k in ("root","panel","index",*items)):
        raise ValueError("Unmatched recording or pairing")
    for a,b in zip(record["cuts"],reference["cuts"],strict=True):
        if tuple(a)!=tuple(b):
            raise ValueError("Views changed")
        for name,x in a.items():
            y = b[name]
            if x["input"]!=y["input"] or x["aligned"]!=y["aligned"]:
                raise ArithmeticError("The physical inputs or targets differ")
            if any(x["outputs"][k]!=y["outputs"][k] for k in keys):
                raise ArithmeticError("Changed frozen waveform")
            for portion in ("whole","first"):
                def energies(row):
                    side = row[portion]
                    return [side["mix"],*side["target"],*(e for k in keys for e in side["error"][k])]
                if any(not math.isfinite(c) or c<0 or not math.isclose(c,d,rel_tol=1.e-10,abs_tol=1.e-12)
                       for c,d in zip(energies(x),energies(y),strict=True)):
                    raise ArithmeticError("Changed error reduction")


@torch.no_grad()
def singles(p,peers,adapters,materials,audit,*,measure=play.measure):
    out = []
    for i,a in enumerate(materials):
        cases = {}
        for k,x,y,start in original.clips(a,materials[1-i]):
            cases[k] = measure(p,peers,adapters,x,y,start,audit and k in ("natural","cold","jump"),
                                    vocal_levels=k=="natural")
        if (tuple(cases)!=original.VIEWS or len({cases[k]["aligned"] for k in ("natural","cold","jump")})!=1):
            raise ArithmeticError("Wrong single-track conditions")
        out.append(cases)
    return out


@torch.no_grad()
def decks(p,peers,adapters,materials,audit,*,measure=play.measure):
    out = []
    for i in range(2):
        require_cuda(p)
        a,b = [tuple(t.to(DEV) for t in intervention(rows[i],"natural")) for rows in (materials[i],materials[1-i])]
        tests = {}
        for key in data.masks.MODES:
            wave,target = data.masks.transition(a,b,key)
            tests[key] = measure(p,peers,adapters,wave[None],target[None],data.base.WARM,audit)
        out.append(tests)
    return out


def paired_rows(p,h,out,peers,adapters,*,metadata,check,measure):
    require_cuda(p)
    tracks = data.base.corpus.tracks(p)
    groups,duos,files,repeat = {},{},{},{}
    for panel in data.PANELS:
        folder = out/panel
        folder.mkdir(exist_ok=True)
        rows = p["held"][panel]
        groups[panel] = [None]*len(rows)
        duos[panel] = []
        def evaluate(fn,idx,extra,materials,*,pair=False):
            require_cuda(p)
            stem = ("pair-" if pair else "")+f"{idx:03}.json"
            relative = str(Path(panel)/stem)
            file = folder/(stem+".gz")
            key = relative+".gz"
            head = dict(plan_sha256=h,**metadata,device="cuda:0",panel=panel,index=idx,**extra)
            views = data.masks.MODES if pair else original.VIEWS
            if not file.exists() or idx==0:
                cuts = fn(p,peers,adapters,materials,idx==0,measure=measure)
                record = dict(**head,cuts=cuts)
                if idx==0 and cuts!=fn(p,peers,adapters,materials,False,measure=measure):
                    raise ArithmeticError("Repeated measurements changed")
                if file.exists():
                    if compressed(file)!=record:
                        raise ArithmeticError("Recovered measurements changed")
                else:
                    persist(file,record)
            record = compressed(file)
            if (key in files or any(record[k]!=v for k,v in head.items()) or len(record["cuts"])!=2
                    or any(tuple(v)!=views for v in record["cuts"])):
                raise ValueError("Missing or duplicated comparison")
            check(record,relative,pair)
            files[key] = sha(file)
            if idx==0:
                repeat[key] = files[key]
            return record

        def one(j):
            require_cuda(p)
            item = rows[j]
            material = data.audio(p,tracks,panel,item)
            fields = {k:item[k] for k in ("artist","root","offsets")}
            groups[panel][j] = evaluate(singles,j,fields,material)
            return material

        for i,pair in enumerate(p["pairs"][panel]):
            materials = [one(j) for j in pair["artists"]]
            duos[panel].append(evaluate(decks,i,pair,materials,pair=True))
            print("Scored",panel,i+1,len(p["pairs"][panel]),flush=True)
        for i,entry in enumerate(groups[panel]):
            if entry is None:
                one(i)
    require_cuda(p)
    return groups,duos,files,repeat


def score(p,h,out,peers,adapters):
    def verify(record,relative,pair):
        if record["panel"] in data.PANELS[:2]:
            compare(record,previous(p,"masks",relative),("release","joint"))
            if not pair:
                compare(record,previous(p,"bands",relative),("release","current","local"))
    endpoints = {k:v["endpoint"]["sha256"] for k,v in p["trained"].items()}
    groups,duos,files,repeat = paired_rows(p,h,out,peers,adapters,metadata=dict(endpoints=endpoints),
                                          check=verify,measure=play.measure)
    data.base.verify_parents(peers)
    result = metrics.report(groups,duos)
    if len(files)!=319 or len(repeat)!=8:
        raise ArithmeticError("Partial transfer evaluation")
    require_cuda(p)
    save(out/"result.json",dict(plan_sha256=h,endpoints=endpoints,files=files,repeats=repeat,
              outcomes=result,optimizer_updates=0,analytic_fits=0,physical_inputs=5110,transition_inputs=424,
              replayed_inputs=104,artists=213,artist_pairs=106,previous_measurements=2496,
              full_stream_checks=40,device="cuda:0",exact_residual=True,host_qualified=False))
    print("Completed transfer",sha(out/"result.json"),result["screen"],result["commercial"],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    p = read(args.plan)
    require_cuda(p)
    if (sha(args.plan)!=args.sha256 or args.output.resolve()!=args.plan.resolve().parent/"records"
            or (args.output/"result.json").exists()):
        raise ValueError("Wrong evaluation plan, destination or completed endpoint")
    rhythm_frozen.configure_gpu(p)
    validate(p)
    for path,digest in (p["source_bindings"]|p["input_bindings"]).items():
        if sha(path)!=digest:
            raise ValueError("A registered source or input changed")
    with record_lock(args.output/"run.lock"):
        peers = data.base.load_peers(p)
        active = {}
        for name,reader in (("bands",band_train),("masks",mask_train)):
            require_cuda(p)
            src = p["trained"][name]["plan"]
            folder = Path(src["path"]).parent/"records"
            active[name] = reader.load_adapters(folder,src["sha256"],DEV)
        models = dict(current=active["bands"]["current"],local=active["bands"]["local"],joint=active["masks"]["joint"])
        score(p,args.sha256,args.output,peers,models)


if __name__=="__main__":
    main()

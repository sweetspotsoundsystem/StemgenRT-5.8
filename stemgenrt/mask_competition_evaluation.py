"""CUDA-only playback of frozen weights, matched adapters and simulated two-deck transitions."""
from functools import partial
import torch

from . import mask_competition as model, mask_competition_data as data
from . import mask_competition_metrics as metrics
from . import specialist_exchange_evaluation as base, specialist_exchange_stream as stream
from .peer_readout_training import read, save, sha
from .rhythm_measurements import intervention

H, DEV = model.HOP, data.DEVICE
require_cuda = data.require_cuda


def _step(peers,adapters,x,states):
    """Share the unmodified specialists. Preserve each arm's three distinct overlap tails."""
    origin = states["release"]
    hidden,spectrum,wave,later = stream.analyze(peers,x,origin)
    masks = model.decode(peers,hidden)
    flat,cues = model.vectors(masks),model.stereo(spectrum)
    physical = torch.cat((origin[0][...,-H:],x),-1)[...,:x.size(-1)]
    results,new = {},{}
    for arm in metrics.METHODS:
        s = states[arm]
        adjusted = masks if arm=="release" else model.tensors(adapters[arm](flat,cues))
        estimates,tails = stream.synthesize(peers,adjusted,spectrum,wave,(s[3],s[8],s[12]))
        results[arm] = stream.combine(physical,estimates)
        new[arm] = (*later[:3],tails[0],*later[4:8],tails[1],*later[9:12],tails[2])
    return results,new


render = partial(base.render,family=model,step_fn=_step,playback=model.render)
single = partial(base.evaluate,render_fn=render)


@torch.no_grad()
def decks(p,peers,adapters,pair,audit=False):
    require_cuda(p)
    if len(pair)!=2 or any(len(r)!=2 for r in pair):
        raise ValueError("Both decks need both excerpts")
    cases = []
    for direction in (0,1):
        a,b = [tuple(x.to(DEV) for x in intervention(deck[direction],"natural"))
               for deck in (pair[direction],pair[1-direction])]
        tests = {}
        for mode in data.MODES:
            require_cuda(p)
            wave,truth = data.transition(a,b,mode)
            x = wave[None]
            raw = render(p,peers,adapters,x,audit)
            tests[mode] = base.measured(x,truth[None],raw,data.WARM)
        cases.append(tests)
    return cases


def score(p,h,out,peers,adapters):
    require_cuda(p)
    if (p["objective"]!=metrics.RULE or p["pairs"]!=data.pairs(p["held"])
            or tuple(adapters)!=model.ARMS or p["views"]!=list(base.VIEWS)):
        raise ValueError("Wrong transitions, method or score controls")
    tracks = data.base.corpus.tracks(p)
    endpoint = sha(out/"endpoint.json")
    groups,paired,files,repeated = {},{},{},{}
    for panel in data.base.PANELS:
        rows = p["held"][panel]
        groups[panel] = [None]*len(rows)
        paired[panel] = []
        folder = out/panel
        folder.mkdir(exist_ok=True)

        def assess(fn,path,index,header,material,views):
            require_cuda(p)
            head = dict(panel=panel,index=index,plan_sha256=h,endpoint_sha256=endpoint,device="cuda:0",**header)
            if not path.exists() or index==0:
                cuts = fn(p,peers,adapters,material,audit=index==0)
                record = dict(**head,cuts=cuts)
                if path.exists() and read(path)!=record:
                    raise ArithmeticError("Interrupted scoring produced a different result")
                if index==0 and fn(p,peers,adapters,material)!=cuts:
                    raise ArithmeticError("A repeated CUDA comparison changed")
                if not path.exists():
                    save(path,record)
            r = read(path)
            if (any(r[k]!=v for k,v in head.items()) or len(r["cuts"])!=2
                    or any(tuple(c)!=views for c in r["cuts"])):
                raise ValueError("Mismatched inputs or outputs")
            name = str(path.relative_to(out))
            if name in files:
                raise ValueError("Duplicate evaluation address")
            files[name] = sha(path)
            if index==0:
                repeated[name] = files[name]
            return r

        for idx,item in enumerate(p["pairs"][panel]):
            materials = []
            for who in item["artists"]:
                row = rows[who]
                require_cuda(p)
                material = data.rhythm_frozen.read_song(p,tracks,row,data.LENGTH)
                materials.append(material)
                header = {k:row[k] for k in ("artist","root","id","offsets")}
                groups[panel][who] = assess(single,folder/f"{who:03}.json",who,header,material,base.VIEWS)
            paired[panel].append(assess(decks,folder/f"pair-{idx:03}.json",idx,item,materials,data.MODES))
            print("Scored pairs",panel,idx+1,len(p["pairs"][panel]),flush=True)
    require_cuda(p)
    outcomes = metrics.report(groups,paired)
    result = dict(plan_sha256=h,endpoint_sha256=endpoint,files=files,repeats=repeated,outcomes=outcomes,
                  optimizer_updates=p["optimizer_updates"],repeated_updates=p["repeated_updates"],
                  physical_inputs=104*2*len(base.VIEWS)+52*2*len(data.MODES),transition_inputs=208,
                  replayed_inputs=4*(len(base.VIEWS)+len(data.MODES)),artists=104,artist_pairs=52,
                  full_stream_checks=20,device="cuda:0",exact_residual=True,host_qualified=False)
    if len(files)!=156 or len(repeated)!=4:
        raise ValueError("Incomplete score set")
    data.verify_parents(peers)
    require_cuda(p)
    save(out/"result.json",result)
    print("Completed comparison",sha(out/"result.json"),outcomes["screen"],flush=True)

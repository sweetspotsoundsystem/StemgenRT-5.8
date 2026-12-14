"""Score all three communication routes and the released model on identical CUDA inputs."""
import torch
from torch.nn import functional as F

from . import specialist_exchange as link, specialist_exchange_data as data
from . import specialist_exchange_metrics as metrics, specialist_exchange_stream as stream
from .peer_readout_training import read, save, sha

DEV = data.DEVICE
METHODS, VIEWS = metrics.METHODS, metrics.VIEWS
RULE = metrics.RULE
HOP = link.HOP
require_cuda = data.require_cuda


def clips(a,b):
    """The three histories end at exactly the same scored samples."""
    mix,ref = data.example(a,data.KINDS)
    other = b["mixture"]
    if other.shape!=mix[0].shape or not torch.isfinite(other).all():
        raise ValueError("Missing second excerpt")
    yield "natural",mix[:1],ref[:1],data.WARM
    for i,k in enumerate(data.KINDS[1:],1):
        yield k,mix[i:i+1],ref[i:i+1],data.WARM
    yield "cold",mix[:1,...,data.WARM:].contiguous(),ref[:1,...,data.WARM:].contiguous(),0
    jump = torch.cat((other[...,:data.WARM],mix[0,...,data.WARM:]),-1)
    yield "jump",jump[None],ref[:1],data.WARM


def _step(peers,adapters,x,states):
    """Only share the immutable pre-mask computation. Each arm owns its synthesis history."""
    origin = states["release"]
    bands,spec,wave,later = stream.analyze(peers,x,origin)
    physical = torch.cat((origin[0][...,-HOP:],x),-1)[...,:x.size(-1)]
    results,new = {},{}
    for arm in METHODS:
        s = states[arm]
        if arm=="release":
            hidden,history = bands,None
        else:
            hidden,history = adapters[arm](bands,s[13] if len(s)>13 else None)
        estimates,tails = stream.decode(peers,hidden,spec,wave,(s[3],s[8],s[12]))
        results[arm] = stream.combine(physical,estimates)
        updated = (*later[:3],tails[0],*later[4:8],tails[1],*later[9:12],tails[2])
        new[arm] = updated if history is None else (*updated,history)
    return results,new


def _audit_step(peers,adapters,x,states,y,next_states,*,playback=stream.render):
    """Independently run the original unmodified specialists and each complete branch."""
    original = []
    dry = None
    state = states["release"]
    for k,a,b in (("drums",0,5),("bass",5,9),("vocals",9,13)):
        model = peers[k]
        r = model.render(x,model.state_type(*state[a:b]))
        if dry is not None and not torch.equal(dry,r.delayed_mixture):
            raise ArithmeticError("Unmatched alignment")
        dry = r.delayed_mixture
        original.append(r.deployed[:,0])
        if any(not torch.equal(t,u) for t,u in zip(next_states["release"][a:b],r.state,strict=True)):
            raise ArithmeticError("Unmodified specialist state changed")
    if not torch.equal(y["release"],stream.combine(dry,original)):
        raise ArithmeticError("Unmodified specialist waveform changed")
    for arm,model in adapters.items():
        held = tuple(v.clone() for v in states[arm])
        test,after = playback(peers,model,x,held)
        if not torch.equal(test,y[arm]) or any(not torch.equal(t,u) for t,u in zip(next_states[arm],after,strict=True)):
            raise ArithmeticError("Batched measurement differs from separate playback")


@torch.no_grad()
def render(p,peers,adapters,dry,audit,*,family=link,step_fn=_step,playback=stream.render):
    methods = ("release",*family.ARMS)
    require_cuda(p)
    if (tuple(adapters)!=family.ARMS or dry.device!=DEV or dry.dtype!=torch.float32
            or dry.shape[:2]!=(1,2) or dry.size(-1) not in (data.LENGTH,data.SAMPLES)):
        raise ValueError("Invalid physical CUDA example")
    state = {k:stream.begin(peers,1,adapters.get(k)) for k in methods}
    parts = {k:[] for k in methods}
    padded = F.pad(dry,(0,HOP))
    for x in padded.split(data.BLOCK,dim=-1):
        require_cuda(p)
        ys,next_states = step_fn(peers,adapters,x,state)
        if audit:
            _audit_step(peers,adapters,x,state,ys,next_states,playback=playback)
        state = next_states
        for k in methods:
            parts[k].append(ys[k])
    outputs = {k:torch.cat(rows,-1)[...,HOP:] for k,rows in parts.items()}
    for y in outputs.values():
        if (y.shape!=(1,4,2,dry.size(-1)) or not torch.isfinite(y).all()
                or not torch.equal(y[:,3],dry-((y[:,0]+y[:,1])+y[:,2]))):
            raise ArithmeticError("Alignment, residual or physical sample failure")
    if any(not torch.isfinite(x).all() for row in state.values() for x in row):
        raise ArithmeticError("Nonfinite recurrent state")
    return outputs


def energies(dry,target,signals,n):
    def power(x):
        return float(x[...,:n].contiguous().double().square().sum())
    errors = {k:[power(y[0,j].double()-target[0,j].double()) for j in range(4)] for k,y in signals.items()}
    return dict(mix=power(dry),target=[power(target[0,j]) for j in range(4)],error=errors)


def measured(x,truth,raw,start):
    """Use the same measured output samples for every readout."""
    signals = {k:v[...,start:] for k,v in raw.items()}
    dry,target = x[...,start:],truth[...,start:].to(DEV)
    if any(t.device!=DEV for t in (*signals.values(),dry,target)) or dry.shape[-1]!=data.SAMPLES:
        raise ValueError("Scoring must use the same CUDA samples")
    return dict(whole=energies(dry,target,signals,data.SAMPLES),
            first=energies(dry,target,signals,RULE["first_samples"]),
            input=data.digest([x]),aligned=data.digest([dry,target]),
            outputs={k:data.digest([v]) for k,v in signals.items()})


@torch.no_grad()
def evaluate(p,peers,adapters,media,audit=False,*,render_fn=render):
    require_cuda(p)
    if len(media)!=2:
        raise ValueError("Need both preceding passages")
    results = []
    for i,a in enumerate(media):
        tests = {}
        for key,wave,truth,start in clips(a,media[1-i]):
            require_cuda(p)
            x = wave.to(DEV)
            raw = render_fn(p,peers,adapters,x,audit and key in ("natural","cold","jump"))
            tests[key] = measured(x,truth,raw,start)
        if (tuple(tests)!=VIEWS or len({tests[k]["aligned"] for k in ("natural","cold","jump")})!=1
                or tests["natural"]["input"]==tests["cold"]["input"]
                or (tests["natural"]["input"]==tests["jump"]["input"]
                    and not torch.equal(a["mixture"][:,:data.WARM],media[1-i]["mixture"][:,:data.WARM]))):
            raise ArithmeticError("Cue controls do not have the required histories")
        results.append(tests)
    return results


def score(p,h,out,peers,adapters):
    require_cuda(p)
    if p["objective"]!=RULE or p["views"]!=list(VIEWS) or tuple(adapters)!=link.ARMS:
        raise ValueError("Different scoring protocol")
    tracks = data.corpus.tracks(p)
    groups,files,repeats = {},{},{}
    endpoint = sha(out/"endpoint.json")
    for panel in data.PANELS:
        folder = out/panel
        folder.mkdir(exist_ok=True)
        group = []
        for idx,item in enumerate(p["held"][panel]):
            require_cuda(p)
            file = folder/f"{idx:03}.json"
            head = dict(panel=panel,index=idx,root=item["root"],artist=item["artist"],id=item["id"],
                        offsets=item["offsets"],plan_sha256=h,endpoint_sha256=endpoint,device="cuda:0")
            if not file.exists() or idx==0:
                media = data.rhythm_frozen.read_song(p,tracks,item,data.LENGTH)
                record = dict(**head,cuts=evaluate(p,peers,adapters,media,audit=idx==0))
                if file.exists() and read(file)!=record:
                    raise ValueError("Interrupted scoring regenerated a different result")
                if idx==0:
                    if record["cuts"]!=evaluate(p,peers,adapters,media):
                        raise ArithmeticError("A repeated passage changed")
                if not file.exists():
                    save(file,record)
            r = read(file)
            if (any(r[k]!=v for k,v in head.items()) or len(r["cuts"])!=2
                    or any(tuple(c)!=VIEWS for c in r["cuts"])):
                raise ValueError("Wrong artist or incomplete controls")
            name = str(file.relative_to(out))
            files[name] = sha(file)
            if idx==0:
                repeats[name] = files[name]
            group.append(r)
            print("Scored",panel,idx+1,len(p["held"][panel]),files[name],flush=True)
        groups[panel] = group
    require_cuda(p)
    outcomes = metrics.report(groups)
    result = dict(plan_sha256=h,endpoint_sha256=endpoint,files=files,repeats=repeats,outcomes=outcomes,
                  optimizer_updates=p["optimizer_updates"],repeated_updates=p["repeated_updates"],
                  physical_inputs=104*2*len(VIEWS),replayed_inputs=4*len(VIEWS),artists=104,
                  full_stream_checks=12,device="cuda:0",exact_residual=True,host_qualified=False)
    if len(files)!=104 or len(repeats)!=2:
        raise ArithmeticError("Incomplete score set")
    data.verify_parents(peers)
    require_cuda(p)
    save(out/"result.json",result)
    print("Completed comparison",sha(out/"result.json"),outcomes["screen"],flush=True)

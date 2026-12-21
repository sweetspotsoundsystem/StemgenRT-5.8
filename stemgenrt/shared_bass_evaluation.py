"""Full-song measurements of both trained native specialists in their actual cascade."""
import torch

from . import drum_conditioned_bass as cascade, fader_null, instrument_vocal_training as scoring
from . import shared_bass_training as model, stereo_wiener as stems, stereo_wiener_training as study
from .peer_readout_training import read,save,sha


@torch.inference_mode()
def measure(peers,children,mix,truth,start,gain,device):
    d=cascade.stream(peers["drums"],mix,device)
    v=cascade.stream(peers["vocals"],mix,device)
    inputs=torch.cat((mix,mix-d))
    n=len(mix);zeros=lambda *size:torch.zeros(*size,dtype=torch.float64,device=device)
    signal,mass=zeros(n,4),zeros(n)
    errors={a:zeros(n,4) for a in ("parent","teacher",*children)}
    closure={a:zeros(n) for a in errors}
    for arm,child in {"teacher":peers["bass"],**children}.items():
        first,conditioned=cascade.stream(child,inputs,device).split(n)
        gate=cascade.activity(mix,first,device)[:,None]
        for at in range(start,mix.shape[-1],cascade.BLOCK):
            sl=slice(at,at+cascade.BLOCK)
            m,dr,vo,ba,b2,g=(t[...,sl].to(device) for t in (mix,d,v,first,conditioned,gate))
            actual=ba+gain*(g*(b2-ba))
            truth_wave=torch.stack([truth[s][...,sl].to(device) for s in fader_null.SOURCES],1).double()
            fields={arm:actual}
            if arm=="teacher":
                fields["parent"]=ba
                signal+=truth_wave.square().sum((2,3));mass+=m.double().square().sum((1,2))
            for key,bass in fields.items():
                wave=stems.complete(m,torch.stack((dr,bass,vo),1)).double()
                errors[key]+=(wave-truth_wave).square().sum((2,3))
                closure[key]=torch.maximum(closure[key],(wave.sum(1)-m).abs().amax((1,2)))
        del first,conditioned,gate
    if (any(not v.isfinite().all() for v in errors.values()) or any(t.max()>2e-6 for t in closure.values())
            or any(not torch.equal(v[:,[0,2]],errors["teacher"][:,[0,2]]) for v in errors.values())):
        raise ArithmeticError("Invalid shared Bass result, changed Drum or Vocal outputs, or mixture closure")
    return [dict(frames=mix.shape[-1]-start,mix_energy=mass[i].item(),signal=signal[i].tolist(),
                 errors={k:v[i].tolist() for k,v in errors.items()},closure={k:v[i].item() for k,v in closure.items()}) for i in range(n)]


def assess(p,digest,out,systems,label):
    base=fader_null.peer_models(systems);device=next(base.parameters()).device
    end=read(out/"endpoint.json")
    if end["plan_sha256"]!=digest or end["device"]!="cuda":
        raise ValueError("Changed shared Bass endpoint")
    children={a:model.load_deployed(p,digest,base,out/"paired.pt",end["checkpoint_sha256"],a)["bass"] for a in model.RECIPE.arms}
    scoring.score_panel(p,digest,out,systems,label,device,
                        lambda m,r,s:measure(base,children,m,r,s,p["teacher_gain"],device),interventions=study.views,kinds=study.KINDS)


def report(p,digest,out):
    e=out/"endpoint.json";end=read(e)
    if end["plan_sha256"]!=digest or sha(out/"paired.pt")!=end["checkpoint_sha256"]:
        raise ValueError("Changed shared Bass endpoint")
    arms=model.RECIPE.arms
    pairs=[(a,b) for a in arms for b in ("parent","teacher")]+[("deployed_objective","direct_objective"),("teacher","parent")]
    panels,files,coverage={},{},{}
    for label in ("development","transfer"):
        docs=[]
        for i,item in enumerate(p[label]):
            f=out/label/f"{i:03}.json";doc=read(f)
            if doc["plan_sha256"]!=digest or doc["endpoint_sha256"]!=sha(e) or doc["item"]!=item or doc["device"]!="cuda:0":
                raise ValueError("Mismatched native full-song observation")
            docs.append(doc);files[label+"/"+f.name]=sha(f)
        coverage[label]=dict(songs=len(docs),frames=sum(v["song"]["frames"] for v in docs))
        panels[label]={a+"_vs_"+b:scoring.summarize(docs,a,b,p["seed"],artist_metric=study.artist) for a,b in pairs}
    criteria={}
    for a in arms:
        tab=panels["transfer"][a+"_vs_teacher"]
        ge=lambda k,v:tab[k]["mean"] is not None and tab[k]["mean"]>=v
        dev=panels["development"][a+"_vs_teacher"]["bass"]["mean"]
        criteria[a]=dict(bass=ge("bass",.080) and tab["bass"]["ci975"][0]>0,other=ge("other",.040),four=ge("four_stems",.030),
                         solo=ge("bass_solo",-.10),mute=ge("bass_absent",-.10),development=dev is not None and dev>=0,
                         drums_and_vocals_preserved=True)
    passed={a:all(v.values()) for a,v in criteria.items()}
    compare=panels["transfer"]["deployed_objective_vs_direct_objective"]["bass"]["ci95"][0]
    save(out/"result.json",dict(plan_sha256=digest,endpoint_sha256=sha(e),fit_device="cuda:0",files=files,panels=panels,coverage=coverage,
                               criteria=criteria,matched_benefit=compare is not None and compare>0,qualified_arms=passed,qualifies=any(passed.values())))
    print("Shared native Bass held decisions",passed,flush=True)

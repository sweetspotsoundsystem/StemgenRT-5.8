"""CUDA playback and locked comparisons against all original four-panel release waveforms."""
from pathlib import Path
import torch
from functools import partial

from . import fader_masks as model, fader_masks_metrics as metrics
from . import fader_masks_data as data, mask_competition as mask
from .adaptive_remix_evaluation import check_previous
from . import protected_drums_evaluation as study, deck_faders
from . import specialist_exchange_stream as stream, specialist_exchange_evaluation as reference
from .peer_readout_training import read,save,sha

DEV, H, require_cuda = data.DEVICE,model.H,data.require_cuda


def step(peers,adapters,x,states):
    """One shared encode and separate overlapping synthesis histories."""
    features,spectrum,wave,after = stream.analyze(peers,x,states["release"])
    original = mask.decode(peers,features)
    flat = mask.vectors(original)
    cues = mask.stereo(spectrum)
    activity = model.gates(flat,spectrum)
    signals,new = {},{}
    for k in metrics.METHODS:
        masks = original if k=="release" else mask.tensors(adapters[k](flat,cues,activity))
        signals[k],new[k] = model.finish(peers,x,states[k],after,masks,spectrum,wave)
    return signals,new


render = partial(reference.render,family=model,step_fn=step,playback=model.render)


def grouped(raw,truth,start):
    """Validate every group sum against a second GPU calculation, then retain the four extras."""
    if (tuple(raw)!=metrics.METHODS or type(start) is not int or start<0
            or truth.shape!=(1,4,2,start+data.SAMPLES) or truth.dtype!=torch.float32 or truth.requires_grad
            or any(v.shape!=truth.shape or v.requires_grad or v.dtype!=truth.dtype
                   or v.device!=truth.device for v in raw.values())):
        raise ValueError("Expected aligned estimates for all four methods")
    error = torch.cat([v[:,:3,:,start:].double()-truth[:,:3,:,start:].double() for v in raw.values()])
    vectors = error.new_tensor([[float(j in group) for j in range(3)] for group in deck_faders.MOVES])
    result = {}
    for key,n in (("whole",data.SAMPLES),("first",deck_faders.OPENING)):
        direct,cov = deck_faders.error_energies(error[...,:n])
        combined = ((vectors@cov)*vectors).sum(2)
        # Near cancellation the allowance scales with total individual error.
        limit = 2.e-10*direct[:,:3].sum(1,keepdim=True)+1.e-12
        if not (torch.isfinite(combined).all() and ((combined-direct).abs()<=limit).all()):
            raise ArithmeticError("Grouped and individual fader measurements disagree")
        result[key] = dict(zip(raw,direct[:,3:].tolist(),strict=True))
    return result


@torch.no_grad()
def measure(p,peers,adapters,x,target,start,audit,*,vocal_levels=False):
    require_cuda(p)
    wave,truth = x.to(DEV),target.to(DEV)
    raw = render(p,peers,adapters,wave,audit)
    measurements = reference.measured(wave,truth,raw,start)
    measurements["fader"] = grouped(raw,truth,start)
    if vocal_levels:
        measurements["vocal_energy"] = {k:float(y[0,2,:,start:].contiguous().double().square().sum())
                                        for k,y in raw.items()}
    return measurements


def score(p,h,out,peers,adapters):
    require_cuda(p)
    if (out/"result.json").exists():
        raise ValueError("Evaluation has already finished")
    endpoint = sha(out/"endpoint.json")
    prior = read(p["frozen_result"]["path"])
    if sha(p["frozen_result"]["path"])!=p["frozen_result"]["sha256"]:
        raise ValueError("Changed comparison")
    def verify(record,relative,pair):
        check_previous(p,prior,record,relative)
    groups,duos,files,repeat = study.paired_rows(p,h,out,peers,adapters,metadata=dict(endpoint_sha256=endpoint),
                                                 check=verify,measure=measure)
    data.verify_parents(peers)
    require_cuda(p)
    result = metrics.report(groups,duos)
    comparison = {}
    folder = Path(p["frozen_result"]["path"]).parent
    for panel,rows in groups.items():
        previous = []
        for i,row in enumerate(rows):
            key = f"{panel}/{i:03}.json.gz"
            saved = folder/key
            if sha(saved)!=prior["files"][key] or prior["files"][key]!=p["input_bindings"][str(saved)]:
                raise ValueError("Changed mask study measurements")
            previous.append(study.compressed(saved))
        comparison[panel] = metrics.previous_masks(panel,rows,previous)
    if len(files)!=319 or len(repeat)!=8 or sha(out/"endpoint.json")!=endpoint:
        raise ArithmeticError("Incomplete scoring or changed endpoint")
    require_cuda(p)
    save(out/"result.json",dict(plan_sha256=h,endpoint_sha256=endpoint,files=files,repeats=repeat,
          outcomes=result,mixer=metrics.mixer_report(groups,duos),previous_joint=comparison,optimizer_updates=p["optimizer_updates"],repeated_updates=p["repeated_updates"],
          physical_inputs=5110,transition_inputs=424,replayed_inputs=104,artists=213,artist_pairs=106,
          previous_measurements=5110,full_stream_checks=40,device="cuda:0",exact_residual=True,host_qualified=False))
    print("Completed fader mask comparison",sha(out/"result.json"),result["screen"],result["commercial"],flush=True)

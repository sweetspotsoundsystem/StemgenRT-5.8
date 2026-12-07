"""Export a hop-by-hop drum-conditioned Bass separator with explicit physical timing."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch
from torch import nn

from . import drum_conditioned_bass as cascade
from . import fader_null, partial_drum_input, polarity_reused_bass as reused, vocal_cleared_bass as cleared
from .independent_export import _exporter
from .peer_readout_training import read, sha
from .vocal_symmetry_training import systems


HOP=128
MODES=("second_pass","input",*reused.ARMS,*cleared.DEPLOYABLE)


class ConditionedStreaming(nn.Module):
    """Run a cascade on one host hop. All persistent state belongs to the caller."""
    def __init__(self,peers,arm,gain,*,vocal_fraction=0.):
        super().__init__()
        if set(peers)!=set(("drums","bass","vocals")) or arm not in MODES or not 0<=gain<=1:
            raise ValueError("Supply the frozen Drums, Bass and Vocals specialists and a valid calibrated arm")
        if vocal_fraction not in cleared.LEVELS or (arm not in cleared.DEPLOYABLE and vocal_fraction != 0.):
            raise ValueError("Unexpected deployed vocal-removal fraction")
        self.vocal_fraction = float(vocal_fraction)
        self.filters_vocals = arm == "upper_voice" and vocal_fraction > 0.
        if self.filters_vocals:
            self.register_buffer("vocal_low_kernel", cleared.low_kernel("cpu"))
        self.uses_delayed_gate = arm != "input" and arm not in reused.ROUTED
        self.arm=arm
        self.gain=float(gain)
        roles=["drums","vocals"]
        if arm!="input":roles.append("original_bass")
        roles.append("conditioned_bass")
        self.children_by_role=nn.ModuleDict()
        names=[];shapes=[];self.groups={}
        for role in roles:
            name="bass" if role.endswith("bass") else role
            child=peers[name];backend=_exporter(child);info=backend.interface(child)
            if tuple(child.sources)!=(name,):raise ValueError("Incorrect streaming specialist assignment")
            self.groups[role]=(len(names),len(info["state_names"]))
            self.children_by_role[role]=backend.make_export_copy(child)
            names.extend(role+"_"+k for k in info["state_names"]);shapes.extend(info["input_shapes"][1:])
        self.drums_history=names.index("drums_audio_history")
        self.delay_state=len(names)
        extra=(("gate_power",[1,3,16]),("previous_gate",[1,1,1]),("previous_valid",[1,1,HOP]),
               ("pending_sources",[1,4 if arm!="input" else 3,2,HOP]),("pending_valid",[1,1,HOP]),("received_input",[1]))
        if self.uses_delayed_gate:extra+=(("pending_gate",[1,1,HOP]),)
        if self.filters_vocals:extra+=(("vocal_fir_history",[1,2,cleared.TAPS-1]),)
        names.extend(n for n,_ in extra);shapes.extend(shape for _,shape in extra)
        self.contract=dict(state_names=names,input_names=["audio_chunk","valid_samples",*names],
           output_names=["separated_chunk",*["next_"+k for k in names]],input_shapes=[[1,2,HOP],[1],*shapes],
           output_shapes=[[1,4,2,HOP],*shapes])
        self.register_buffer("position",torch.arange(HOP,dtype=torch.float32).reshape(1,1,-1))
        fade=(.5-.5*torch.cos(torch.arange(HOP,dtype=torch.float64)*torch.pi/(HOP-1))).float()
        self.register_buffer("fade",fade.reshape(1,1,-1))
        self.eval().requires_grad_(False)

    def initial_state(self):
        return tuple(self.fade.new_zeros(s) for s in self.contract["input_shapes"][2:])

    def forward(self,audio_chunk,valid_samples,*state):
        power,previous_gate,previous_valid,pending,pending_valid,started=state[self.delay_state:self.delay_state+6]
        valid=(self.position<valid_samples).to(audio_chunk.dtype)
        raw=audio_chunk*valid
        physical=state[self.drums_history][...,-HOP:]*previous_valid
        next_states=[]

        def process(role,wave):
            first,count=self.groups[role]
            result=self.children_by_role[role](wave,*state[first:first+count])
            if role=="conditioned_bass":
                # Its first real input is ready on the second invocation. Do not advance
                # recurrent biases on the synthetic first hop created by upstream delay.
                next_states.extend(torch.where(started>0,new,old) for new,old in zip(result[1:],state[first:first+count],strict=True))
            else:next_states.extend(result[1:])
            return result[0][:,0]

        drums=process("drums",raw)*previous_valid
        vocals=process("vocals",raw)*previous_valid
        bass=process("original_bass",raw)*previous_valid if self.arm!="input" else None
        driver=bass if self.arm!="input" else drums
        rms=power.mean(-1).clamp_min(0).sqrt()
        mix_rms,driver_rms,residual_rms=rms.unbind(1)
        denom=mix_rms.clamp_min(1e-8)
        gate=(((driver_rms/denom-.02)/.08).clamp(0,1)*((residual_rms/denom-.02)/.08).clamp(0,1)*((mix_rms-.002)/.008).clamp(0,1)).reshape(1,1,1)
        envelope=previous_gate+(gate-previous_gate)*self.fade
        energies=torch.stack((physical,driver,physical-driver),1).square().mean((2,3)).unsqueeze(-1)
        next_power=torch.cat((power[...,1:],energies),-1)
        vocal_state=()
        if self.arm in cleared.DEPLOYABLE:
            voice=vocals
            if self.filters_vocals:
                voice,history=cleared.upper_chunk(vocals,state[-1],self.vocal_low_kernel)
                vocal_state=(history,)
            mode="full_voice" if self.arm=="drums_only" else self.arm
            conditioned=cleared.reduced(physical,drums,voice,self.vocal_fraction,mode)
        elif self.arm in reused.ARMS:
            conditioned=reused.conditioned_input(physical,drums,envelope,self.arm)
        else:
            subtraction=drums if self.arm=="second_pass" else self.gain*envelope*drums
            conditioned=physical-subtraction
        refined=process("conditioned_bass",conditioned)
        if self.arm!="input":
            delayed_mix,delayed_drums,delayed_bass,delayed_vocals=pending.unbind(1)
            if self.arm in reused.ARMS:
                output_gate = state[self.delay_state+6] if self.uses_delayed_gate else None
                refined=delayed_bass+self.gain*reused.difference(refined,delayed_bass,output_gate,self.arm)
            else:
                refined=delayed_bass+self.gain*state[self.delay_state+6]*(refined-delayed_bass)
            next_pending=torch.stack((physical,drums,bass,vocals),1)
        else:
            delayed_mix,delayed_drums,delayed_vocals=pending.unbind(1)
            next_pending=torch.stack((physical,drums,vocals),1)
        refined=refined*pending_valid
        other=delayed_mix-((delayed_drums+refined)+delayed_vocals)
        estimates=torch.stack((delayed_drums,refined,delayed_vocals,other),1)
        extra=(next_power,gate,valid,next_pending,previous_valid,torch.ones_like(started))
        return (estimates,*next_states,*extra,*((envelope,) if self.uses_delayed_gate else ()),*vocal_state)


def export_fp32(peers,arm,gain,destination,provenance,*,vocal_fraction=0.,attribution=None):
    """Publish the checked graph under a new filename and include the exact checkpoint identity."""
    import onnx
    from ._export.helpers import model_state_sha256
    destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    before={k:model_state_sha256(v) for k,v in peers.items()}
    with torch.random.fork_rng(devices=[]),torch.inference_mode(),tempfile.TemporaryDirectory(dir=destination.parent,prefix="conditioned-export-") as tmp:
        wrapper=ConditionedStreaming(peers,arm,gain,vocal_fraction=vocal_fraction)
        if attribution is not None:
            from .rejected_bass_attribution import AttributionStreaming
            name,weights=attribution
            wrapper=AttributionStreaming(wrapper,weights,name)
        contract=wrapper.contract;path=Path(tmp)/"graph.onnx"
        torch.onnx.export(wrapper,(torch.zeros(1,2,HOP),torch.tensor([float(HOP)]),*wrapper.initial_state()),str(path),
            input_names=contract["input_names"],output_names=contract["output_names"],opset_version=17,do_constant_folding=True,dynamo=False)
        graph=onnx.load(str(path));onnx.checker.check_model(graph,full_check=True)
        if [n.name for n in graph.graph.input]!=contract["input_names"] or [n.name for n in graph.graph.output]!=contract["output_names"]:
            raise ValueError("The complete streaming state contract did not survive export")
        info=dict(schema="drum-conditioned-hop-onnx-v1",arm=arm,gain=float(gain),child_weight_sha256=before,
            provenance=provenance,interface=contract,initial_state="all_zeros",preroll_hops=2,flush_hops=2,
            graph_alignment_samples=2*HOP,hop_samples=HOP,sample_rate=44100,precision="fp32",
            valid_samples="Full hop 128, partial final hop 1 through 127, two zero flush hops with count zero",
            source_order=list(fader_null.SOURCES),native_host_qualified=False)
        if arm in cleared.DEPLOYABLE:info["vocal_removal_fraction"]=float(vocal_fraction)
        if attribution is not None:info["rejected_bass_attribution"]={"arm":name,"coefficients":weights.double().tolist()}
        onnx.helper.set_model_props(graph,{"stemgenrt.experimental":json.dumps(info,sort_keys=True)});onnx.save(graph,str(path))
        if before!={k:model_state_sha256(v) for k,v in peers.items()}:raise ValueError("Streaming export changed model weights")
        os.link(path,destination)
    return info|dict(onnx_sha256=sha(destination),bytes=destination.stat().st_size)


def from_checkpoint(plan_path,plan_sha256,checkpoint_path,checkpoint_sha256,destination):
    plan=read(plan_path)
    if sha(plan_path)!=plan_sha256:raise ValueError("Changed fit plan")
    if plan["schema"]=="drum-conditioned-bass-v1":
        arm="second_pass";gain=float(cascade.calibrated(plan,checkpoint_path,checkpoint_sha256,"cpu",plan_sha256=plan_sha256)[arm])
    elif plan["schema"]=="partial-drum-input-v1":
        arm="input";gain=partial_drum_input.load_gain(plan,checkpoint_path,checkpoint_sha256,plan_sha256)
    else:raise ValueError("The serialized hop graph requires a registered conditioned model")
    peers=fader_null.peer_models(systems(plan,"cpu"))
    return export_fp32(peers,arm,gain,destination,dict(plan_sha256=plan_sha256,checkpoint_sha256=checkpoint_sha256))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","checkpoint","output"):cli.add_argument("--"+name,type=Path,required=True)
    for name in ("plan-sha256","checkpoint-sha256"):cli.add_argument("--"+name,required=True)
    a=cli.parse_args();print(json.dumps(from_checkpoint(a.plan,a.plan_sha256,a.checkpoint,a.checkpoint_sha256,a.output),indent=2))

if __name__=="__main__":main()

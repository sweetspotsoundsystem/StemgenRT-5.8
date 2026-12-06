"""One Bass pass on a mixture with partially suppressed estimated Drums."""
import torch

from . import checkpoint
from . import drum_conditioned_bass as cascade
from .peer_readout_training import sha

GAINS=(0.,.25,.5,.75,1.)


def reduced_input(mixture,drums,gate,gain):
    if mixture.shape!=drums.shape or gate.shape!=(len(mixture),mixture.shape[-1]) or not 0<=gain<=1:
        raise ValueError("Use aligned stereo mixture, estimated Drums and their causal gate")
    return mixture-gain*gate[:,None]*drums


def select(objectives):
    if objectives.device.type!="cuda" or objectives.dtype!=torch.float64 or objectives.shape!=(len(GAINS),):
        raise ValueError("The input suppression fit requires the registered float64 CUDA grid")
    if not torch.isfinite(objectives).all():raise ArithmeticError("Nonfinite calibration loss")
    return int(objectives.argmin())


def load_gain(plan,path,checksum,plan_sha256):
    if sha(path)!=checksum:raise ValueError("Input calibration file changed")
    state=torch.load(path,map_location="cpu",weights_only=True)
    if (state["schema"]!="partial-drum-input-v1" or state["plan_sha256"]!=plan_sha256 or state["parents"]!=plan["peers"]
            or state["runtime"]!=plan["training_runtime"] or state["device"]!="cuda:0" or tuple(state["grid"])!=GAINS):
        raise ValueError("Mismatched input calibration")
    train=state["calibration"];index=int(train["index"])
    if not 0<=index<len(GAINS) or checkpoint.state_sha256(train)!=state["state_sha256"]:
        raise ValueError("Invalid single-pass weights")
    return GAINS[index]


@torch.inference_mode()
def render(peers,mixture,device,gain):
    drums=cascade.stream(peers["drums"],mixture,device)
    gate=cascade.activity(mixture,drums,device)
    bass=cascade.stream(peers["bass"],reduced_input(mixture,drums,gate,gain),device)
    vocals=cascade.stream(peers["vocals"],mixture,device)
    return torch.stack((drums,bass,vocals,mixture-((drums+bass)+vocals)),1)

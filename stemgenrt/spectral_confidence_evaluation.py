"""Evaluate signed and nonnegative confidence against the frozen parents on paired artists."""
from . import context_readout_evaluation as historical, spectral_readout_evaluation as spectral, spectral_confidence as method
from .spectral_readout_training import parent_audio

PAIRS=(("positive","parent"),("signed","parent"),("signed","positive"),("positive","gain"),("signed","gain"))


def outputs(parents,audio,warm,heads):
    physical,memory=parent_audio(parents,audio,warm,return_memory=True)
    mix,drums,bass,vocals=physical[...,896:].unbind(1)
    fitted=parents[-1](mix,drums,bass,vocals,physical[...,:896])[:2]
    base=(bass,vocals)
    return drums,base,[base,*[h(mix,drums,*base,*fitted,memory) for h in heads]]


def collect(p,digest,out,parents,panel):
    historical.collect(p,digest,out,parents,panel,method=method,parent_key="confidence_parents",
                       previous_roles=(("gain","gain"),),outputs_for_audio=outputs)


def criteria(panel,arm,effects,coverage):
    if not effects:return {"coverage":False}
    e=effects[arm+"_minus_parent"];m=e["mean_db"]
    checks=dict(coverage=coverage,ordinary=min(m[:3])>0 and (panel!="transfer" or (m[0]+m[1])/2>=.04 and m[2]>=.03),
                quiet=m[3]>=-.05,isolated=min(m[4:6])>=-.10,absent=max(m[6:8])<=.25,boundary_high=max(m[8:])<=.10)
    if panel!="fresh":
        checks["confidence"]=min(e["simultaneous_bass_vocal_other_joint"][0][2:])>0
        checks["corpora"]=all(sum(v[:3])>0 for v in e["per_corpus"].values())
        gain=effects[arm+"_minus_gain"]
        checks["improves_gain"]=gain["mean_db"][2]>=-.005 and gain["simultaneous_bass_vocal_other_joint"][0][3]>0
        if arm=="signed":
            other=effects["signed_minus_positive"]
            checks["signed_advantage"]=other["simultaneous_bass_vocal_other_joint"][0][3]>0
    return checks


def report(p,digest,out):
    spectral.report(p,digest,out,pairs=PAIRS,arms=method.RECIPE.arms,criterion=criteria)

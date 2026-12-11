"""Separate a whole track with frozen backward-pass gains and phrase-scale certified stems."""
import argparse
from pathlib import Path
import torch
from .phrase_protection_evaluation import COARSE
from . import offline_ensemble_playback,solo_mute_protection
from .reverse_context_fusion_playback import load_weights


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("audio","output","manifest","endpoint"):parser.add_argument("--"+key,type=Path,required=True)
    for key in ("manifest-sha256","endpoint-sha256","plan-sha256"):parser.add_argument("--"+key,required=True)
    a=parser.parse_args();torch.set_num_threads(1)
    weights=load_weights(a.endpoint,a.endpoint_sha256,a.plan_sha256,"reverse")
    def rendering(wave,separator):return solo_mute_protection.render_fitted(wave,separator,weights,block_samples=COARSE)
    offline_ensemble_playback.separate(a.audio,a.output,a.manifest,a.manifest_sha256,whole_track=rendering)


if __name__=="__main__":main()

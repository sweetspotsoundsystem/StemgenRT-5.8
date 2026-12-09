"""Render an authenticated conditioned-Bass teacher on a local stereo recording."""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import drum_conditioned_bass as method,fader_null
from .joint_teacher_training import configure
from .peer_readout_training import read,sha
from .vocal_symmetry_training import systems


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("plan","checkpoint","audio","output"):cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--plan-sha256",required=True);cli.add_argument("--checkpoint-sha256",required=True)
    cli.add_argument("--arm",help="Choose a practical model arm from the registered plan")
    a=cli.parse_args();p=read(a.plan)
    if sha(a.plan)!=a.plan_sha256:raise ValueError("Changed model plan")
    if p["schema"]=="single-pass-conditioned-bass-v1":
        from . import single_pass_bass as student
        arm=a.arm or "distilled"
        if arm not in student.ARMS:cli.error("Select a supervised or distilled student")
        load=lambda:student.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")
        render=lambda peers,w,weights:student.render(peers,w,weights,"cuda",arm)
    elif p["schema"]=="causal-bass-error-budget-v1":
        from . import causal_bass_budget as budget
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "short"
        if arm not in budget.ARMS:cli.error("Select short or half_second Bass error budgets")
        load=lambda:(teacher_gain(p,"cuda"),budget.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:budget.render(peers,w,*weights,arm,"cuda")
    elif p["schema"]=="solo-evidence-routing-v1":
        from . import solo_evidence as router
        arm=a.arm or "discriminant"
        if arm not in router.ARMS:cli.error("Select ratio or discriminant solo routing")
        load=lambda:router.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")
        render=lambda peers,w,weights:router.render(peers,w,p,weights,arm,"cuda")
    elif p["schema"] in ("hopwise-isolated-bass-v1","dual-bass-error-bounds-v1"):
        if p["schema"]=="dual-bass-error-bounds-v1":
            from . import dual_bound_bass as projected
        else:
            from . import hopwise_solo_bass as projected
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "strict"
        if arm not in projected.RADII_DB:cli.error("Select the strict or relaxed projected Bass model")
        load=lambda:(teacher_gain(p,"cuda"),projected.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:projected.render(peers,w,*weights,arm,"cuda")
    elif p["schema"]=="bass-protected-drum-subtraction-v1":
        from . import bass_protected_drums as protection
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "downstream"
        if arm not in protection.ARMS:cli.error("Select donor or downstream protection")
        load=lambda:(teacher_gain(p,"cuda"),protection.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:protection.render(peers,w,"cuda",*weights)
    elif p["schema"]=="instrument-conditioned-vocals-v1":
        from . import instrument_conditioned_vocals as instruments
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "remove_drums"
        if arm not in instruments.ARMS:cli.error("Select remove_drums or remove_drums_bass")
        load=lambda:(teacher_gain(p,"cuda"),instruments.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda"))
        render=lambda peers,w,weights:instruments.render(peers,w,"cuda",*weights,arm)
    elif p["schema"]=="bass-recurrent-mask-interpolation-v1":
        from . import bass_recurrent_mask_interpolation as blended
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "separate"
        if arm not in blended.ARMS:cli.error("Select tied or separate native Bass scaling")
        load=lambda:{"second_pass":teacher_gain(p,"cuda")}
        def render(peers,w,gain):
            net=blended.load_deployed(p,a.plan_sha256,peers,a.checkpoint,a.checkpoint_sha256,arm)
            return method.render(net,w,"cuda",gain)
    elif p["schema"]=="shared-bass-cascade-training-v1":
        from . import shared_bass_training as native
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "deployed_objective"
        if arm not in native.RECIPE.arms:cli.error("Select a direct or deployed Bass objective")
        load=lambda:{"second_pass":teacher_gain(p,"cuda")}
        def render(peers,w,gain):
            net=native.load_deployed(p,a.plan_sha256,peers,a.checkpoint,a.checkpoint_sha256,arm)
            return method.render(net,w,"cuda",gain)
    elif p["schema"]=="causal-rhythm-exchange-v1":
        from . import rhythm_exchange as rhythm
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "context"
        if arm not in rhythm.RECIPE.arms:cli.error("Select band or context rhythm exchange")
        load=lambda:(teacher_gain(p,"cuda"),rhythm.load_head(p,a.plan_sha256,a.checkpoint,a.checkpoint_sha256,arm,"cuda"))
        render=lambda peers,w,loaded:rhythm.render(peers,w,"cuda",*loaded)
    elif p["schema"]=="rotated-stereo-basis-v1":
        from . import rotated_stereo_basis as rotated
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "rotation_pair"
        if arm not in rotated.ARMS:cli.error("Select mid_side or rotation_pair")
        load=lambda:(teacher_gain(p,"cuda"),rotated.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:rotated.render(peers,w,"cuda",weights[0],arm,weights[1])
    elif p["schema"]=="causal-stereo-wiener-v1":
        from . import stereo_wiener as spatial
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "spatial"
        if arm not in spatial.ARMS:cli.error("Select power or spatial Wiener filtering")
        load=lambda:(teacher_gain(p,"cuda"),spatial.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm].item())
        render=lambda peers,w,weights:spatial.render(peers,w,"cuda",weights[0],arm,weights[1])
    elif p["schema"]=="bounded-residual-vocals-v1":
        from . import bounded_residual_vocals as bounded
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "nearest_waveform"
        if arm not in bounded.ARMS:cli.error("Select along_correction or nearest_waveform")
        load=lambda:(teacher_gain(p,"cuda"),bounded.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm].item())
        render=lambda peers,w,weights:bounded.render(peers,w,"cuda",weights[0],arm,weights[1])
    elif p["schema"] in ("factorial-vocal-transplant-v1", "reflected-vocal-update-v1"):
        from . import parallel_residual_vocals as early
        if p["schema"] == "reflected-vocal-update-v1":
            from . import reflected_vocal_update as assembled
        else:
            from . import factorial_vocal_transplant as assembled
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or assembled.CANDIDATES[0]
        if arm not in assembled.ARMS:cli.error("Select one of "+", ".join(assembled.ARMS))
        load=lambda:(teacher_gain(p,"cuda"),assembled.settings(p,"cuda"))
        def render(peers,w,x):
            donor=assembled.load(p,a.plan_sha256,peers,a.checkpoint,a.checkpoint_sha256)[arm]
            return early.render(peers,w,"cuda",x[0],donor,x[1],"parallel")
    elif p["schema"]=="prospective-remix-interpolation-v1":
        from . import prospective_remix_interpolation as midpoint, parallel_residual_vocals as early
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "halfway"
        if arm not in midpoint.ARMS:cli.error("Select halfway, full or original")
        load=lambda:(teacher_gain(p,"cuda"),midpoint.settings(p,"cuda"))
        def render(peers,w,x):
            donor=midpoint.load(p,a.plan_sha256,peers,a.checkpoint,a.checkpoint_sha256)[arm]
            return early.render(peers,w,"cuda",x[0],donor,x[1],"parallel")
    elif p["schema"]=="vocal-guide-cancellation-v1":
        from . import vocal_guide_cancellation as guided, parallel_residual_vocals as early, vocal_correction_shrinkage as shrink
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "guide_response"
        if arm not in guided.ARMS:cli.error("Select direct_guide or guide_response")
        old=guided.previous(p)
        load=lambda:(teacher_gain(p,"cuda"),early.load_settings(old,a.checkpoint,a.checkpoint_sha256,"cuda"))
        render=lambda peers,w,x:guided.render(peers,w,"cuda",x[0],shrink.source(old,peers),x[1],arm)
    elif p["schema"]=="stereo-vocal-correction-gain-v1":
        from . import stereo_vocal_correction_gain as stereo, vocal_correction_shrinkage as shrink
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "mid_side"
        if arm not in stereo.ARMS:cli.error("Select tied or mid_side stereo gain")
        load=lambda:(teacher_gain(p,"cuda"),stereo.load(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256)[arm])
        render=lambda peers,w,x:stereo.render(peers,w,"cuda",x[0],shrink.source(stereo.previous(p),peers),x[1])
    elif p["schema"] in ("parallel-vocal-regret-training-v1","accompaniment-invariant-vocals-v1","continued-accompaniment-vocals-v1","remix-vocal-layer-training-v1","commercial-remix-domain-training-v1","dual-domain-vocal-guard-v1","balanced-residual-vocal-target-v1","cross-domain-backing-exchange-v1","vocal-consensus-distillation-v1","frequency-vocal-distillation-v1","harmonically-matched-backing-v1","offset-vocal-distillation-v1"):
        from . import parallel_residual_vocals as early
        if p["schema"]=="offset-vocal-distillation-v1":
            from . import offset_vocal_distillation as trained
        elif p["schema"]=="harmonically-matched-backing-v1":
            from . import harmonic_backing_exchange as trained
        elif p["schema"]=="frequency-vocal-distillation-v1":
            from . import frequency_vocal_distillation as trained
        elif p["schema"]=="vocal-consensus-distillation-v1":
            from . import vocal_consensus_distillation as trained
        elif p["schema"]=="cross-domain-backing-exchange-v1":
            from . import cross_domain_backing_exchange as trained
        elif p["schema"]=="balanced-residual-vocal-target-v1":
            from . import balanced_residual_vocal_target as trained
        elif p["schema"]=="dual-domain-vocal-guard-v1":
            from . import dual_domain_vocal_guard as trained
        elif p["schema"]=="commercial-remix-domain-training-v1":
            from . import commercial_remix_domain_training as trained
        elif p["schema"]=="remix-vocal-layer-training-v1":
            from . import remix_vocal_layer_training as trained
        elif p["schema"]=="continued-accompaniment-vocals-v1":
            from . import continued_accompaniment_vocals as trained
        elif p["schema"]=="accompaniment-invariant-vocals-v1":
            from . import accompaniment_invariant_vocals as trained
        else:
            from . import parallel_vocal_regret as trained
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or trained.RECIPE.arms[1]
        if arm not in trained.RECIPE.arms:cli.error("Select "+" or ".join(trained.RECIPE.arms))
        ref=p["shrinkage"]
        load=lambda:(teacher_gain(p,"cuda"),early.load_settings(trained.previous(p),ref["checkpoint"],ref["checkpoint_sha256"],"cuda"))
        def render(peers,w,weights):
            child=trained.deploy(p|{"active_digest":a.plan_sha256},peers,a.checkpoint,a.checkpoint_sha256,arm)["vocals"]
            return early.render(peers,w,"cuda",weights[0],child,weights[1],"parallel",refine_roundoff=p.get("refine_vocal_roundoff",False),block=p.get("vocal_stream_block_samples"))
    elif p["schema"]=="parallel-residual-vocals-v1":
        from . import parallel_residual_vocals as early, vocal_correction_shrinkage as shrink
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "parallel"
        if arm not in early.ARMS:cli.error("Select serial or parallel residual vocals")
        load=lambda:(teacher_gain(p,"cuda"),early.load_settings(p,a.checkpoint,a.checkpoint_sha256,"cuda"))
        render=lambda peers,w,weights:early.render(peers,w,"cuda",weights[0],shrink.source(p,peers),weights[1],arm)
    elif p["schema"]=="vocal-correction-shrinkage-v1":
        from . import vocal_correction_shrinkage as shrink
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "vocal_activity"
        if arm not in shrink.ARMS:cli.error("Select constant or vocal_activity shrinkage")
        load=lambda:(teacher_gain(p,"cuda"),shrink.load(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:shrink.render(peers,w,"cuda",weights[0],shrink.source(p,peers),weights[1])
    elif p["schema"]=="vocal-band-head-selection-v1":
        from . import vocal_band_heads as heads, projected_vocal_expert as projected
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "band_donors"
        if arm not in heads.ARMS:cli.error("Select one_donor or band_donors")
        load=lambda:(teacher_gain(p,"cuda"),projected.strength(p,"cuda"))
        def render(peers,w,weights):
            child=heads.load_donor(p,a.plan_sha256,peers,a.checkpoint,a.checkpoint_sha256,arm)
            return projected.render(peers,child,w,"cuda",*weights)
    elif p["schema"] in ("projected-vocal-expert-v1","vocal-priority-training-v1"):
        if p["schema"]=="vocal-priority-training-v1":
            from . import vocal_priority_training as projected
        else:
            from . import projected_vocal_expert as projected
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or projected.RECIPE.arms[-1]
        if arm not in projected.RECIPE.arms:cli.error("Select one of "+", ".join(projected.RECIPE.arms))
        load=lambda:(teacher_gain(p,"cuda"),projected.strength(p,"cuda"))
        def render(peers,w,weights):
            donor=projected.load_donor(p,a.plan_sha256,peers,a.checkpoint,a.checkpoint_sha256,arm)
            return projected.render(peers,donor,w,"cuda",*weights)
    elif p["schema"]=="residual-vocal-expert-v1":
        from . import residual_vocal_expert as expert
        from . import residual_vocal as vocal
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "reference"
        if arm not in expert.RECIPE.arms:cli.error("Select reference or fader_difference")
        load=lambda:(teacher_gain(p,"cuda"),vocal.frozen_gain(p,"cuda").item())
        def render(peers,w,weights):
            donor=expert.load_donor(p,a.plan_sha256,peers,a.checkpoint,a.checkpoint_sha256,arm)
            return expert.render(peers,donor,w,"cuda",*weights)
    elif p["schema"]=="residual-vocal-only-v1":
        from . import residual_vocal as vocal
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "constant"
        if arm not in (*vocal.ARMS,vocal.CONTROL):cli.error("Select constant, activity or frozen_vocal")
        load=lambda:(teacher_gain(p,"cuda"),vocal.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda"))
        render=lambda peers,w,weights:vocal.render(peers,w,"cuda",*weights,arm)
    elif p["schema"]=="mine-residual-other-v1":
        from . import residual_mining as mining
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "raw"
        if arm not in mining.PRACTICAL:cli.error("Select raw or odd residual mining")
        load=lambda:(teacher_gain(p,"cuda"),mining.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:mining.render(peers,w,"cuda",*weights,arm)
    elif p["schema"]=="rejected-bass-attribution-v1":
        from . import rejected_bass_attribution as allocation
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "projected"
        if arm not in allocation.ARMS:cli.error("Select constant or projected Drums attribution")
        load=lambda:(teacher_gain(p,"cuda"),allocation.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:allocation.render(peers,w,"cuda",*weights)
    elif p["schema"]=="vocal-cleared-bass-v1":
        from . import vocal_cleared_bass as cleared
        arm=a.arm or "full_voice"
        if arm not in cleared.DEPLOYABLE:cli.error("Select a reference-free vocal-cleared Bass arm")
        load=lambda:cleared.load_selection(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")
        render=lambda peers,w,weights:cleared.render(peers,w,"cuda",*weights,arm)
    elif p["schema"]=="polarity-reused-bass-v1":
        from . import polarity_reused_bass as reused
        arm=a.arm or "flipped_reuse"
        if arm not in reused.ARMS:cli.error("Select a registered second-pass Bass arm")
        load=lambda:reused.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm]
        render=lambda peers,w,weight:reused.render(peers,w,"cuda",weight,arm)
    elif p["schema"]=="stereo-symmetry-cascade-v1":
        from . import stereo_symmetry_cascade as symmetry
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "group"
        if arm not in symmetry.GROUPS:cli.error("Select swap, polarity or group symmetry")
        load=lambda:(teacher_gain(p,"cuda"),symmetry.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:symmetry.render(peers,w,"cuda",*weights,arm)
    elif p["schema"]=="task-trained-drum-conditioning-v1":
        from . import task_trained_drums as native
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "cascade"
        if arm not in native.RECIPE.arms:cli.error("Select reference or cascade Drums supervision")
        load=lambda:{"second_pass":teacher_gain(p,"cuda")}
        def render(peers,w,weights):
            net=native.load_deployed(p,a.plan_sha256,peers,a.checkpoint,a.checkpoint_sha256,arm)
            return method.render(net,w,"cuda",weights)
    elif p["schema"]=="native-mask-distillation-v1":
        from . import native_mask_distillation as native
        arm=a.arm or "distilled"
        if arm not in native.RECIPE.arms:cli.error("Select supervised or distilled native mask heads")
        load=lambda:None
        def render(peers,w,unused):
            model=native.load_deployed(p,a.plan_sha256,peers,a.checkpoint,a.checkpoint_sha256,arm)
            return native.render(model,w,"cuda")
    elif p["schema"]=="reciprocal-drums-bass-v1":
        from . import reciprocal_stems as reciprocal
        from .bandwise_drum_blend import teacher_gain
        arm=a.arm or "drums_only"
        if arm not in reciprocal.ARMS:cli.error("Select drums_only or reciprocal")
        load=lambda:(teacher_gain(p,"cuda"),reciprocal.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:reciprocal.render(peers,w,"cuda",*weights)
    elif p["schema"]=="bandwise-two-pass-bass-v1":
        from . import bandwise_drum_blend as bandwise
        arm=a.arm or "bands"
        if arm not in bandwise.ARMS:cli.error("Select fixed bands or context-dependent bands")
        load=lambda:(bandwise.teacher_gain(p,"cuda"),bandwise.load_weights(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:bandwise.render(peers,w,"cuda",*weights)
    elif p["schema"]=="memory-conditioned-bass-v1":
        from . import memory_bass as memory
        arm=a.arm or "distilled"
        if arm not in memory.ARMS:cli.error("Select a supervised or distilled memory head")
        load=lambda:(memory.load_static(p,"cuda"),memory.heads_from_checkpoint(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256,"cuda")[arm])
        render=lambda peers,w,weights:memory.render(peers,w,*weights,"cuda")
    elif p["schema"]=="partial-drum-input-v1":
        from . import partial_drum_input as partial
        if a.arm not in (None,"input"):cli.error("Select the input-conditioned model")
        load=lambda:partial.load_gain(p,a.checkpoint,a.checkpoint_sha256,a.plan_sha256)
        render=lambda peers,w,gain:partial.render(peers,w,"cuda",gain)
    elif p["schema"]=="drum-conditioned-bass-v1":
        arm=a.arm or "second_pass"
        if arm not in ("second_pass","direct"):cli.error("Select a practical cascade arm")
        load=lambda:method.calibrated(p,a.checkpoint,a.checkpoint_sha256,"cuda",plan_sha256=a.plan_sha256)
        render=lambda peers,w,weights:method.render(peers,w,"cuda",weights,arm)
    else:raise ValueError("Unrecognized Bass model plan")
    if not torch.cuda.is_available():raise RuntimeError("The cascade renderer requires CUDA")
    configure(p["seed"],"cuda")
    with sf.SoundFile(a.audio) as handle:
        if handle.samplerate!=44100 or handle.channels!=2 or not len(handle):raise ValueError("Use stereo 44.1 kHz audio")
        wave=torch.from_numpy(np.ascontiguousarray(handle.read(dtype="float32",always_2d=True).T))[None]
    weights=load()
    peers=fader_null.peer_models(systems(p,"cuda"))
    outputs=render(peers,wave,weights)[0]
    a.output.mkdir(parents=True,exist_ok=False)
    for stem,samples in zip(fader_null.SOURCES,outputs,strict=True):
        sf.write(a.output/(stem+".wav"),samples.numpy().T,44100,subtype="FLOAT")

if __name__=="__main__":main()

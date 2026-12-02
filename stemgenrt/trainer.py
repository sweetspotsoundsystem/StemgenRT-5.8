"""Portable training for the current streaming model and weighted objective.

Start a new run or resume a complete training checkpoint with its saved recipe.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
import math
import os
from pathlib import Path
import random
import signal
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoint import ParameterEMA, load_model, load_training_checkpoint, save_training_checkpoint, state_sha256
from .data import (AbsoluteIndexSampler, CROP_SAMPLES, WARMUP_SAMPLES, audio_sha,
                   batch_recipes, load_manifest, make_dataset, remix_batch, worker_init, policy as data_policy)
from .losses import grouped_update, _teacher_weight, _auxiliary_weight, source_index
from .model import StemgenRT58
from .compact import CompactSeparator, SOURCE_ORDER
from .banded import BandSeparator, extend_vocal_analysis
from .specialist import SpecialistSeparator, extend_bass_waveform, extend_drums_analysis


@dataclass(frozen=True)
class TrainingConfig:
    model_family: str = "released"
    compact_hidden_size: int = 384
    compact_layers: int = 3
    band_width: int = 96
    band_global_width: int = 192
    band_layers: int = 2
    band_feature_n_fft: int = 1024
    specialist_feature_n_fft: int | None = None
    specialist_waveform_basis: int | None = None
    target_source: str | None = None
    attention_window: int = 32
    past_filter: bool = False
    steps: int = 2000
    batch_size: int = 16
    microbatch_size: int = 16
    auxiliary_microbatch_size: int = 2
    crop_samples: int = 264576
    warmup_samples: int = 88064
    lr: float = 3e-5
    min_lr: float = 3e-6
    warmup: int = 100
    checkpoint_every: int = 50
    seed: int = 20261102
    data_seed: int = 60
    data_start: int = 0
    track_sampling: str = "uniform"
    root_weights: dict[str, float] | None = None
    vocal_active_probability: float = .85
    ema_decay: float = .995
    precision: str = "bf16"
    device: str = "cuda"
    workers: int = 2
    extra_ordinary_primary_sdr_weight: float = .2
    auxiliary_weight: float = .1
    residual_other_weight: float = 0.
    residual_peer_sha256: dict[str, str] | None = None
    teacher_coefficient: float = 0.
    teacher_checkpoint: str | None = None
    release_margin_weight: float = 0.
    bass_release_sha256: str | None = None
    release_margin_solo_multiplier: float = 1.
    bass_solo_sampling: str = "fixed"
    residual_other_sdr_weight: float = 0.
    vocal_midpoint_sha256: str | None = None

    @property
    def uses_residual_other(self):
        return bool(self.residual_other_weight or self.residual_other_sdr_weight)

    def validate(self):
        source_index(self.target_source)
        if self.model_family not in ("released", "compact", "banded", "specialist"):
            raise ValueError("Unknown model_family")
        if (type(self.compact_hidden_size) is not int or not 16 <= self.compact_hidden_size <= 1024
                or type(self.compact_layers) is not int or not 1 <= self.compact_layers <= 4):
            raise ValueError("Invalid compact backbone geometry")
        if self.model_family != "compact" and (self.compact_hidden_size != 384 or self.compact_layers != 3):
            raise ValueError("Compact geometry cannot configure another model family")
        if self.model_family in ("compact", "banded"):
            if self.target_source not in (None, "vocals"):
                raise ValueError("Compact and banded models support joint training or independent Vocals")
            if self.teacher_coefficient and (self.model_family, self.target_source) != ("banded", "vocals"):
                raise ValueError("This model family supports the online teacher only for independent banded Vocals")
        if (type(self.band_width) is not int or not 16 <= self.band_width <= 256
                or type(self.band_global_width) is not int or not 16 <= self.band_global_width <= 512
                or type(self.band_layers) is not int or not 1 <= self.band_layers <= 4):
            raise ValueError("Invalid band backbone geometry")
        if self.model_family not in ("banded", "specialist") and (self.band_width, self.band_global_width, self.band_layers) != (96, 192, 2):
            raise ValueError("Band geometry cannot configure another model family")
        if (type(self.band_feature_n_fft) is not int or self.band_feature_n_fft not in (1024, 4096)
                or (self.band_feature_n_fft == 4096
                    and (self.model_family != "banded" or self.target_source != "vocals"))):
            raise ValueError("Long band analysis requires the independent banded vocal model")
        if self.model_family in ("banded", "specialist") and self.precision != "fp32":
            raise ValueError("Banded experiments require precision=fp32")
        if self.model_family == "specialist":
            if self.target_source not in ("bass", "drums") or self.teacher_coefficient != 0.:
                raise ValueError("Specialists require bass or drums supervision without an online teacher")
            if (self.specialist_feature_n_fft is not None and
                    (type(self.specialist_feature_n_fft) is not int or self.specialist_feature_n_fft not in (1024, 4096))):
                raise ValueError("Invalid specialist feature FFT")
            if (self.specialist_waveform_basis is not None and
                    (type(self.specialist_waveform_basis) is not int or not 0 <= self.specialist_waveform_basis <= 512)):
                raise ValueError("Invalid specialist waveform basis")
        elif self.specialist_feature_n_fft is not None or self.specialist_waveform_basis is not None:
            raise ValueError("Specialist geometry cannot configure another model family")
        if self.past_filter is not False:
            raise ValueError("The current model does not use a past filter")
        if type(self.attention_window) is not int or self.attention_window != 32:
            raise ValueError("attention_window must be 32")
        if self.track_sampling != "uniform":
            raise ValueError("track_sampling must be uniform")
        _teacher_weight(self.teacher_coefficient)
        _auxiliary_weight(self.auxiliary_weight)
        from ._losses.residual_other import validate_recipe
        validate_recipe(self.residual_other_weight, self.residual_peer_sha256, sdr_weight=self.residual_other_sdr_weight,
                        target_source=self.target_source)
        pair = (self.model_family, self.target_source)
        if self.uses_residual_other and pair not in (("specialist","bass"),("banded","vocals")):
            raise ValueError("Residual Other supervision requires the Bass or vocal specialist")
        if self.vocal_midpoint_sha256 is not None:
            import re
            if (pair != ("banded","vocals") or not isinstance(self.vocal_midpoint_sha256,str)
                    or not re.fullmatch(r"[0-9a-f]{64}",self.vocal_midpoint_sha256)):
                raise ValueError("Require a complete vocal midpoint state SHA-256")
        from ._losses.release_margin import validate_recipe as validate_margin
        validate_margin(self.release_margin_weight, self.bass_release_sha256, solo_multiplier=self.release_margin_solo_multiplier)
        if self.release_margin_weight and (self.model_family != "specialist" or self.target_source != "bass"):
            raise ValueError("Release margin supervision requires a Bass specialist")
        from ._losses.solo_sampling import QUARTER_RATE_VERSION, VERSION as hard_solo_version
        if self.bass_solo_sampling not in ("fixed", hard_solo_version, QUARTER_RATE_VERSION):
            raise ValueError("Unknown Bass solo sampling mode")
        if self.bass_solo_sampling != "fixed" and not self.release_margin_weight:
            raise ValueError("Hard solo sampling requires the authenticated Bass release margin reference")
        if self.teacher_coefficient and (not self.teacher_checkpoint
                or self.extra_ordinary_primary_sdr_weight != .2):
            raise ValueError("Teacher training requires its checkpoint and extra_ordinary_primary_sdr_weight=0.2")
        if (type(self.extra_ordinary_primary_sdr_weight) not in (float, int)
                or self.extra_ordinary_primary_sdr_weight not in (0., .2)):
            raise ValueError("extra_ordinary_primary_sdr_weight must be 0 or 0.2")
        for name in ("steps", "batch_size", "microbatch_size", "auxiliary_microbatch_size", "checkpoint_every"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(name + " must be a positive integer")
        for name in ("seed", "data_seed", "data_start", "warmup", "workers"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(name + " must be a nonnegative integer")
        if (self.batch_size != 16 or self.microbatch_size > 16 or self.auxiliary_microbatch_size > 2
                or self.crop_samples != CROP_SAMPLES or self.warmup_samples != WARMUP_SAMPLES):
            raise ValueError("Use the current B16 ordinary / B2 auxiliary, six-second context geometry")
        if self.data_start % self.batch_size:
            raise ValueError("data_start must align with the 16-example remix group")
        if self.warmup >= self.steps:
            raise ValueError("Learning-rate warmup must end before the configured horizon")
        for name in ("lr", "min_lr", "vocal_active_probability", "ema_decay"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(name + " must be finite")
        if not (0 < self.min_lr <= self.lr and 0 <= self.vocal_active_probability <= 1 and 0 <= self.ema_decay < 1):
            raise ValueError("Invalid learning-rate, activity or EMA configuration")
        device = torch.device(self.device)
        if device.type not in ("cpu", "cuda") or self.precision not in ("fp32", "bf16"):
            raise ValueError("Use CPU FP32 or CUDA FP32/BF16")
        if device.type == "cpu" and self.precision != "fp32":
            raise ValueError("CPU training requires precision=fp32")
        if self.root_weights is not None and (not self.root_weights or any(
                not isinstance(k, str) or type(v) not in (float, int) or not math.isfinite(v) or v <= 0
                for k, v in self.root_weights.items())):
            raise ValueError("Root weights must be positive finite numbers")
        return self


def learning_rate(step, config):
    """Original warmup/cosine schedule indexed by completed updates."""
    if not 0 <= step < config.steps:
        raise ValueError("Step lies outside the configured schedule")
    if step < config.warmup:
        return config.lr * (step + 1) / config.warmup
    phase = (step - config.warmup) / max(1, config.steps - 1 - config.warmup)
    return config.min_lr + .5 * (config.lr - config.min_lr) * (1 + math.cos(math.pi * phase))


def configure_determinism(config):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(config.seed)
    np.random.seed(config.seed % 2**32)
    torch.manual_seed(config.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device(config.device)
    if device.type == "cuda":
        if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in (":4096:8", ":16:8"):
            raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        torch.cuda.set_device(device)
        if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("The selected CUDA device does not support BF16")
    return device


def _json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def train(config, manifest, output, *, checkpoint=None, resume=None, sha256=None,
          role="ema", stop_after=None, validation_manifest=None,
          replay_journal=None, replay_sha256=None, drums_checkpoint=None, vocals_checkpoint=None,
          bass_release_checkpoint=None, vocal_residual_peers=None, vocal_midpoint_start=None):
    """Start or exactly resume a finite run into a new output directory.

    Initializing from a checkpoint starts fresh Adam/EMA; --resume restores all
    optimizer, average, RNG and absolute crop-address state. A signal finishes
    the current optimizer update before saving a resumable endpoint.
    """
    config.validate()
    peer_paths = (drums_checkpoint, vocals_checkpoint)
    bass_loss = config.uses_residual_other and config.target_source == "bass"
    vocal_loss = config.uses_residual_other and config.target_source == "vocals"
    if any((path is not None) != bass_loss for path in peer_paths) or (vocal_residual_peers is not None) != vocal_loss:
        raise ValueError("Supply the frozen peer checkpoints or vocal peer context matching the residual Other recipe")
    if (vocal_midpoint_start is not None) != (config.vocal_midpoint_sha256 is not None and resume is None):
        raise ValueError("A fresh vocal midpoint stage requires both original training endpoints")
    if vocal_midpoint_start is not None and (checkpoint is None or role != "ema" or len(vocal_midpoint_start)!=4):
        raise ValueError("Start the vocal midpoint from its released EMA and two matched continuation checkpoints")
    if (bass_release_checkpoint is not None) != bool(config.release_margin_weight):
        raise ValueError("Supply the reference Bass checkpoint exactly when release margin supervision is enabled")
    if checkpoint is not None and resume is not None:
        raise ValueError("Choose one checkpoint initialization or exact resume")
    if (checkpoint is not None or resume is not None) and sha256 is None:
        raise ValueError("Supply the checkpoint's expected SHA-256")
    if (replay_journal is None) != (replay_sha256 is None) or (replay_journal is not None and resume is None and vocal_midpoint_start is None):
        raise ValueError("Replay verification requires an exact resume or authenticated vocal midpoint and both journal arguments")
    if role not in ("raw", "ema"):
        raise ValueError("Checkpoint role must be raw or ema")
    stop = config.steps if stop_after is None else stop_after
    if type(stop) is not int or not 0 < stop <= config.steps:
        raise ValueError("stop_after must lie within the original schedule")
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new output directory; preserve previous runs: " + str(output))
    corpus = load_manifest(manifest, expected_split="train")
    root_weights = config.root_weights or corpus.root_weights
    config = replace(config, root_weights=dict(root_weights)).validate()
    if config.model_family == "specialist":
        config = replace(config,
            specialist_feature_n_fft=(4096 if config.target_source == "bass" else 1024)
                if config.specialist_feature_n_fft is None else config.specialist_feature_n_fft,
            specialist_waveform_basis=(0 if config.target_source == "bass" else 256)
                if config.specialist_waveform_basis is None else config.specialist_waveform_basis).validate()
    config_dict = asdict(config)
    if config.vocal_midpoint_sha256 is None:
        config_dict.pop("vocal_midpoint_sha256")
    if config.bass_solo_sampling == "fixed":
        config_dict.pop("bass_solo_sampling")
    if config.release_margin_solo_multiplier == 1.:
        config_dict.pop("release_margin_solo_multiplier")
    if not config.release_margin_weight:
        config_dict.pop("release_margin_weight")
        config_dict.pop("bass_release_sha256")
    if not config.residual_other_sdr_weight:
        config_dict.pop("residual_other_sdr_weight")
    if not config.uses_residual_other:
        config_dict.pop("residual_other_weight")
        config_dict.pop("residual_peer_sha256")
    if config.band_feature_n_fft == 1024:
        config_dict.pop("band_feature_n_fft")
    if config.model_family not in ("banded", "specialist"):
        for key in ("band_width", "band_global_width", "band_layers"):
            config_dict.pop(key)
    if config.model_family != "specialist":
        for key in ("specialist_feature_n_fft", "specialist_waveform_basis"):
            config_dict.pop(key)
    if config.model_family != "compact":
        for key in ("compact_hidden_size", "compact_layers"):
            config_dict.pop(key)
    if config.model_family == "released":
        config_dict.pop("model_family")
    if config.target_source is None:
        config_dict.pop("target_source")
    # Preserve the exact configuration identity of existing baseline checkpoints.
    if not config.past_filter:
        config_dict.pop("past_filter")
    if config.attention_window == 32:
        config_dict.pop("attention_window")
    if config.track_sampling == "uniform":
        config_dict.pop("track_sampling")
    if config.extra_ordinary_primary_sdr_weight == 0:
        config_dict.pop("extra_ordinary_primary_sdr_weight")
    if config.auxiliary_weight == .1:
        config_dict.pop("auxiliary_weight")
    config_dict.pop("teacher_checkpoint")
    teacher_provider = None
    if config.teacher_coefficient:
        from .teacher import CPUTrainingTeacher
        teacher_provider = CPUTrainingTeacher(config.teacher_checkpoint, coefficient=config.teacher_coefficient)
        teacher_provider._load()
        config_dict["teacher_supervision"] = teacher_provider.specification
    else:
        config_dict.pop("teacher_coefficient")
    # Dict equality/canonical JSON hashes ignore insertion order, but the
    # counter-addressed sampler assigns intervals in this explicit order.
    data_identity = {"manifest_sha256": corpus.sha256,
                     "sampling_root_order": list(root_weights)}
    if validation_manifest is not None:
        from .data import require_disjoint
        validation = load_manifest(validation_manifest, expected_split="valid")
        require_disjoint(corpus.tracks, validation.tracks)
        data_identity["validation_manifest_sha256"] = validation.sha256
    device = configure_determinism(config)
    residual_other = None
    if vocal_loss:
        from ._losses.residual_other import VocalResidualOtherLoss
        residual_other = VocalResidualOtherLoss(config.residual_other_weight, config.residual_peer_sha256,
            peers_file=vocal_residual_peers, device=device, sdr_weight=config.residual_other_sdr_weight)
    if bass_loss:
        from ._losses.residual_other import ResidualOtherLoss
        residual_other = ResidualOtherLoss(config.residual_other_weight, config.residual_peer_sha256,
                                           drums_checkpoint=drums_checkpoint, vocals_checkpoint=vocals_checkpoint,
                                           device=device, sdr_weight=config.residual_other_sdr_weight)
    release_margin = None
    if config.release_margin_weight:
        from ._losses.release_margin import BassReleaseMargin
        release_margin = BassReleaseMargin(config.release_margin_weight, config.bass_release_sha256,
                                           checkpoint=bass_release_checkpoint, device=device,
                                           solo_multiplier=config.release_margin_solo_multiplier)
    step = 0
    if resume is not None:
        restored = load_training_checkpoint(resume, sha256=sha256, config=config_dict,
            data_identity=data_identity, device=device, precision=config.precision, restore_rng=True)
        model, optimizer, ema = restored.model, restored.optimizer, restored.ema
        step = restored.step
        if restored.next_sample_index != config.data_start + step * config.batch_size:
            raise ValueError("Restored sample cursor disagrees with its schedule")
        if not 0 <= step < stop:
            raise ValueError("Resume must precede the requested stopping point")
    else:
        if checkpoint:
            model = load_model(checkpoint, expected_sha256=sha256, role=role)
            if vocal_midpoint_start is not None:
                from .vocal_mask_calibration import midpoint
                from .vocal_low_rate_repeat import load_endpoints
                a, ha, b, hb = vocal_midpoint_start
                models, ids = load_endpoints(model, {"original":{"path":a,"sha256":ha},"repeat":{"path":b,"sha256":hb}})
                model = midpoint(models)
                del models
                if state_sha256(model.state_dict()) != config.vocal_midpoint_sha256:
                    raise ValueError("Authenticated vocal midpoint differs from the registered starting state")
                model.provenance["current_stage_vocal_midpoint"] = {"state_sha256":config.vocal_midpoint_sha256,"endpoints":ids}
            else:
                model.provenance.pop("current_stage_vocal_midpoint", None)
            if (config.model_family == "banded" and config.target_source == "vocals"
                    and config.band_feature_n_fft == 4096 and type(model) is BandSeparator
                    and model.feature_n_fft == 1024):
                model = extend_vocal_analysis(model)
            if (config.model_family == "specialist" and config.target_source == "bass"
                    and config.specialist_waveform_basis and type(model) is SpecialistSeparator
                    and model.sources == ("bass",) and model.waveform_basis == 0):
                model = extend_bass_waveform(model, waveform_basis=config.specialist_waveform_basis)
            if (config.model_family == "specialist" and config.target_source == "drums"
                    and config.specialist_feature_n_fft == 4096 and type(model) is SpecialistSeparator
                    and model.sources == ("drums",) and model.feature_n_fft == 1024):
                model = extend_drums_analysis(model)
            from .checkpoint import _validate_geometry_config
            _validate_geometry_config(config_dict, model)
        elif config.model_family == "compact":
            model = CompactSeparator(sources=("vocals",) if config.target_source == "vocals" else SOURCE_ORDER,
                hidden_size=config.compact_hidden_size, layers=config.compact_layers)
        elif config.model_family == "banded":
            model = BandSeparator(sources=("vocals",) if config.target_source == "vocals" else SOURCE_ORDER,
                band_width=config.band_width, global_width=config.band_global_width, layers=config.band_layers,
                feature_n_fft=config.band_feature_n_fft)
        elif config.model_family == "specialist":
            model = SpecialistSeparator(source=config.target_source, band_width=config.band_width,
                global_width=config.band_global_width, layers=config.band_layers,
                feature_n_fft=config.specialist_feature_n_fft, waveform_basis=config.specialist_waveform_basis)
        else:
            model = StemgenRT58()
        if type(model) in (CompactSeparator, BandSeparator, SpecialistSeparator):
            model.provenance.update(parent_training_updates=model.provenance.get("training_updates", 0),
                                    current_stage_updates=0)
        model.to(device).train().requires_grad_(True)
        model.training_precision = config.precision
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, foreach=False)
        ema = ParameterEMA(model, decay=float(config.ema_decay))
        model.provenance = {**getattr(model, "provenance", {}),
                           "branch_memory_current_stage_augmentation": data_policy(config.track_sampling)}
        if residual_other is not None:
            model.provenance["current_stage_residual_other"] = residual_other.specification
        else:
            model.provenance.pop("current_stage_residual_other", None)
        if release_margin is not None:
            model.provenance["current_stage_bass_release_margin"] = release_margin.specification
        else:
            model.provenance.pop("current_stage_bass_release_margin", None)
        if config.bass_solo_sampling != "fixed":
            from ._losses.solo_sampling import specification as solo_sampling_spec
            model.provenance["current_stage_bass_solo_sampling"] = {
                **solo_sampling_spec(config.bass_solo_sampling), "reference_sha256": config.bass_release_sha256}
        else:
            model.provenance.pop("current_stage_bass_solo_sampling", None)
        if teacher_provider is not None or getattr(model, "provenance", {}).get("branch_memory_current_stage_teacher_supervision"):
            from .teacher import attach
            attach(model, teacher_provider.specification if teacher_provider is not None else None)
    model.train().requires_grad_(True)
    model.training_precision = config.precision
    initial_step = step
    replay = None
    if replay_journal is not None:
        from .recovery import ReplayVerifier
        replay = ReplayVerifier(replay_journal, sha256=replay_sha256,
                                resume_step=step, schedule_steps=config.steps)
    fixed = {name: tensor.detach().clone() for name, tensor in model.named_buffers()}
    final_index = config.data_start + stop * config.batch_size
    dataset = make_dataset(corpus, config_dict, final_index)
    loader = DataLoader(dataset, batch_size=config.batch_size, num_workers=config.workers,
        sampler=AbsoluteIndexSampler(config.data_start + step * config.batch_size, final_index),
        pin_memory=device.type == "cuda", worker_init_fn=worker_init,
        generator=torch.Generator().manual_seed(config.seed + 1),
        **({"multiprocessing_context": "spawn", "prefetch_factor": 2} if config.workers else {}))
    output.mkdir(parents=True, exist_ok=False)
    _json(output / "config.json", config_dict)
    _json(output / "inputs.json", {"data": data_identity, "initialization": str(resume or checkpoint or "scratch"),
        "checkpoint_sha256": sha256, "resumed_from_step": step, "device": str(device),
        "torch_version": str(torch.__version__), "model_state_sha256": state_sha256(model.state_dict())})
    requested_stop = False
    def request_stop(signum, frame):
        nonlocal requested_stop
        requested_stop = True
    previous_handlers = {}
    # Signal handlers are only legal in the main thread; library callers may
    # own cancellation themselves. No global handlers are left behind.
    import threading
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGINT):
            previous_handlers[sig] = signal.signal(sig, request_stop)
    began = time.monotonic()
    saved = None
    def save():
        if replay is not None:
            replay.verify_source()
        receipt = save_training_checkpoint(output / "checkpoint.pt", model, optimizer, ema,
            step=step, next_sample_index=config.data_start + step * config.batch_size,
            config=config_dict, data_identity=data_identity,
            metadata={"torch_version": str(torch.__version__), "device_type": device.type,
                      **({"replay_verification": replay.report()} if replay is not None else {})})
        from .peer_readout_training import save as save_json
        save_json(output / "latest-checkpoint.json", receipt)
        return receipt
    try:
        with (output / "metrics.jsonl").open("x", buffering=1) as journal:
            for mixture, targets in loader:
                if requested_stop:
                    break
                first = config.data_start + step * config.batch_size
                optimizer.param_groups[0]["lr"] = learning_rate(step, config)
                before = audio_sha(mixture, targets)
                mixture, targets, _, _ = remix_batch(mixture, targets, seed=config.seed, first_sample_index=first)
                after = audio_sha(mixture, targets)
                teacher_options, teacher_metadata = {}, {}
                if teacher_provider is not None:
                    from .teacher import supervision_sha, validate_checkpoint
                    validate_checkpoint(config_dict, model.provenance)
                    teacher_targets = teacher_provider.render(mixture)
                    teacher_metadata = {
                        "teacher_supervision_sha256": supervision_sha(teacher_provider.specification),
                        "teacher_targets_sha256": state_sha256({"teacher_targets": teacher_targets})}
                    teacher_options = {"teacher_coefficient": config.teacher_coefficient,
                                       "teacher_targets": teacher_targets.to(device)}
                    del teacher_targets
                solo_options = {}
                if config.bass_solo_sampling != "fixed":
                    from ._losses.solo_sampling import select_for_update
                    selection = select_for_update(release_margin.model, targets[:, 1], step=step + 1,
                        version=config.bass_solo_sampling, warmup_samples=config.warmup_samples, microbatch=config.microbatch_size)
                    solo_options["solo_index"] = selection["selected_index"]
                update = grouped_update(model, optimizer, ema, mixture, targets, step=step + 1,
                    warmup_samples=config.warmup_samples, ordinary_microbatch=config.microbatch_size,
                    auxiliary_microbatch=config.auxiliary_microbatch_size,
                    extra_ordinary_primary_sdr_weight=config.extra_ordinary_primary_sdr_weight,
                    auxiliary_weight=config.auxiliary_weight,
                    target_source=config.target_source, residual_other=residual_other,
                    release_margin=release_margin, **teacher_options, **solo_options)
                if solo_options:
                    update["bass_solo_selection"] = selection
                del teacher_options
                step += 1
                if type(model) in (CompactSeparator, BandSeparator, SpecialistSeparator):
                    model.provenance.update(current_stage_updates=step,
                        training_updates=model.provenance["parent_training_updates"] + step)
                if any(not torch.equal(tensor, fixed[name]) for name, tensor in model.named_buffers()):
                    raise RuntimeError("Training modified a fixed model buffer")
                row = {**update, **teacher_metadata, "lr": optimizer.param_groups[0]["lr"], "first_sample_index": first,
                    "next_sample_index": first + config.batch_size, "pitch_tempo_recipes": batch_recipes(config_dict, first),
                    "before_remix_audio_sha256": before, "after_remix_audio_sha256": after,
                    "elapsed_seconds": time.monotonic() - began}
                if replay is not None:
                    replay.compare(row)
                journal.write(json.dumps(row, allow_nan=False) + "\n")
                journal.flush()
                os.fsync(journal.fileno())
                print(json.dumps({"step": step, "loss": update["weighted_loss"], "lr": row["lr"]}), flush=True)
                if step % config.checkpoint_every == 0 or requested_stop or step == stop:
                    saved = save()
                if requested_stop:
                    break
        if step > initial_step and (saved is None or saved["step"] != step):
            saved = save()
        result = {"status": "interrupted" if requested_stop else "completed", "step": step,
            "schedule_steps": config.steps, "resumed_from_step": initial_step,
            "next_sample_index": config.data_start + step * config.batch_size, "checkpoint": saved,
            "elapsed_seconds": time.monotonic() - began}
        if not requested_stop and step != stop:
            raise RuntimeError("Input data ended before the requested training endpoint")
        if replay is not None:
            replay.verify_source()
            result["replay_verification"] = replay.report()
        _json(output / "result.json", result)
        return result
    finally:
        for sig, previous in previous_handlers.items():
            signal.signal(sig, previous)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--resume", type=Path)
    source.add_argument("--scratch", action="store_true")
    parser.add_argument("--sha256", help="Required expected digest for --checkpoint or --resume")
    parser.add_argument("--role", choices=("raw", "ema"), default="ema", help="Weight role for fresh-Adam initialization")
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--replay-journal", type=Path, help="Verify repeated updates against a previous run's journal")
    parser.add_argument("--replay-sha256", help="Expected digest of the complete original journal file")
    parser.add_argument("--drums-checkpoint", type=Path, help="Frozen Drums EMA for residual Other training")
    parser.add_argument("--vocals-checkpoint", type=Path, help="Frozen Vocals EMA for residual Other training")
    parser.add_argument("--teacher-checkpoint", type=Path, help="Local path to the pinned training teacher in an enabled recipe")
    parser.add_argument("--bass-release-checkpoint", type=Path, help="Frozen Bass EMA for release margin training")
    parser.add_argument("--vocal-residual-peers", type=Path, help="Frozen Drums and filtered Bass context for a vocal residual loss")
    parser.add_argument("--vocal-midpoint-start", nargs=4, metavar=("ORIGINAL","SHA_A","REPEAT","SHA_B"),
                        help="Construct a fresh training initialization from two complete matched vocal EMAs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = TrainingConfig(**json.loads(args.config.read_text()))
    if args.teacher_checkpoint is not None:
        if not config.teacher_coefficient:
            parser.error("An explicit teacher checkpoint requires an enabled training recipe")
        config = replace(config, teacher_checkpoint=str(args.teacher_checkpoint))
    result = train(config, args.manifest, args.output,
        checkpoint=args.checkpoint, resume=args.resume, sha256=args.sha256, role=args.role,
        stop_after=args.stop_after, validation_manifest=args.validation_manifest,
        replay_journal=args.replay_journal, replay_sha256=args.replay_sha256,
        drums_checkpoint=args.drums_checkpoint, vocals_checkpoint=args.vocals_checkpoint,
        bass_release_checkpoint=args.bass_release_checkpoint, vocal_residual_peers=args.vocal_residual_peers,
        vocal_midpoint_start=args.vocal_midpoint_start)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()

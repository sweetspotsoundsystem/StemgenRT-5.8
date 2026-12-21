"""Build the local, reference-timing controlled study from authenticated inputs.

This module only prepares plans. It never loads a trained mixed-catalogue
model as an initialization or starts training. The caller supplies all local
evidence, including the hash of the control plan and the reference crop proofs.
"""
from pathlib import Path

from . import aligned_balance as trial, artist_schedule as schedule
from . import studio_balance as studio
from .peer_readout_training import allowed, read, sha
from .studio_balance import require

SHARED = ("models", "manifest", "training_runtime", "gpu_uuid", "allocation",
          "warmup_samples", "scored_samples")


def _load(binding):
    path = Path(binding["path"])
    require(path.is_file() and path.resolve() == path and sha(path) == binding["sha256"],
            "Missing or changed input")
    return read(path)


def retained_features(plan, original):
    """Read only the old feature receipts for examples with unchanged supervised targets."""
    count = 4 if plan["stage"] == "attention" else 16
    require(plan["stage"] in trial.STAGES, "Unknown training stage")
    result = []
    for page in range(count):
        keep = trial.retained_indices(plan, page)
        rows = read(Path(original) / f"features-{page}.json")["clips"]
        selected = {str(row["index"]): row["sha256"] for row in rows if row["index"] in keep}
        require(len(selected) == len(keep), "Missing control feature receipts")
        result.append(selected)
        trial.compare_page(plan | {"retained": result}, page, rows)
    return result


def treatment(reference, earlier, enrollment, correction):
    """Use zero or 96 new artists. Rebuild both the schedule and the correction scope."""
    require(len(enrollment["additional"]) in (0, 96), "Unexpected roster size")
    table = trial.table_from_reference(reference, earlier, enrollment["additional"])
    material = trial.corpus(table)
    commercial = [s for s in material["fit_songs"] if schedule.commercial(s)]
    require(len(commercial) == 32 + len(enrollment["additional"])
            and {s["id"] for s in commercial} == set(enrollment["proofs"]),
            "Missing or surplus commercial proof")
    affected = [s["id"] for s in commercial if s["source_sha256"] == correction["source"]]
    require(len(affected) == 1, "Correction must apply to a single retained recording")
    return table, material, affected[0]


def stage(path, *, references, prior_attention, source_bindings, protocol, stop_files,
          cache_dir=None):
    """Construct one stage for aligned_balance.validate, without writing it.

    Use an absolute path ending in attention/experiment-plan.json or
    balance/experiment-plan.json. The latter requires its completed attention
    sibling. Bind the complete local sources and use the same protocol for
    both stages. The caller adds any local monitoring metadata, then persists
    the plan in insertion order and calls aligned_balance.validate.
    """
    path = Path(path)
    label = path.parent.name
    require(path.resolve() == path and path.name == "experiment-plan.json"
            and label in trial.STAGES, "Bad plan location")
    require(stop_files and source_bindings and protocol, "Missing run safeguards")
    allowed({"stop_files": stop_files})
    require(set(references) == set(trial.AlignedTrial.extra_bindings), "Missing study references")
    original, earlier, enrollment, repair = (
        _load(references[k]) for k in trial.AlignedTrial.extra_bindings)
    first = _load(prior_attention)
    require(first["parent_hashes"] == studio.attention.data.RELEASE
            and original["schedule_source"] == references["earlier"]
            and original["live_contract"] == studio.balance.LIVE
            and all(original[k] == first[k] for k in (*SHARED, "fit_songs", "schedule",
                "order", "seed", "parent_hashes", "live_contract", "schedule_source")),
            "Unmatched control stages")
    table, material, affected = treatment(original, earlier, enrollment, repair)
    sources = {str(k): v for k, v in source_bindings.items()}
    trainer = str(Path(trial.__file__).resolve())
    require(sources.get(trainer) == sha(trainer), "Bind the active training code")
    plan = {k: original[k] for k in SHARED}
    plan.update(trial.config(label, material))
    require(original["seed"] == plan["seed"], "Unexpected control seed")
    plan.update({k: material[k] for k in trial.TABLE_KEYS})
    plan.update(template=table, references=references, audio=enrollment["proofs"],
                repair=repair, affected_id=affected, cache_dir=cache_dir, protocol=protocol,
                source_bindings=sources, stop_files=list(stop_files),
                trainer_source={"path": trainer, "sha256": sources[trainer]})
    inputs = [*plan["models"].values(), plan["manifest"], *references.values()]
    plan["input_bindings"] = {value["path"]: value["sha256"] for value in inputs}
    if label == "balance":
        plan["visits"] = material["visits"]
        start = path.parent.parent / "attention/experiment-plan.json"
        plan["seeds"] = {"start": {"path": str(start), "sha256": sha(start)}}
        plan["input_bindings"].update(trial.check_seed(plan, path))
    previous = prior_attention if label == "attention" else references["original"]
    records = Path(previous["path"]).parent / "records"
    endpoint = read(records / "endpoint.json")
    require(endpoint["plan_sha256"] == previous["sha256"] and endpoint["device"] == "cuda:0"
            and endpoint["parents"] == original["parent_hashes"], "Invalid control endpoint")
    fingerprints = (studio.attention.signature(records, previous["sha256"], 2240)
                    if label == "attention" else
                    studio.balance.data.inventory(original, previous["sha256"], records, 2240))
    require(endpoint["feature_sha256"] == fingerprints, "Changed control features")
    plan["retained"] = retained_features(plan, records)
    trial.validate_media(plan)
    studio.check_sources(plan)
    allowed(plan)
    return plan

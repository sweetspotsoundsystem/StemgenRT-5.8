"""Check grouped and repeated paths through the actual source review CLI."""
import json
from pathlib import Path
import runpy
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "sync_research.py"


def invoke(monkeypatch, manifest, paths, *, write=False):
    ns = runpy.run_path(str(SCRIPT))
    argv = [str(SCRIPT), "--source-root", "live", "--production-root", "helpers",
            "--active-plan", "live/plan.json", "--manifest", str(manifest), *paths]
    if write:
        argv.append("--write")

    def capture(source, production, active, *, extra_sources):
        assert (source, production, active) == (Path("live"), Path("helpers"), Path("live/plan.json"))
        return {"research_files": [str(x) for x in extra_sources], "public_files": []}

    monkeypatch.setitem(ns["main"].__globals__, "comparison", capture)
    monkeypatch.setitem(ns["main"].__globals__, "ROOT", manifest.parent / "public")
    monkeypatch.setattr(sys, "argv", argv)
    ns["main"]()


@pytest.mark.parametrize("n", [1, 7, 2500])
def test_grouped_source_inventory_retains_each_path(monkeypatch, tmp_path, n):
    inventory = tmp_path / "local.json"
    names = [f"training study/{i}/step.py" for i in range(n)]
    repeated = [x for path in names for x in ("--extra-source", path)]
    grouped = ["--extra-source", *names]
    invoke(monkeypatch, inventory, grouped, write=True)
    assert json.loads(inventory.read_text())["research_files"] == names
    invoke(monkeypatch, inventory, repeated)
    if n > 1:
        invoke(monkeypatch, inventory, ["--extra-source", names[0], "--extra-source", *names[1:]])
    with pytest.raises(ValueError, match="differ"):
        invoke(monkeypatch, inventory, [*grouped, "another.cpp"])


def test_extra_paths_remain_optional(monkeypatch, tmp_path):
    inventory = tmp_path / "local.json"
    invoke(monkeypatch, inventory, [], write=True)
    assert json.loads(inventory.read_text())["research_files"] == []
    with pytest.raises(SystemExit):
        invoke(monkeypatch, inventory, ["--extra-source"])


def test_grouped_options_check_each_source_and_preserve_bound_files(monkeypatch, tmp_path):
    ns = runpy.run_path(str(SCRIPT))
    live, public, helpers = (tmp_path / k for k in ("live", "public", "helpers"))
    helpers.mkdir()
    public.mkdir()
    (live / "research" / "direct").mkdir(parents=True)
    for filename in ("full_config.json", "corpus_config.json"):
        (helpers / filename).write_text("{}")
    trainer = live / "fit.py"
    trainer.write_text("# training")
    extras = [live / "held out.cpp", live / "scoring.py"]
    for x in extras:
        x.write_text("# source")
    plan = live / "plan.json"
    plan.write_text(json.dumps({"source_bindings": {str(trainer): ns["digest"](trainer)}}))
    manifest = tmp_path / "inventory.json"
    main = ns["main"]
    # Only the list from Git is synthetic. Exercise all path and hash checks.
    monkeypatch.setitem(main.__globals__, "working_files", lambda root: [])
    monkeypatch.setitem(main.__globals__, "ROOT", public)
    args = [str(SCRIPT), "--source-root", str(live), "--production-root", str(helpers),
            "--active-plan", str(plan), "--manifest", str(manifest)]
    paths = [extras[0].name, str(extras[1])]
    monkeypatch.setattr(sys, "argv", [*args, "--extra-source", *paths, "--write"])
    main()
    names = json.loads(manifest.read_text())["research_files"]
    assert set(names) == {"production/full_config.json", "production/corpus_config.json",
                          "repository/fit.py", "repository/held out.cpp", "repository/scoring.py"}
    assert names["repository/fit.py"]["bound_by_active_plan"]
    monkeypatch.setattr(sys, "argv", [*args, "--extra-source", paths[0], "--extra-source", paths[1]])
    main()
    extras[1].write_text("# changed")
    with pytest.raises(ValueError, match="differ"):
        main()
    trainer.write_text("# changed")
    with pytest.raises(ValueError, match="Active plan source changed"):
        main()

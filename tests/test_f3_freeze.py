"""scripts/f3_freeze.py (spec 19.5, 19.7b item 9, 19.7c item 10, A-65, A-68, A-69). Written before the script.

API under test (no network, no client, no tag creation, nothing for seeds 8000-8099):
    class FreezeError(Exception)
    EXPECT: dict   reviewed constant, read at call time (tests monkeypatch it):
        rule {a_I 1.5, a_N 1.0, r 0, a_E 2.5, ttl 3}, heuristic {m 2, k 3, s 2}, pd {eta_E 0.1, lam0 0},
        thresholds_sha256 (1ad7b4e4...2ac6),
        llm_model "qwen/qwen3.8-27b", cap 2500, pacing {p_base 1.0, p_max 8.0, N 5},
        cache_dir None, retry_429_s []
    build_frozen(items, root, *, timestamp=None, git_commit=None, git=None) -> dict
        items (paths relative to root or absolute):
          "files": {group: [path, ...]}  groups weights, configs, thresholds, selections, prompts,
                                         scripts; each required and non-empty
          weights: exactly 3 files (a 4th .pt is refused), each named final.pt, under
                   fast_loop_gru_seed{0,1,2}/
          prompts: must include prompt_m4_fixture.txt, prompt_m4_worstcase.txt, prompt_report.json,
                   system_message.txt (matched by basename)
          thresholds group holds ONE thresholds.json in the REAL layout (results/m4_thresholds_*_frozen):
            {"manifest": {"checkpoints": {"<run path>/fast_loop_gru_seedK":
                                          {"algo": ..., "final_pt_sha256": hex}}, ...}, "checkpoints": {...}}
            The sha of weights .../fast_loop_gru_seedK/final.pt must equal
            manifest.checkpoints[<key whose basename is fast_loop_gru_seedK>].final_pt_sha256.
          selections group holds exactly the three REAL files (matched by basename), values under `choice`:
            selection_rule.json       choice {a_I, a_N, r, ...}  == EXPECT["rule"] a_I, a_N, r
            selection_heuristic.json  choice {m, k, s, ...}      == EXPECT["heuristic"]
            selection_pd.json         choice {eta_E, lam0, ...}  == EXPECT["pd"]
            (a_E and ttl are not in the files: they are the RuleArbiter defaults, see the test that builds
            scripts/f3_reselect.py build_rule.) No checkpoint sha in the selections files.
          "counter_path": path  parent dir may exist or not; the file must NOT exist and the parent
                                must not be a file (FreezeError otherwise)
          "pacing", "cap", "rule", "llm_model", "cache_dir" (None is kept as JSON null),
          "retry_429_s": all required and checked against EXPECT (mismatch -> FreezeError)
          any other key is copied verbatim, but may not be sha256 / counter_path_absent / git_commit
          seed guard: an integer 8000-8099 (also inside lists/dicts) under a key whose name contains
          "seed", or a path component containing a seed as a whole token (regex
          (?<![0-9a-f])80\\d\\d(?![0-9a-f])) -> FreezeError. 64-hex strings and floats (0.8012) never trigger.
        verification: thresholds.json sha256 == EXPECT["thresholds_sha256"]; selection `choice` values
          equal EXPECT; manifest.checkpoints final_pt_sha256 == sha256 of the listed final.pt files.
        git (list[str] -> str; raises on failure): if given, scripts and configs files must be tracked
          (`ls-files --error-unmatch PATH`) and not listed by `status --porcelain --untracked-files=no`
          (error even with allow-dirty). Results groups (gitignored) are hashed only.
        returns {"sha256": {group: {path_as_given: hexdigest}}, "prompts_rendered": {basename: hex},
                 "items": copy of items, "items_sha256": sha256(json.dumps(items, sort_keys=True,
                 separators=(",", ":"))), "counter_path", "counter_path_absent": True,
                 "git_commit", "timestamp", "dirty": False, ...items extras}
    main(argv, git=None) -> int
        argv: --items items.json --root DIR --out NEW_DIR [--allow-dirty]
        NEW_DIR (e.g. results/f3_frozen_<date>/record) must not exist; its parent may exist (with the
        renderer's prompts/ sibling). git is the only git access (default: subprocess `git`), calls
        limited to status, rev-parse, ls-files, check-ignore; dirty check is exactly
        `status --porcelain --untracked-files=no`. Writes NEW_DIR/frozen.json; with --allow-dirty
        records dirty: true and dirty_status (the status lines). Returns 0 on success, nonzero on
        refusal (leaving no NEW_DIR). Never runs `git tag`."""

import hashlib
import importlib.util
import json
import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["weights", "configs", "thresholds", "selections", "prompts", "scripts"]
SEEDS = ["fast_loop_gru_seed0", "fast_loop_gru_seed1", "fast_loop_gru_seed2"]
PROMPTS = [
    "prompt_m4_fixture.txt",
    "prompt_m4_worstcase.txt",
    "prompt_report.json",
    "system_message.txt",
]
RULE = {"a_I": 1.5, "a_N": 1.0, "r": 0, "a_E": 2.5, "ttl": 3}
HEUR = {"m": 2, "k": 3, "s": 2}
PD = {"eta_E": 0.1, "lam0": 0}
RUN_DIR = "results/f2_runs_2026-12-02"
SEL_NAMES = ["selection_rule.json", "selection_heuristic.json", "selection_pd.json"]
REAL_SELDIR = ROOT / "results" / "f3_reselect_2026-12-02"
REAL_RUNS = ROOT / RUN_DIR
REAL_THR = ROOT / "results" / "m4_thresholds_2026-12-02_frozen" / "thresholds.json"
THR_SHA = "1ad7b4e42408fd2242cf5da637c662fcd37631b84381a1a3e046b45e42032ac6"


def _thr_obj(manifest):
    """Same keys and nesting as the real thresholds.json (values shortened)."""
    ck = {
        f"{RUN_DIR}/{s}": {"algo": "fast_loop_gru", "final_pt_sha256": h} for s, h in manifest.items()
    }
    return {
        "schema": "m4_thresholds_v1",
        "manifest": {
            "git_commit": "c0ffee",
            "git_dirty": False,
            "seeds": [2000, 2099],
            "n_seeds": 100,
            "mode": "nominal",
            "runs": list(ck),
            "checkpoints": ck,
            "env_config": "configs/lin2025_v3_3.yaml",
            "script_sha256": "0" * 64,
            "llm_client": "none",
            "W": 10,
        },
        "checkpoints": {k: {"q": 0.95, "W": 10, "tau_u": 0.14, "tau_k_int": 9} for k in ck},
    }


def _sel_obj(kind):
    """Same keys and nesting as results/f3_reselect_*/<kind>/selection_<kind>.json (values shortened)."""
    base = {
        "method": kind,
        "ws_fast": 0.45,
        "margin": 0.01,
        "threshold": 0.44,
        "qualifying": [0, 1],
        "rule": "spec 18.9 / 19.7b: text",
        "rows": [{"config": 0, "ws": 0.45}],
        "seeds": [2000, 2099],
    }
    if kind == "rule":
        base["choice"] = {
            "config": 6, "ws": 0.45, "miss_E": 0.77, "success_E": 0.22, "success_I": 0.68,
            "success_N": 0.42, "violations": 0, "reserved_violations": 0, "n_triggers": 1.31,
            "n_directive_slots": 3.9, "a_I": 1.5, "a_N": 1.0, "r": 0,
        }
        base["g_e4"] = {"violations": 0, "reserved_violations": 0, "zero": True}
    elif kind == "heuristic":
        base["choice"] = {
            "config": 10, "ws": 0.46, "miss_E": 0.52, "success_E": 0.47, "success_I": 0.61,
            "success_N": 0.25, "m": 2.0, "k": 3.0, "s": 2.0,
            "paired_vs_A0": {"ws": {"n": 100, "mean": 0.005, "ci95": [-0.002, 0.012]}},
            "qualified": True,
        }
        base["control"] = {"passed": True, "max_abs_diff": 0.0, "tolerance": 1e-12}
    else:
        base["choice"] = {
            "config": 0, "ws": 0.38, "miss_E": 0.75, "success_E": 0.24, "success_I": 0.56,
            "success_N": 0.32, "violations": 0, "n_triggers": 0.0, "n_directive_slots": 10.0,
            "eta_E": 0.1, "lam0": 0.0,
            "paired_vs_A0": {"ws": {"n": 100, "mean": -0.07, "ci95": [-0.08, -0.05]}},
        }
    return base


def _load():
    spec = importlib.util.spec_from_file_location("f3_freeze", ROOT / "scripts" / "f3_freeze.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ff():
    return _load()


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


class World(dict):
    pass


@pytest.fixture
def world(tmp_path, ff, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()

    def put(rel, data):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())
        return rel

    weights = [put(f"weights/{s}/final.pt", f"ckpt-{s}") for s in SEEDS]
    manifest = {s: _sha(f"ckpt-{s}".encode()) for s in SEEDS}
    thr = put("thresholds/thresholds.json", json.dumps(_thr_obj(manifest)))
    sels = [
        put("selections/selection_rule.json", json.dumps(_sel_obj("rule"))),
        put("selections/selection_heuristic.json", json.dumps(_sel_obj("heuristic"))),
        put("selections/selection_pd.json", json.dumps(_sel_obj("pd"))),
    ]
    files = {
        "weights": weights,
        "configs": [put("configs/run.yaml", "cfg")],
        "thresholds": [thr],
        "selections": sels,
        "prompts": [put(f"prompts/{n}", f"content-{n}") for n in PROMPTS],
        "scripts": [put("scripts/s.py", "print(1)"), put("scripts/t.py", "print(2)")],
    }
    items = {
        "files": files,
        "counter_path": str(tmp_path / "counter" / "calls.txt"),
        "pacing": {"p_base": 1.0, "p_max": 8.0, "N": 5},
        "cap": 2500,
        "rule": dict(RULE),
        "llm_model": "qwen/qwen3.8-27b",
        "cache_dir": None,
        "retry_429_s": [],
    }
    expect = {
        "rule": dict(RULE),
        "heuristic": dict(HEUR),
        "pd": dict(PD),
        "thresholds_sha256": _sha((root / thr).read_bytes()),
        "llm_model": "qwen/qwen3.8-27b",
        "cap": 2500,
        "pacing": {"p_base": 1.0, "p_max": 8.0, "N": 5},
        "cache_dir": None,
        "retry_429_s": [],
    }
    monkeypatch.setattr(ff, "EXPECT", expect)
    return World(root=root, items=items, tmp=tmp_path, expect=expect, mp=monkeypatch)


def _rewrite_json(world, rel, obj, *, repatch=False):
    p = world["root"] / rel
    p.write_text(json.dumps(obj))
    if repatch:
        world["expect"]["thresholds_sha256"] = _sha(p.read_bytes())


def _make_git(status="", untracked=(), calls=None):
    calls = [] if calls is None else calls

    def git(args):
        calls.append(list(args))
        if args[:1] == ["status"]:
            return status
        if args[:2] == ["ls-files", "--error-unmatch"]:
            if any(args[-1].endswith(u) for u in untracked):
                raise RuntimeError("not tracked")
            return args[-1]
        if args[:1] == ["rev-parse"]:
            return "abc123\n"
        if args[:1] == ["check-ignore"]:
            return ""
        raise AssertionError(f"unexpected git call {args}")

    git.calls = calls
    return git


def _build(ff, world, **kw):
    kw.setdefault("git_commit", "abc")
    kw.setdefault("timestamp", "t")
    return ff.build_frozen(world["items"], world["root"], **kw)


def _write_items(world):
    p = world["tmp"] / "items.json"
    p.write_text(json.dumps(world["items"]))
    return p


def _argv(world, out, *extra):
    return ["--items", str(_write_items(world)), "--root", str(world["root"]), "--out", str(out), *extra]


# ---------------------------------------------------------------- basic content


def test_every_listed_file_has_matching_sha256(ff, world):
    fr = _build(ff, world)
    for g in GROUPS:
        assert set(fr["sha256"][g]) == set(world["items"]["files"][g])
        for rel, h in fr["sha256"][g].items():
            assert h == _sha((world["root"] / rel).read_bytes())


def test_absolute_paths_accepted(ff, world):
    p = (world["root"] / "scripts" / "s.py").resolve()
    world["items"]["files"]["scripts"] = [str(p)]
    fr = _build(ff, world)
    assert fr["sha256"]["scripts"][str(p)] == _sha(p.read_bytes())


def test_missing_file_raises(ff, world):
    world["items"]["files"]["prompts"].append("prompts/nope.txt")
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_pacing_cap_and_commit_recorded(ff, world):
    fr = _build(ff, world, git_commit="deadbeef")
    assert fr["pacing"] == {"p_base": 1.0, "p_max": 8.0, "N": 5}
    assert fr["cap"] == 2500
    assert fr["git_commit"] == "deadbeef"
    assert fr["timestamp"] == "t"


def test_deterministic_except_timestamp(ff, world):
    a = _build(ff, world, timestamp="t1")
    b = _build(ff, world, timestamp="t2")
    a.pop("timestamp"), b.pop("timestamp")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_build_does_not_modify_items(ff, world):
    before = json.dumps(world["items"], sort_keys=True)
    _build(ff, world)
    assert json.dumps(world["items"], sort_keys=True) == before


def test_prompts_rendered_has_sha_of_each_prompt(ff, world):
    fr = _build(ff, world)
    assert fr["prompts_rendered"] == {n: _sha(f"content-{n}".encode()) for n in PROMPTS}


def test_items_copy_and_sha_stored(ff, world):
    fr = _build(ff, world)
    assert fr["items"] == world["items"]
    blob = json.dumps(world["items"], sort_keys=True, separators=(",", ":"))
    assert fr["items_sha256"] == _sha(blob.encode())


def test_extra_keys_copied_verbatim(ff, world):
    world["items"]["note"] = {"x": [1, 2]}
    assert _build(ff, world)["note"] == {"x": [1, 2]}


@pytest.mark.parametrize("key", ["sha256", "counter_path_absent", "git_commit"])
def test_extra_keys_cannot_overwrite_computed(ff, world, key):
    world["items"][key] = "forged"
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


# ---------------------------------------------------------------- required content


@pytest.mark.parametrize("group", GROUPS)
@pytest.mark.parametrize("how", ["missing", "empty"])
def test_required_group_missing_or_empty(ff, world, group, how):
    if how == "missing":
        del world["items"]["files"][group]
    else:
        world["items"]["files"][group] = []
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


@pytest.mark.parametrize(
    "key", ["pacing", "cap", "counter_path", "rule", "llm_model", "cache_dir", "retry_429_s"]
)
def test_required_key_missing(ff, world, key):
    del world["items"][key]
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


@pytest.mark.parametrize("rel", ["weights/fast_loop_gru_seed0/extra.pt", "weights/fast_loop_gru_seed0/ckpt.pt"])
def test_weights_three_plus_extra_pt_rejected(ff, world, rel):
    (world["root"] / rel).write_bytes(b"x")
    world["items"]["files"]["weights"].append(rel)
    assert len(world["items"]["files"]["weights"]) == 4
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


@pytest.mark.parametrize(
    "rel", ["weights/fast_loop_gru_seed0/other.pt", "weights/sub/fast_loop_gru_seed0/final.pt"]
)
def test_weights_fourth_distinct_path_under_seed_dir_rejected(ff, world, rel):
    # the second path is a byte copy of seed0 (same sha, same dir name) so only the
    # count / seed-dir checks can catch it
    p = world["root"] / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"ckpt-fast_loop_gru_seed0")
    world["items"]["files"]["weights"].append(rel)
    assert len(set(world["items"]["files"]["weights"])) == 4
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_weights_duplicate_rejected(ff, world):
    w = world["items"]["files"]["weights"]
    w.append(w[0])
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_weights_directory_rejected(ff, world):
    world["items"]["files"]["weights"][2] = "weights/fast_loop_gru_seed2"
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_weights_only_two_rejected(ff, world):
    world["items"]["files"]["weights"].pop()
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_weights_wrong_name_or_seed_rejected(ff, world):
    (world["root"] / "weights/fast_loop_gru_seed2/best.pt").write_bytes(b"x")
    world["items"]["files"]["weights"][2] = "weights/fast_loop_gru_seed2/best.pt"
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


@pytest.mark.parametrize("name", PROMPTS)
def test_prompts_group_must_include_each_required(ff, world, name):
    world["items"]["files"]["prompts"] = [
        p for p in world["items"]["files"]["prompts"] if not p.endswith(name)
    ]
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


# ---------------------------------------------------------------- verify, not trust


def test_expect_constant_reviewed_values():
    ff = _load()
    e = ff.EXPECT
    assert e["rule"] == RULE
    assert e["heuristic"] == HEUR
    assert e["pd"] == PD
    assert e["thresholds_sha256"] == THR_SHA
    assert e["llm_model"] == "qwen/qwen3.8-27b"
    assert e["cap"] == 2500
    assert e["pacing"] == {"p_base": 1.0, "p_max": 8.0, "N": 5}
    assert e["cache_dir"] is None
    assert e["retry_429_s"] == []


@pytest.mark.skipif(not REAL_THR.exists(), reason="real thresholds absent")
def test_real_thresholds_file_hashes_to_expect():
    assert _sha(REAL_THR.read_bytes()) == THR_SHA
    assert _load().EXPECT["thresholds_sha256"] == THR_SHA


def _t_rule(w):
    w["items"]["rule"]["a_I"] = 2.0


def _t_rule_ttl(w):
    w["items"]["rule"]["ttl"] = 4


def _t_model(w):
    w["items"]["llm_model"] = "other/model"


def _t_cap(w):
    w["items"]["cap"] = 2501


def _t_pacing(w):
    w["items"]["pacing"]["p_max"] = 9.0


def _t_cache(w):
    w["items"]["cache_dir"] = "/tmp/cache"


def _t_retry(w):
    w["items"]["retry_429_s"] = [1, 2]


def _t_sel(name, key, val):
    def t(w):
        rel = f"selections/{name}"
        sel = json.loads((w["root"] / rel).read_text())
        sel["choice"][key] = val
        _rewrite_json(w, rel, sel)

    return t


def _t_thr_bytes(w):
    p = w["root"] / "thresholds/thresholds.json"
    p.write_bytes(p.read_bytes() + b" ")


@pytest.mark.parametrize(
    "tamper",
    [
        _t_rule, _t_rule_ttl, _t_model, _t_cap, _t_pacing, _t_cache, _t_retry, _t_sel("selection_rule.json", "a_I", 2.0),
        _t_sel("selection_rule.json", "a_N", 0.5),
        _t_sel("selection_rule.json", "r", 1),
        _t_sel("selection_heuristic.json", "m", 3.0),
        _t_sel("selection_heuristic.json", "k", 4.0),
        _t_sel("selection_heuristic.json", "s", 1.0),
        _t_sel("selection_pd.json", "eta_E", 0.2),
        _t_sel("selection_pd.json", "lam0", 1.0),
        _t_thr_bytes,
    ],
)
def test_tampered_value_raises(ff, world, tamper):
    tamper(world)
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_untampered_world_passes(ff, world):
    _build(ff, world)


def test_selection_group_must_hold_the_three_named_files(ff, world):
    world["items"]["files"]["selections"].pop()
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_selection_group_fourth_file_rejected(ff, world):
    (world["root"] / "selections/extra.json").write_text(json.dumps(_sel_obj("pd")))
    world["items"]["files"]["selections"].append("selections/extra.json")
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_selection_group_duplicate_name_rejected(ff, world):
    (world["root"] / "selections/b").mkdir()
    (world["root"] / "selections/b/selection_pd.json").write_text(json.dumps(_sel_obj("pd")))
    world["items"]["files"]["selections"].append("selections/b/selection_pd.json")
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_selection_without_choice_rejected(ff, world):
    rel = "selections/selection_pd.json"
    sel = json.loads((world["root"] / rel).read_text())
    del sel["choice"]
    _rewrite_json(world, rel, sel)
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_thresholds_checkpoint_sha_mismatch(ff, world):
    rel = "thresholds/thresholds.json"
    thr = json.loads((world["root"] / rel).read_text())
    thr["manifest"]["checkpoints"][f"{RUN_DIR}/{SEEDS[0]}"]["final_pt_sha256"] = "f" * 64
    _rewrite_json(world, rel, thr, repatch=True)
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_thresholds_manifest_lacks_a_run_rejected(ff, world):
    rel = "thresholds/thresholds.json"
    thr = json.loads((world["root"] / rel).read_text())
    del thr["manifest"]["checkpoints"][f"{RUN_DIR}/{SEEDS[1]}"]
    _rewrite_json(world, rel, thr, repatch=True)
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_thresholds_manifest_keyed_by_other_run_dir_still_matches_by_basename(ff, world):
    rel = "thresholds/thresholds.json"
    thr = json.loads((world["root"] / rel).read_text())
    ck = thr["manifest"]["checkpoints"]
    thr["manifest"]["checkpoints"] = {k.replace(RUN_DIR, "elsewhere/runs"): v for k, v in ck.items()}
    _rewrite_json(world, rel, thr, repatch=True)
    _build(ff, world)


def test_weights_file_changed_after_manifest(ff, world):
    (world["root"] / f"weights/{SEEDS[2]}/final.pt").write_bytes(b"retrained")
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_cache_dir_none_written_as_json_null(ff, world):
    out = world["tmp"] / "o_null"
    assert ff.main(_argv(world, out), git=_make_git()) == 0
    raw = json.loads((out / "frozen.json").read_text())
    assert "cache_dir" in raw and raw["cache_dir"] is None
    assert raw["retry_429_s"] == []


# ---------------------------------------------------------------- tracking


def test_untracked_script_raises(ff, world):
    git = _make_git(untracked=["scripts/t.py"])
    with pytest.raises(ff.FreezeError):
        _build(ff, world, git=git)


def test_untracked_config_raises(ff, world):
    git = _make_git(untracked=["configs/run.yaml"])
    with pytest.raises(ff.FreezeError):
        _build(ff, world, git=git)


def test_modified_script_raises_even_if_allow_dirty_style_status(ff, world):
    git = _make_git(status=" M scripts/s.py\n")
    with pytest.raises(ff.FreezeError):
        _build(ff, world, git=git)


def test_modified_config_raises(ff, world):
    git = _make_git(status=" M configs/run.yaml\n")
    with pytest.raises(ff.FreezeError):
        _build(ff, world, git=git)


def test_results_files_exempt_from_tracking(ff, world):
    git = _make_git(untracked=["final.pt", "thresholds.json", "selection.json", "system_message.txt"])
    _build(ff, world, git=git)
    asked = [c[-1] for c in git.calls if c[:2] == ["ls-files", "--error-unmatch"]]
    assert asked
    assert not any(a.endswith(("final.pt", "thresholds.json", "selection.json")) for a in asked)


def test_main_untracked_script_refused(ff, world):
    out = world["tmp"] / "o_ut"
    assert ff.main(_argv(world, out), git=_make_git(untracked=["scripts/s.py"])) != 0
    assert not out.exists()


# ---------------------------------------------------------------- counter path


def test_counter_path_must_not_exist(ff, world):
    cp = Path(world["items"]["counter_path"])
    cp.parent.mkdir()
    cp.write_text("0")
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_counter_parent_exists_file_absent_ok(ff, world):
    Path(world["items"]["counter_path"]).parent.mkdir()
    fr = _build(ff, world)
    assert fr["counter_path_absent"] is True
    assert not Path(world["items"]["counter_path"]).exists()


def test_counter_parent_is_a_file_raises(ff, world):
    cp = Path(world["items"]["counter_path"])
    cp.parent.write_text("i am a file")
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_counter_absent_recorded_and_not_created(ff, world):
    fr = _build(ff, world)
    assert fr["counter_path"] == world["items"]["counter_path"]
    assert fr["counter_path_absent"] is True
    assert not Path(world["items"]["counter_path"]).exists()
    assert not Path(world["items"]["counter_path"]).parent.exists()


# ---------------------------------------------------------------- seed guard


def test_seed_in_path_raises(ff, world):
    rel = "configs/cfg_8007.dat"
    (world["root"] / rel).write_text("x")
    world["items"]["files"]["configs"].append(rel)
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_seed_directory_token_in_path_raises(ff, world):
    rel = "configs/seed_8005/c.yaml"
    (world["root"] / rel).parent.mkdir(parents=True)
    (world["root"] / rel).write_text("x")
    world["items"]["files"]["configs"].append(rel)
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


def test_seed_in_counter_path_raises(ff, world):
    world["items"]["counter_path"] = str(world["tmp"] / "seed_8005" / "calls.txt")
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


@pytest.mark.parametrize(
    "extra",
    [
        {"seeds": [8000, 8001, 8099]},
        {"seeds": [2000, 8042]},
        {"seed": 8050},
        {"test_seeds": {"first": 8000}},
        {"eval": {"seeds": [8099]}},
        {"seeds": "8000-8099"},
        {"notes": "test on 8000-8099"},
        {"notes": "range 8000 \u2013 8099 held out"},
        {"range": [8000, 8099]},
        {"a": {"b": [8010, 8020, 8030]}},
    ],
)
def test_seed_integers_under_seed_keys_raise(ff, world, extra):
    world["items"].update(extra)
    with pytest.raises(ff.FreezeError):
        _build(ff, world)


@pytest.mark.parametrize(
    "extra",
    [
        {"note": "a" * 20 + "8042" + "b" * 40},  # 64-char hex-like string containing 8042
        {"note": _sha(b"x")[:10] + "8042" + _sha(b"y")[:50]},
        {"ratio": 0.8012},
        {"ratios": [0.8012, 0.8099]},
        {"seeds": [2000, 2099]},
        {"seed": 7999},
        {"seed": 8100},
        {"note": "cap 8042 tokens are not a seed"},
        {"note": "range 7999-8100 is not held out"},
        {"range": [8000]},
        {"range": [7999, 8099]},
        {"range": [8000, 8100]},
        {"sizes": [8000.0, 8099.0]},
    ],
)
def test_seed_guard_does_not_false_trigger(ff, world, extra):
    world["items"].update(extra)
    _build(ff, world)


def test_seed_guard_hex_string_in_real_sha_values_never_triggers(ff, world):
    # a sha256 hex digest that contains "8042" must not raise (the old guard failed on ~1.4% of digests)
    world["items"]["note"] = "0" * 30 + "8042" + "1" * 30
    world["items"]["files"]["configs"].append("configs/" + "f" * 10 + "8042" + "e" * 10 + ".yaml")
    (world["root"] / world["items"]["files"]["configs"][-1]).write_text("x")
    _build(ff, world)


# ---------------------------------------------------------------- real files (read-only)

REAL_OK = REAL_THR.exists() and REAL_SELDIR.exists() and all(
    (REAL_RUNS / s / "final.pt").exists() for s in SEEDS
)


def test_rule_builder_defaults_match_expect_a_E_and_ttl():
    """a_E 2.5 and ttl 3 are not in selection_rule.json: they are the defaults that build_rule produces."""
    spec = importlib.util.spec_from_file_location("f3_reselect_for_freeze", ROOT / "scripts" / "f3_reselect.py")
    fr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fr)
    ff = _load()
    d = fr.build_rule({"a_I": 1.5, "a_N": 1.0, "r": 0}).decide({"n_subcarriers": 10})
    assert d.alpha_cap == (ff.EXPECT["rule"]["a_E"], ff.EXPECT["rule"]["a_I"], ff.EXPECT["rule"]["a_N"])
    assert d.ttl_slots == ff.EXPECT["rule"]["ttl"]
    assert len(d.reserved_subcarriers) == ff.EXPECT["rule"]["r"]
    assert d.class_first is False


@pytest.mark.skipif(not REAL_OK, reason="real results absent")
def test_real_selection_choices_match_expect():
    ff = _load()
    ch = {n: json.loads((REAL_SELDIR / d / n).read_text())["choice"] for d, n in
          [("rule", SEL_NAMES[0]), ("heuristic", SEL_NAMES[1]), ("pd", SEL_NAMES[2])]}
    e = ff.EXPECT
    assert {k: ch[SEL_NAMES[0]][k] for k in ("a_I", "a_N", "r")} == {k: e["rule"][k] for k in ("a_I", "a_N", "r")}
    assert {k: ch[SEL_NAMES[1]][k] for k in ("m", "k", "s")} == e["heuristic"]
    assert {k: ch[SEL_NAMES[2]][k] for k in ("eta_E", "lam0")} == e["pd"]


def _real_world(tmp_path):
    root = tmp_path / "froot"
    root.mkdir()

    def put(rel, data):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(data)
        return rel

    files = {
        "weights": [str(REAL_RUNS / s / "final.pt") for s in SEEDS],
        "thresholds": [str(REAL_THR)],
        "selections": [str(REAL_SELDIR / d / f"selection_{d}.json") for d in ("rule", "heuristic", "pd")],
        "configs": [put("configs/run.yaml", "cfg")],
        "prompts": [put(f"prompts/{n}", f"content-{n}") for n in PROMPTS],
        "scripts": [put("scripts/s.py", "print(1)")],
    }
    items = {
        "files": files,
        "counter_path": str(tmp_path / "counter" / "calls.txt"),
        "pacing": {"p_base": 1.0, "p_max": 8.0, "N": 5},
        "cap": 2500,
        "rule": dict(RULE),
        "llm_model": "qwen/qwen3.8-27b",
        "cache_dir": None,
        "retry_429_s": [],
    }
    return root, items


@pytest.mark.skipif(not REAL_OK, reason="real results absent")
def test_build_frozen_on_real_files_records_real_shas(tmp_path):
    ff = _load()
    root, items = _real_world(tmp_path)
    fr = ff.build_frozen(items, root, git_commit="abc", timestamp="t")
    for g in ("weights", "thresholds", "selections"):
        for p in items["files"][g]:
            assert fr["sha256"][g][p] == _sha(Path(p).read_bytes())
    assert fr["sha256"]["thresholds"][str(REAL_THR)] == THR_SHA
    man = json.loads(REAL_THR.read_text())["manifest"]["checkpoints"]
    for s in SEEDS:
        assert fr["sha256"]["weights"][str(REAL_RUNS / s / "final.pt")] == man[f"{RUN_DIR}/{s}"]["final_pt_sha256"]
    assert not Path(items["counter_path"]).exists()


@pytest.mark.skipif(not REAL_OK, reason="real results absent")
def test_real_files_not_modified_by_build(tmp_path):
    ff = _load()
    root, items = _real_world(tmp_path)
    paths = [Path(p) for g in ("weights", "thresholds", "selections") for p in items["files"][g]]
    before = [(p.stat().st_mtime_ns, p.stat().st_size) for p in paths]
    ff.build_frozen(items, root, git_commit="abc", timestamp="t")
    assert [(p.stat().st_mtime_ns, p.stat().st_size) for p in paths] == before


# ---------------------------------------------------------------- main


def test_main_writes_frozen_json_with_git_commit(ff, world):
    out = world["tmp"] / "frozen_new"
    assert ff.main(_argv(world, out), git=_make_git()) == 0
    fr = json.loads((out / "frozen.json").read_text())
    assert fr["counter_path_absent"] is True
    assert set(fr["sha256"]) == set(GROUPS)
    assert fr["git_commit"] == "abc123"
    assert "timestamp" in fr
    assert fr["dirty"] is False


def test_main_layout_parent_with_prompts_sibling(ff, world):
    parent = world["tmp"] / "f3_frozen_2026-12-03"
    (parent / "prompts").mkdir(parents=True)
    out = parent / "record"
    assert ff.main(_argv(world, out), git=_make_git()) == 0
    assert (out / "frozen.json").exists()
    assert (parent / "prompts").is_dir()


def test_main_refuses_existing_out(ff, world):
    out = world["tmp"] / "exists"
    out.mkdir()
    assert ff.main(_argv(world, out), git=_make_git()) != 0
    assert list(out.iterdir()) == []


def test_main_dirty_check_uses_exact_args(ff, world):
    git = _make_git()
    assert ff.main(_argv(world, world["tmp"] / "o_args"), git=git) == 0
    assert ["status", "--porcelain", "--untracked-files=no"] in git.calls


def test_main_refuses_dirty_tree(ff, world):
    out = world["tmp"] / "o1"
    assert ff.main(_argv(world, out), git=_make_git(status=" M scripts/e3_test.py\n")) != 0
    assert not out.exists()


def test_main_allow_dirty_records_status(ff, world):
    out = world["tmp"] / "o2"
    git = _make_git(status=" M scripts/e3_test.py\n")
    assert ff.main(_argv(world, out, "--allow-dirty"), git=git) == 0
    fr = json.loads((out / "frozen.json").read_text())
    assert fr["dirty"] is True
    assert fr["dirty_status"] == [" M scripts/e3_test.py"]


def test_main_allow_dirty_still_refuses_modified_listed_script(ff, world):
    out = world["tmp"] / "o2b"
    git = _make_git(status=" M scripts/s.py\n")
    assert ff.main(_argv(world, out, "--allow-dirty"), git=git) != 0
    assert not out.exists()


def test_main_refuses_missing_file_and_leaves_no_out(ff, world):
    world["items"]["files"]["prompts"].append("prompts/gone.txt")
    out = world["tmp"] / "o3"
    assert ff.main(_argv(world, out), git=_make_git()) != 0
    assert not out.exists()


def test_main_refuses_existing_counter(ff, world):
    cp = Path(world["items"]["counter_path"])
    cp.parent.mkdir()
    cp.write_text("0")
    out = world["tmp"] / "o4"
    assert ff.main(_argv(world, out), git=_make_git()) != 0
    assert not out.exists()


def test_main_refuses_tampered_value(ff, world):
    world["items"]["cap"] = 9999
    out = world["tmp"] / "o4b"
    assert ff.main(_argv(world, out), git=_make_git()) != 0
    assert not out.exists()


def test_never_tags(ff, world):
    git = _make_git()
    assert ff.main(_argv(world, world["tmp"] / "o5"), git=git) == 0
    assert git.calls
    allowed = {"status", "rev-parse", "ls-files", "check-ignore"}
    for c in git.calls:
        assert c[0] in allowed, c
        assert "tag" not in c, c


def test_no_network(ff, world, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    assert ff.main(_argv(world, world["tmp"] / "o6"), git=_make_git()) == 0


def test_script_has_no_client_or_network_imports():
    p = ROOT / "scripts" / "f3_freeze.py"
    assert p.exists()
    src = p.read_text()
    bad_names = (
        "requests", "urllib", "http.client", "LLMClient", "llm_client", "OpenAI",
        "load_dotenv", ".env", '"tag"', "'tag'",
    )
    for bad in bad_names:
        assert bad not in src, bad

"""Spec 19.7c (j) / A-68: scripts/render_m4_prompt.py renders the M4 prompts offline for the frozen record.

Planned API of scripts/render_m4_prompt.py (names pinned by these tests):
  main(argv) -> int                      args: --out DIR (new or empty-new; existing non-empty -> exit 2),
                                         --rule-selection PATH (selection_rule.json; choice.a_I, a_N, r)
  load_reference(path) -> Directive      reference = selected rule directive (RuleArbiter(a_I, a_N, r, False))
  render_fixture(reference) -> str       slot summary of calibration seed 1003, STATS fixed, ttl hint 2
  render_worstcase(reference) -> str     N = 24, all counts non-zero, 5-digit numbers
  file_report(text) -> dict              characters, ratio_to_gate, tokens_est_4, tokens_est_3, sha256
Output files: prompt_m4_fixture.txt, prompt_m4_worstcase.txt, system_message.txt, prompt_report.json with keys
  files{name: file_report}, system_message_sha256, role_sha256, rules_sha256, output_sha256, gate_chars, labels.
"""

import hashlib
import importlib.util
import json
import math
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "render_m4_prompt.py"
FILES = {"prompt_m4_fixture.txt", "prompt_m4_worstcase.txt", "system_message.txt", "prompt_report.json"}


def load_script():
    spec = importlib.util.spec_from_file_location("render_m4_prompt", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["render_m4_prompt"] = mod
    spec.loader.exec_module(mod)
    return mod


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture(scope="module")
def selection(tmp_path_factory):
    p = tmp_path_factory.mktemp("sel") / "selection_rule.json"
    p.write_text(json.dumps({"method": "rule", "choice": {"config": 6, "a_I": 1.25, "a_N": 0.75, "r": 0}}))
    return p


@pytest.fixture(scope="module")
def rendered(tmp_path_factory, selection):
    mod = load_script()
    out = tmp_path_factory.mktemp("r1") / "out"
    assert mod.main(["--out", str(out), "--rule-selection", str(selection)]) == 0
    return out


def test_refuses_existing_non_empty_out(tmp_path, selection):
    mod = load_script()
    out = tmp_path / "exists"
    out.mkdir()
    (out / "keep.txt").write_text("x")
    assert mod.main(["--out", str(out), "--rule-selection", str(selection)]) == 2
    assert [p.name for p in out.iterdir()] == ["keep.txt"]
    assert (out / "keep.txt").read_text() == "x"


def test_writes_exactly_the_listed_files(rendered):
    assert {p.name for p in rendered.iterdir()} == FILES


def test_report_sha256_matches_file_bytes_and_system_message(rendered):
    rep = json.loads((rendered / "prompt_report.json").read_text())
    for name in ("prompt_m4_fixture.txt", "prompt_m4_worstcase.txt", "system_message.txt"):
        entry = rep["files"][name]
        assert entry["sha256"] == sha((rendered / name).read_bytes())
        assert entry["characters"] == len((rendered / name).read_text(encoding="utf-8"))
    sysmsg = (rendered / "system_message.txt").read_bytes()
    assert rep["system_message_sha256"] == sha(sysmsg)
    from uavmec.control import m4
    from uavmec.control.llm_client import SYSTEM
    assert sysmsg.decode("utf-8") == SYSTEM
    assert rep["role_sha256"] == sha(m4.ROLE.encode())
    assert rep["rules_sha256"] == sha(m4.RULES.encode())
    assert rep["output_sha256"] == sha(m4.OUTPUT.encode())


def test_gate_and_ratio_and_token_estimates(rendered):
    rep = json.loads((rendered / "prompt_report.json").read_text())
    assert rep["gate_chars"] == 1800
    for name in ("prompt_m4_fixture.txt", "prompt_m4_worstcase.txt"):
        e = rep["files"][name]
        assert e["characters"] <= 1800
        assert e["ratio_to_gate"] == pytest.approx(e["characters"] / 1800)
        assert e["tokens_est_4"] == math.ceil(e["characters"] / 4)
        assert e["tokens_est_3"] == math.ceil(e["characters"] / 3)
    assert "estimate" in json.dumps(rep["labels"]).lower()


def test_deterministic_two_renders_byte_identical(tmp_path, rendered, selection):
    mod = load_script()
    out2 = tmp_path / "again"
    assert mod.main(["--out", str(out2), "--rule-selection", str(selection)]) == 0
    for name in FILES:
        assert (rendered / name).read_bytes() == (out2 / name).read_bytes()


def test_fixture_contains_reference_directive_numbers(rendered):
    t = (rendered / "prompt_m4_fixture.txt").read_text()
    assert "reference a_E=2.5 a_I=1.25 a_N=0.75 reserved=[]" in t
    assert "suggested 2" in t
    assert "u_t=" in t and "k_t=" in t
    for h in ("ROLE", "CONSTRAINTS", "STATE", "RULES", "OUTPUT"):
        assert f"\n{h}\n" in "\n" + t


def test_worstcase_not_shorter_than_fixture_and_n24(rendered):
    fx = (rendered / "prompt_m4_fixture.txt").read_text()
    wc = (rendered / "prompt_m4_worstcase.txt").read_text()
    assert len(wc) >= len(fx)
    assert "12345" in wc  # 5-digit numbers


def test_no_network_and_no_client_constructed(tmp_path, selection, monkeypatch):
    mod = load_script()
    from uavmec.control import llm_client

    def boom(*a, **k):
        raise AssertionError("network/client touched")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(llm_client.OpenAICompatClient, "__init__", boom)
    assert mod.main(["--out", str(tmp_path / "o"), "--rule-selection", str(selection)]) == 0


def _env_file_refs(src: str) -> list:
    """String literals naming a dotenv file, plus any dotenv use (package path uavmec.env is fine)."""
    import re
    return re.findall(r"['\"][^'\"]*\.env['\"]", src) + re.findall(r"dotenv", src)


def test_script_does_not_read_env_or_test_seeds():
    import re
    src = SCRIPT.read_text()
    assert _env_file_refs(src) == []
    assert not re.search(r"\b80\d\d\b", src)


def test_seed_guard_rejects_test_seeds_if_seed_arg_exists(tmp_path, selection):
    mod = load_script()
    if "--seed" not in SCRIPT.read_text():
        pytest.skip("script has no seed argument")
    for s in ("8000", "8050", "8099"):
        rc = mod.main(["--out", str(tmp_path / f"s{s}"), "--rule-selection", str(selection), "--seed", s])
        assert rc == 2

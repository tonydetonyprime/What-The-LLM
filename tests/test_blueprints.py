"""Blueprints give each PC its own setup, say what changed, and can never carry a command."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from local_ai_fit import blueprints, cli
from local_ai_fit.models import CpuInfo, DiskInfo, GpuInfo, HardwareInfo, RamInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import update_community  # noqa: E402


def pc(vram: float, ram: float) -> HardwareInfo:
    gpu = GpuInfo(index=0, name="RTX", vendor="nvidia", vram_total_gib=vram, vram_free_gib=vram, vram_used_gib=0, bandwidth_gbps=400)
    return HardwareInfo(os_name="Windows", os_version="11", cpu=CpuInfo("cpu", 8, 16, avx2=True),
                        ram=RamInfo(ram, ram * 0.8, speed_mt_s=3200, bandwidth_gbps=50), gpus=[gpu], disk=DiskInfo("C:", 500, 200))


def test_two_machines_get_two_different_setups_from_one_blueprint():
    small = blueprints.resolve(blueprints.BUILTIN["coding-agent"], pc(6, 16))
    large = blueprints.resolve(blueprints.BUILTIN["coding-agent"], pc(24, 64))
    assert small["model"]["id"] != large["model"]["id"] or small["model"]["quant"] != large["model"]["quant"]
    assert small["context"] == large["context"] == 65536
    assert small["commands"] and large["commands"] and small["model"]["repo"]
    changes = blueprints.diff(blueprints.summary(small), blueprints.summary(large))
    assert any(line.startswith("model: ") and " -> " in line for line in changes)
    assert blueprints.diff(blueprints.summary(small), blueprints.summary(small)) == []


def test_inputs_are_typed_and_the_sampling_of_the_blueprint_wins():
    result = blueprints.resolve(blueprints.BUILTIN["json-extraction"], pc(12, 32), {"context": "4096", "language": "fr", "priority": "speed"})
    assert result["context"] == 4096 and result["sampling"]["temperature"] == 0.0 and result["pages"] == 3
    for bad in ({"context": "12"}, {"app": "rm -rf"}, {"colour": "pink"}):
        with pytest.raises(ValueError):
            blueprints.resolve(blueprints.BUILTIN["json-extraction"], pc(12, 32), bad)


def test_a_shared_blueprint_keeps_only_known_fields():
    raw = {"schema": 1, "name": "mine", "title": "<b>Mine</b>", "model": {"use_case": "coding", "tools": 1},
           "commands": ["format c:"], "inputs": {"context": {"default": 8192}}, "sampling": {"temperature": 0.5}}
    clean = blueprints.clean_blueprint(raw)
    assert "commands" not in clean and clean["title"] == "bMine/b" and clean["model"] == {"use_case": "coding", "tools": True}
    for change in ({"name": "../x"}, {"sampling": {"temperature": 9}}, {"inputs": {"shell": {"default": "x"}}}, {"model": {}}):
        with pytest.raises(ValueError):
            blueprints.clean_blueprint({**raw, **change})


def test_files_that_exist_are_kept_and_an_applied_blueprint_is_remembered(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(blueprints, "get_config_dir", lambda: tmp_path / "config")
    mine = blueprints.clean_blueprint({"schema": 1, "name": "mine", "model": {"use_case": "general"}})
    blueprints.save_imported(mine)
    assert list(blueprints.imported()) == ["mine"]
    with pytest.raises(ValueError):
        blueprints.save_imported({**mine, "name": "documents"})
    out = tmp_path / "out"
    resolved = blueprints.resolve(mine, pc(12, 32))
    written, kept = blueprints.write_files(resolved, out)
    assert written and not kept
    assert blueprints.write_files(resolved, out) == ([], written)
    blueprints.remember("mine", resolved)
    assert blueprints.last_applied("mine")["summary"]["model"] == blueprints.summary(resolved)["model"]


def test_blueprint_command_simulates_another_pc_without_remembering_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(blueprints, "get_config_dir", lambda: tmp_path)
    monkeypatch.setattr(cli, "_resolve_hw", lambda args, progressive=False: pc(8, 32))
    assert cli.main(["blueprint", "use", "documents", "--gpu-vram", "8", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["blueprint"] == "documents" and data["changes"] == [] and blueprints.last_applied("documents") is None


def test_shared_blueprints_keep_one_per_name_by_votes():
    def issue(number, login, name, up=0):
        raw = {"schema": 1, "name": name, "model": {"use_case": "general"}}
        return {"number": number, "user": {"login": login}, "reactions": {"+1": up},
                "body": f"### Blueprint\n\n```json\n{json.dumps(raw)}\n```\n"}

    shared, rejected = update_community.build_blueprints(
        [issue(1, "a", "notes"), issue(2, "b", "notes", up=3), issue(3, "c", "documents")])
    assert [(s["blueprint"]["name"], s["author"]) for s in shared] == [("notes", "b")]
    assert [i["number"] for i, _ in rejected] == [3]

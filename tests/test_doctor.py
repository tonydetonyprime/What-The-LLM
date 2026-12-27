"""The doctor: what it finds, what it refuses to guess, and that it only reads."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_ai_fit import doctor

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import update_community  # noqa: E402


def stick(channel: str, part: str, gib: int, running: int = 2133, rated: int = 2133) -> dict:
    return {"channel": f"P0 CHANNEL {channel}", "part": part, "gib": gib, "rated": rated, "running": running}


def states(facts: dict) -> dict[str, str]:
    found: dict[str, str] = {}
    for finding in doctor.judge(facts):
        if found.get(finding.id) != "loss":
            found[finding.id] = finding.state
    return found


@pytest.mark.parametrize("part, speed", [
    ("CMK16GX4M2A2666C16  ", 2666),
    ("CMK32GX5M2B6000C36", 6000),
    ("F4-3600C16-8GTZNC", 3600),
    ("KF552C40-16", 5200),
    ("BL8G32C16U4B.M8FE", 3200),
    ("HMAG78DXNUB096N", None),
    ("", None),
])
def test_rated_speed_is_read_from_the_part_number_or_left_unknown(part, speed):
    assert doctor.rated_speed(part) == speed


def test_modules_are_shared_evenly_between_two_channels_when_they_can_be():
    assert doctor.even_split([8, 16, 8]) == ([16], [8, 8])
    assert doctor.even_split([8, 16]) is None


def test_slow_and_unbalanced_memory_is_reported_with_the_even_layout():
    findings = doctor.judge({"sticks": [
        stick("A", "CMK16GX4M2A2666C16", 8), stick("B", "HMAG78DXNUB096N", 16), stick("B", "CMK16GX4M2A2666C16", 8),
    ]})
    by_id = {f.id: f for f in findings}
    assert by_id["ram-speed"].state == by_id["ram-channels"].state == "loss"
    assert "2666 MT/s" in by_id["ram-speed"].found and "HMAG78DXNUB096N cannot be read" in by_id["ram-speed"].found
    assert "16 GiB in one channel and 8 + 8 GiB" in by_id["ram-channels"].fix
    assert "channel B 24 GiB (16 + 8)" in by_id["ram-channels"].found


def test_memory_at_its_rated_speed_is_fine_and_an_unreadable_one_is_not_guessed():
    fine = [stick("A", "CMK32GX4M2E3200C16", 16, 3200), stick("B", "CMK32GX4M2E3200C16", 16, 3200)]
    assert states({"sticks": fine}) == {"ram-speed": "ok", "ram-channels": "ok"}
    assert states({"sticks": [stick("A", "HMAG78DXNUB096N", 16)]}) == {"ram-speed": "unknown", "ram-channels": "loss"}
    assert states({"sticks": None}) == {"ram-speed": "unknown"}
    assert states({"sticks": None, "soldered": True}) == {}


def test_card_engine_power_and_drive_findings():
    card = {"driver": "516.94", "width": 4, "width_max": 16, "power": 80.0, "power_default": 130.0}
    found = states({
        "soldered": True, "os": "Windows", "gpus": [{"vendor": "nvidia", "vram_gib": 6, "compute": "7.5"}], "nvidia": [card], "bar1_mib": 256,
        "llama_sees_gpu": False, "lms_runtime": "llama.cpp-win-x86_64-avx2", "on_battery": True, "power_saver": True,
        "model_disks": [{"drive": "E:", "kind": "hdd", "what": "LM Studio"}],
    })
    assert found == {key: "loss" for key in (
        "pcie-width", "gpu-driver", "gpu-power", "llama-cpu-only", "lmstudio-cpu-only", "on-battery", "power-saver", "model-disk")}


def test_what_cannot_be_read_is_said_to_be_so():
    found = states({"soldered": True, "nvidia": [{"driver": "", "width": None, "width_max": None, "power": None, "power_default": None}],
                    "model_disks": [{"drive": "Z:", "kind": "unknown", "what": "Ollama"}]})
    assert found == {"gpu-power": "unknown", "model-disk": "unknown"}


def test_drive_findings_compute_reading_times_and_say_when_models_do_not_fit():
    assert doctor.duration(16.2, 111) == "about 2 min 37 s"
    disks = [{"drive": "E:", "kind": "hdd", "what": "LM Studio", "read_mbs": 100, "free_gib": 400,
              "models": [{"name": "big", "gib": 16.0}, {"name": "small", "gib": 4.0}]}]
    system = {"drive": "C:", "kind": "ssd", "free_gib": 18.0, "read_mbs": None}
    (finding,) = doctor.judge({"soldered": True, "model_disks": disks, "system_disk": system})
    assert "big (16.0 GiB), takes about 2 min 52 s" in finding.found and "SSD C:" not in finding.found
    assert "20 GiB and C: has 18 GiB free" in finding.fix and "about 13 GiB fit" in finding.fix
    system.update(free_gib=200.0, read_mbs=2000)
    (finding,) = doctor.judge({"soldered": True, "model_disks": disks, "system_disk": system})
    assert "The SSD C: reads at 2,000 MB/s: about 9 s." in finding.found and "All of them (20 GiB) fit on C:" in finding.fix


def test_resizable_bar_is_only_mentioned_for_cards_that_have_it():
    facts = {"soldered": True, "bar1_mib": 256, "gpus": [{"vendor": "nvidia", "vram_gib": 24, "compute": "8.6"}]}
    assert states(facts) == {"resizable-bar": "info"}
    assert states({**facts, "bar1_mib": 32768}) == {}


def test_the_doctor_only_runs_commands_that_read(monkeypatch):
    ran: list[list[str]] = []
    monkeypatch.setattr(doctor, "_run", lambda args, timeout=15.0: ran.append(args) or "")
    hw = SimpleNamespace(cpu=SimpleNamespace(name="CPU"), ram=SimpleNamespace(total_gib=32.0),
                         gpus=[SimpleNamespace(vendor="nvidia", vram_total_gib=6.0, compute_capability="7.5")])
    doctor.collect(hw, [(str(Path(__file__).resolve()), "LM Studio")])
    assert ran

    def only_reads(args: list[str]) -> bool:
        program, rest = args[0], args[1:]
        if program == "powershell":
            return rest[-1].startswith("Get-") and not re.search(r"\b(Set|Remove|New|Stop|Start|Clear|Disable|Enable)-", rest[-1])
        if program == "nvidia-smi":
            return all(a in ("-q", "-d", "MEMORY") or a.startswith(("--query-gpu=", "--format=")) for a in rest)
        allowed = {"powercfg": "/getactivescheme", "sysctl": "-n", "pmset": "-g", "dmidecode": "-t", "diskutil": "info", "df": "-P"}
        return rest[0] == allowed.get(program)

    assert [a for a in ran if not only_reads(a)] == []


def test_comparison_ignores_noise_and_says_what_was_fixed():
    before = {"date": "d1", "memory_gbs": 12.5, "losses": ["ram-speed", "model-disk"], "model": {"name": "m", "engine": "lmstudio", "tps": 10.0}}
    after = {"date": "d2", "memory_gbs": 13.0, "losses": ["model-disk"], "model": {"name": "m", "engine": "lmstudio", "tps": 14.0}}
    assert doctor.compare(before, after) == [
        "Memory copy: 12.5 then, 13 GB/s now (within normal variation).",
        "m, writing: 10 then, 14 tokens a second now (+40%).",
        "No longer found: Memory speed.",
    ]


def test_a_difference_without_any_change_is_not_presented_as_a_gain():
    lines = doctor.compare({"memory_gbs": 13.5, "losses": ["ram-speed"]}, {"memory_gbs": 11.5, "losses": ["ram-speed"]})
    assert lines == ["Memory copy: 13.5 then, 11.5 GB/s now (-15%).",
                     "What was found is the same as then, so the difference may only come from other programs running."]


def test_the_difference_a_fix_made_stays_visible_after_measuring_again():
    old, broken, fixed = ({"date": d, "losses": losses} for d, losses in (("1", ["ram-speed"]), ("2", ["ram-speed"]), ("3", [])))
    assert doctor.baseline([old, broken], fixed) is broken
    assert doctor.baseline([old, broken, fixed], {"losses": []}) is broken
    assert doctor.baseline([old], broken) is old
    assert doctor.baseline([], fixed) is None
    timed = {"date": "4", "losses": ["ram-speed"], "model": {"name": "m"}}
    assert doctor.baseline([timed, broken], {"losses": [], "model": {"name": "m"}}) is timed


def test_measurements_are_kept_and_a_damaged_file_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(doctor, "get_config_dir", lambda: tmp_path)
    assert doctor.load_history() == []
    for n in range(60):
        doctor.save_measurement({"date": str(n), "memory_gbs": 10.0, "losses": []})
    assert len(doctor.load_history()) == 50 and doctor.load_history()[-1]["date"] == "59"
    (tmp_path / "doctor.json").write_text("not json", encoding="utf-8")
    assert doctor.load_history() == []


def test_memory_measurement_returns_a_speed():
    assert doctor.measure_memory(available_gib=1, threads=2, seconds=0.05, rounds=1) > 0


def test_only_the_computer_name_system_and_known_findings_are_shared():
    findings = [doctor.Finding("ram-speed", "loss", "serial 123"), doctor.Finding("power-saver", "ok", "fine")]
    report = doctor.trap_report("Acme <b>Board</b> @someone", findings, "Windows")
    assert report == {"schema": 1, "board": "Acme bBoardb someone", "os": "Windows", "losses": ["ram-speed"]}
    assert "serial" not in doctor.trap_url(report) and "template=share-traps.yml" in doctor.trap_url(report)
    assert doctor.trap_report("Acme", [], "Windows") is None
    with pytest.raises(ValueError):
        doctor.clean_trap({"board": "Acme", "os": "Windows", "losses": ["made-up"]})


def issue(number: int, login: str, report: dict) -> dict:
    return {"number": number, "user": {"login": login}, "body": f"### Traps report\n\n```json\n{json.dumps(report)}\n```\n"}


def test_shared_traps_are_counted_once_per_person_and_computer():
    base = {"board": "Acme B1", "os": "Windows"}
    boards, rejected = update_community.build_traps([
        issue(1, "ann", {**base, "losses": ["ram-speed"]}),
        issue(2, "ann", {**base, "losses": ["model-disk"]}),  # Replaces the first one.
        issue(3, "bob", {**base, "board": "acme b1", "losses": ["model-disk", "power-saver"]}),
        issue(4, "eve", {**base, "losses": []}),
        {"number": 5, "user": {"login": "x"}, "body": "### Setup\n\nsomething else"},
    ])
    assert boards == [{"board": "Acme B1", "os": "Windows", "people": 2, "losses": {"model-disk": 2, "power-saver": 1}}]
    assert [i["number"] for i, _ in rejected] == [4]
    assert doctor.same_board("ACME B1", boards) == boards and doctor.same_board("", boards) == []

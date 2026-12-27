"""The egress map names hosts and keys, never their values."""

from __future__ import annotations

import json

from local_ai_fit import egress

SECRET = "sk-VERY-SECRET-123"


def make_home(tmp_path):
    (tmp_path / ".cursor").mkdir()
    (tmp_path / ".cursor" / "mcp.json").write_text(json.dumps({"mcpServers": {
        "remote": {"url": f"https://user:{SECRET}@mcp.example.com/{SECRET}/sse?key={SECRET}", "headers": {"Authorization": SECRET}},
        "local": {"command": "C:\\tools\\npx.cmd", "args": ["--token", SECRET], "env": {"GITHUB_TOKEN": SECRET, "DEBUG": SECRET}},
    }}), encoding="utf-8")
    (tmp_path / ".continue").mkdir()
    (tmp_path / ".continue" / "config.yaml").write_text(f"models:\n  - apiBase: http://localhost:11434\n    apiKey: {SECRET}\n",
                                                        encoding="utf-8")
    env = tmp_path / "appdata" / "anythingllm-desktop" / "storage"
    env.mkdir(parents=True)
    (env / ".env").write_text(f"OPEN_AI_KEY='{SECRET}'\nOLLAMA_BASE_PATH='http://10.0.0.5:11434'\nLLM_PROVIDER='x'\n", encoding="utf-8")
    return tmp_path


def test_no_secret_value_ever_appears(tmp_path):
    result = egress.scan(make_home(tmp_path), tmp_path / "appdata",
                         {"OPENAI_API_KEY": SECRET, "OPENAI_BASE_URL": f"https://{SECRET}@api.example.org/v1", "PATH": "/bin",
                          "HTTPS_PROXY": f"http://me:{SECRET}@proxy.lan:3128"})
    assert SECRET not in json.dumps(result)
    found = {(e["where"], e["name"]): (e["kind"], e["detail"], e["leaves"]) for e in result["entries"]}
    assert found[("Cursor", "remote")] == ("address", "mcp.example.com", True)
    assert found[("Cursor", "local")] == ("program", "npx.cmd", None)
    assert found[("Cursor", "local: GITHUB_TOKEN")] == ("key", "set", True)
    assert found[("this terminal", "OPENAI_BASE_URL")] == ("address", "api.example.org", True)
    assert found[("this terminal", "HTTPS_PROXY")] == ("address", "proxy.lan:3128", True)
    assert found[("Continue", "apiBase")] == ("address", "localhost:11434", False)
    assert found[("AnythingLLM", "OLLAMA_BASE_PATH")] == ("address", "10.0.0.5:11434", True)
    assert ("this terminal", "PATH") not in found and ("AnythingLLM", "LLM_PROVIDER") not in found


def test_listening_ports_say_who_can_reach_them():
    windows = "  TCP    0.0.0.0:11434   0.0.0.0:0   LISTENING   4\n  TCP    127.0.0.1:1234   0.0.0.0:0   LISTENING   5\n" \
              "  TCP    192.168.1.2:50000   1.2.3.4:443   ESTABLISHED   6\n"
    assert egress.parse_listening(windows, "win32") == [("0.0.0.0", 11434), ("127.0.0.1", 1234)]
    linux = "LISTEN 0 4096 [::]:8188 [::]:*\n"
    assert egress.parse_listening(linux, "linux") == [("::", 8188)]


def test_checklist_and_what_changed_since_last_time(tmp_path, monkeypatch):
    monkeypatch.setattr(egress, "get_config_dir", lambda: tmp_path)
    clean = {"entries": []}
    assert [ok for ok, _ in egress.checklist(clean, [], False)] == [True, True, True, True, True, None]
    assert egress.diff_since(clean, []) == (None, [])
    later = {"entries": [{"where": "environment", "name": "HF_TOKEN", "kind": "key", "detail": "set", "leaves": True}]}
    since, changes = egress.diff_since(later, [{"port": 1234, "program": "LM Studio", "from_network": True}])
    assert since and changes == ["new: environment: HF_TOKEN (key set)", "new: port 1234 (network)"]

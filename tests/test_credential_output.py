"""
No part of a credential reaches the terminal: ts-login and probe-auth print a
token's length, never its characters, and scripts/k8s/secrets.sh hides
kubectl's stderr on the Secret's apply (a failed apply prints the patch, value
included) and lists key names only. Stub collectors, stub HTTP and a stub
kubectl: no network, no cluster, and the real .env is never read.
"""

import base64
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from src.collectors import truthsocial_collector as ts

REPO = Path(__file__).resolve().parents[1]
FAKE_TOKEN = "fAkEtOkEn9QzWv7UxYr5TsPq3OnMl1KjIh8GfEd6CbA4"
FAKE_KEY = "sk-ant-FAKE-SECRET-VALUE-1234-zZyYxXwWvVuU"


def _leaks(secret: str, out: str, n: int = 6) -> list[str]:
    return [secret[i:i + n] for i in range(len(secret) - n + 1) if secret[i:i + n] in out]


@pytest.fixture
def ts_env(tmp_path, monkeypatch):
    """Fake credentials in the environment, load_dotenv a no-op (the real .env
    stays unread), and the token saved under tmp_path, never the repo's .env."""
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    for pair in ("TRUTHSOCIAL", "TRUTH_SOCIAL"):
        monkeypatch.setenv(f"{pair}_USERNAME", "fake-handle")
        monkeypatch.setenv(f"{pair}_PASSWORD", "FAKE-PASSWORD-1234")
    monkeypatch.delenv("TRUTHSOCIAL_TOKEN", raising=False)
    env = tmp_path / "env-file"
    real_save = ts.save_token_to_env
    monkeypatch.setattr(ts, "save_token_to_env", lambda token: real_save(token, env))
    return env


def test_ts_login_prints_no_part_of_the_token(ts_env, monkeypatch):
    from src.cli import main

    monkeypatch.setattr(ts, "request_token", lambda u, p: FAKE_TOKEN)
    res = CliRunner().invoke(main, ["ts-login"])
    assert res.exit_code == 0, res.output
    assert _leaks(FAKE_TOKEN, res.output) == []
    assert f"saved to {ts_env} ({len(FAKE_TOKEN)} characters)" in res.output
    assert f"TRUTHSOCIAL_TOKEN={FAKE_TOKEN}" in ts_env.read_text()


def test_ts_login_verify_prints_no_part_of_the_token(ts_env, monkeypatch):
    from src.cli import main

    monkeypatch.setattr(ts, "verify_security_code", lambda u, p, c, code: FAKE_TOKEN)
    res = CliRunner().invoke(main, ["ts-login", "--challenge-id", "fake-challenge", "--code", "000000"])
    assert res.exit_code == 0, res.output
    assert _leaks(FAKE_TOKEN, res.output) == []
    assert f"Verified. TRUTHSOCIAL_TOKEN saved to {ts_env} ({len(FAKE_TOKEN)} characters)" in res.output
    assert f"TRUTHSOCIAL_TOKEN={FAKE_TOKEN}" in ts_env.read_text()


def _fake_http(monkeypatch):
    """curl_cffi stubbed: the token grant returns FAKE_TOKEN, the descendants
    walk an empty page, the status a replies_count of 0."""
    from curl_cffi import requests as cffi_requests

    sent = []

    def post(url, **kw):
        return SimpleNamespace(status_code=200, text="", json=lambda: {"access_token": FAKE_TOKEN})

    def get(url, headers=None, **kw):
        sent.append(headers["Authorization"])
        return SimpleNamespace(status_code=200, text="", headers={}, json=lambda: (
            [] if "descendants" in url else {"replies_count": 0}))

    monkeypatch.setattr(cffi_requests, "post", post)
    monkeypatch.setattr(cffi_requests, "get", get)
    return sent


@pytest.mark.parametrize("saved", [True, False], ids=["saved-token", "password-grant"])
def test_probe_auth_prints_no_part_of_the_token(ts_env, monkeypatch, saved):
    from src.cli import main

    if saved:
        monkeypatch.setenv("TRUTHSOCIAL_TOKEN", FAKE_TOKEN)
    sent = _fake_http(monkeypatch)
    res = CliRunner().invoke(main, ["probe-auth", "--post-id", "1"])
    assert res.exit_code == 0, res.output
    assert _leaks(FAKE_TOKEN, res.output) == []
    assert f"Bearer token acquired ({len(FAKE_TOKEN)} characters)" in res.output
    assert sent and all(h == f"Bearer {FAKE_TOKEN}" for h in sent)


# ── scripts/k8s/secrets.sh ──────────────────────────────────────────

STUB_KUBECTL = """#!/bin/sh
# stub kubectl: logs its arguments; a Secret's apply fails as kubectl does,
# with the patch (value included) on stderr
echo "$*" >> "$STUB_LOG"
case "$*" in
  "create namespace"*) printf 'apiVersion: v1\\nkind: Namespace\\nmetadata:\\n  name: iran-sentiment\\n' ;;
  "apply -f -")
    in=$(cat)
    case "$in" in
      *'"kind": "Secret"'*)
        if [ -n "${STUB_APPLY_FAILS:-}" ]; then
          printf 'Error from server: error when applying patch:\\n%s\\n' "$in" >&2
          exit 1
        fi
        echo "secret/iran-sentiment-env configured" ;;
      *) echo "namespace/iran-sentiment unchanged" ;;
    esac ;;
  "-n iran-sentiment get secret iran-sentiment-env -o json")
    printf '{"kind": "Secret", "data": {"ANTHROPIC_API_KEY": "%s"}}\\n' "$STUB_B64" ;;
  *) echo "stub kubectl: unexpected arguments, object follows: $STUB_B64" >&2; exit 1 ;;
esac
"""


@pytest.fixture
def secrets_sh(tmp_path):
    """The script copied into a scratch repo whose .env holds a fake key and
    whose .venv/bin/python runs the repo's venv; kubectl is a stub, and the
    PATH has no real one."""
    root = tmp_path / "repo"
    (root / "scripts" / "k8s").mkdir(parents=True)
    script = root / "scripts" / "k8s" / "secrets.sh"
    shutil.copy(REPO / "scripts" / "k8s" / "secrets.sh", script)
    (root / ".env").write_text(f"ANTHROPIC_API_KEY={FAKE_KEY}\nOTHER_KEY=FAKE-OTHER-5678\n")
    venv_bin = root / ".venv" / "bin"
    venv_bin.mkdir(parents=True)
    py = venv_bin / "python"
    py.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "kubectl").write_text(STUB_KUBECTL)
    (stub / "kubectl").chmod(0o755)
    jq = shutil.which("jq")
    assert jq, "jq is needed on PATH"
    (stub / "jq").symlink_to(jq)
    env = {
        "PATH": f"{stub}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "STUB_LOG": str(tmp_path / "kubectl.log"),
        "STUB_B64": base64.b64encode(FAKE_KEY.encode()).decode(),
    }

    def run(**extra):
        return subprocess.run(["bash", str(script)], env={**env, **extra},
                              capture_output=True, text=True, timeout=60, check=False)

    run.log = tmp_path / "kubectl.log"
    run.b64 = env["STUB_B64"]
    return run


def test_secrets_sh_failed_apply_hides_the_value(secrets_sh):
    res = secrets_sh(STUB_APPLY_FAILS="1")
    out = res.stdout + res.stderr
    assert res.returncode != 0
    assert FAKE_KEY not in out and _leaks(FAKE_KEY, out) == []
    assert "failed; kubectl's error is hidden on purpose" in res.stderr
    # it stopped at the apply: no key listing after it
    assert "get secret" not in secrets_sh.log.read_text()


def test_secrets_sh_lists_key_names_only(secrets_sh):
    res = secrets_sh()
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines()[-1] == "ANTHROPIC_API_KEY"
    out = res.stdout + res.stderr
    assert FAKE_KEY not in out and secrets_sh.b64 not in out
    assert "FAKE-OTHER" not in out
    calls = secrets_sh.log.read_text()
    assert "-n iran-sentiment get secret iran-sentiment-env -o json" in calls
    assert "go-template" not in calls

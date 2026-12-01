#!/usr/bin/env python3
"""One-command launcher for the marlfin paper-trading platform (standard library only).

    python run.py              set up (first run only), start the server, open the dashboard
    python run.py --smoke      start, exercise the API end to end, stop; exit code 0 means healthy
    python run.py --test       install dev tools and run the test suite
    python run.py --docker     run the docker compose stack instead (api + postgres + redis)
    python run.py --help       all options

First run: creates .venv, installs dependencies, generates an API key under .marlfin/, and fetches
market data if data/real is missing. Later runs start in seconds. Paper trading only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
STATE = ROOT / ".marlfin"
UNIVERSE = ["SPY", "QQQ", "IWM", "EFA", "TLT", "GLD"]
MIN_PY = (3, 10)


def say(msg: str) -> None:
    print(f"[marlfin] {msg}", flush=True)


def die(msg: str, code: int = 1) -> None:
    print(f"[marlfin] ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def venv_python() -> Path:
    return VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(cmd: list[str], **kw) -> int:
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, **kw).returncode


def ensure_venv() -> Path:
    py = venv_python()
    if py.exists():
        return py
    say(f"creating virtual environment in {VENV}")
    try:
        venv.EnvBuilder(with_pip=True).create(VENV)
    except Exception as e:  # missing ensurepip on some Linux distros
        shutil.rmtree(VENV, ignore_errors=True)
        die(f"could not create a virtual environment ({e}). On Debian/Ubuntu: apt install python3-venv")
    return py


def ensure_deps(py: Path, extras: str, force: bool) -> None:
    digest = hashlib.sha256((ROOT / "pyproject.toml").read_bytes() + extras.encode()).hexdigest()
    stamp = STATE / f"deps-{extras}.stamp"
    if not force and stamp.exists() and stamp.read_text().strip() == digest:
        return
    say(f"installing dependencies [{extras}] (first run downloads PyTorch; this can take several minutes)")
    cmd = [py, "-m", "pip", "install", "--disable-pip-version-check", "-e", f".[{extras}]"]
    if sys.platform.startswith("linux"):  # avoid the multi-GB CUDA wheels; this app runs on CPU
        cmd += ["--extra-index-url", "https://download.pytorch.org/whl/cpu"]
    if run(cmd) != 0:
        die("dependency installation failed (see pip output above)")
    STATE.mkdir(exist_ok=True)
    stamp.write_text(digest)


def load_dotenv(path: Path) -> None:
    """Fill os.environ from a .env file without overriding values already set."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip("'\"")
        if v and not os.environ.get(k.strip()):
            os.environ[k.strip()] = v


def api_key() -> str:
    if os.environ.get("MARLFIN_API_KEYS"):
        return os.environ["MARLFIN_API_KEYS"].split(",")[0].strip()
    f = STATE / "api_key"
    if not f.exists():
        STATE.mkdir(exist_ok=True)
        f.write_text(secrets.token_urlsafe(18))
        try:
            f.chmod(0o600)
        except OSError:
            pass
    return f.read_text().strip()


def data_ready(data_dir: Path) -> bool:
    return all((data_dir / f"{s}.csv").exists() for s in UNIVERSE)


def ensure_data(py: Path, data_dir: Path, refresh: bool) -> None:
    if data_ready(data_dir) and not refresh:
        return
    say("fetching market data from Yahoo (needs internet)")
    if run([py, "scripts/fetch_yahoo.py", "--out", data_dir]) != 0:
        if data_ready(data_dir):
            say("refresh failed; continuing with the existing data")
        else:
            say("WARNING: no market data available; the app will use a synthetic market")


def free_port(host: str, start: int) -> int:
    for p in range(start, start + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1" if host in ("0.0.0.0", "") else host, p)) != 0:
                return p
    die(f"no free port in {start}-{start + 19}; use --port")
    return start


def http(url: str, key: str | None = None, method: str = "GET"):
    req = urllib.request.Request(
        url, method=method, data=b"" if method == "POST" else None,
        headers={"x-api-key": key} if key else {},
    )
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=180) as r:
        body = r.read().decode("utf-8")
    return json.loads(body) if body.lstrip().startswith(("{", "[")) else body


def wait_healthy(proc: subprocess.Popen, base: str, timeout: float = 240) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            die(f"server exited early with code {proc.returncode}")
        try:
            if http(base + "/health").get("status") == "ok":
                return
        except Exception:
            time.sleep(1)
    proc.terminate()
    die("server did not become healthy in time")


def smoke(base: str, key: str) -> None:
    checks = []
    checks.append(("health", http(base + "/health")["status"] == "ok"))
    state = http(base + "/v2/state", key)
    checks.append(("state", state["equity"] > 0))
    stepped = http(base + "/v2/engine/step", key, "POST")
    checks.append(("step", stepped["last"]["status"] == "ok"))
    flags = {f["name"] for f in http(base + "/v2/flags", key)}
    checks.append(("flags", {"strategy.active", "engine.kill_switch"} <= flags))
    cmp_ = http(base + "/v2/compare?days=120", key)
    checks.append(("compare", len(cmp_["results"]) >= 4))
    checks.append(("ui", "marlfin" in http(base + "/ui")))
    checks.append(("auth", _rejects_bad_key(base)))
    for name, ok in checks:
        say(f"smoke {name:8s} {'ok' if ok else 'FAILED'}")
    if not all(ok for _, ok in checks):
        die("smoke test failed")
    say("smoke test passed")


def _rejects_bad_key(base: str) -> bool:
    try:
        http(base + "/v2/state", "wrong-key")
    except urllib.error.HTTPError as e:
        return e.code == 401
    return False


def serve(args, py: Path) -> int:
    load_dotenv(ROOT / ".env")
    key = api_key()
    data_dir = Path(os.environ.get("MARLFIN_DATA_DIR") or ROOT / "data" / "real")
    ensure_data(py, data_dir, args.refresh_data)
    ckpt = ROOT / "models" / "marl_default.pt"
    env = os.environ.copy()
    env.update({"MARLFIN_API_KEYS": key, "MARLFIN_DATA_DIR": str(data_dir)})
    env.setdefault("MARLFIN_FLAGS_STATE", str(STATE / "flags_state.json"))
    if ckpt.exists() and not env.get("MARLFIN_MARL_CHECKPOINT"):
        env["MARLFIN_MARL_CHECKPOINT"] = str(ckpt)
    port = free_port(args.host, args.port)
    if port != args.port:
        say(f"port {args.port} is busy, using {port}")
    cmd = [py, "-m", "uvicorn", "marlfin.api.main:app", "--host", args.host, "--port", str(port)]
    say("starting server (the first start takes a little while: it fits the regime model)")
    proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=env)
    base = f"http://127.0.0.1:{port}"
    try:
        wait_healthy(proc, base)
        if args.smoke:
            smoke(base, key)
            return 0
        url = f"{base}/ui#key={key}"
        say("ready")
        say(f"dashboard : {base}/ui")
        say(f"API key   : {key}   (stored in {STATE / 'api_key'})")
        say(f"API docs  : {base}/docs")
        if args.host not in ("127.0.0.1", "localhost"):
            say("WARNING: listening beyond localhost; anyone on your network with the key can control the paper book")
        if not args.no_browser:
            webbrowser.open(url)
        say("press Ctrl+C to stop")
        return proc.wait()
    except KeyboardInterrupt:
        say("stopping")
        return 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def docker(args) -> int:
    if not shutil.which("docker"):
        die("docker not found; run without --docker for the native setup")
    env_file = ROOT / ".env"
    if not env_file.exists():
        key, pw = api_key(), secrets.token_urlsafe(18)
        text = (ROOT / ".env.example").read_text(encoding="utf-8")
        text = text.replace("dev-key-change-me", key).replace("change-me-locally", pw)
        env_file.write_text(text, encoding="utf-8")
        say("created .env with a fresh API key and database password")
    load_dotenv(env_file)
    say(f"dashboard will be at http://127.0.0.1:8000/ui#key={api_key()}")
    return run(["docker", "compose", "up", "--build"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Set up and run the marlfin paper-trading platform.")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default: localhost only)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="do not open the dashboard")
    ap.add_argument("--refresh-data", action="store_true", help="re-download market data up to today")
    ap.add_argument("--reinstall", action="store_true", help="force dependency reinstall")
    ap.add_argument("--smoke", action="store_true", help="start, test the API end to end, stop")
    ap.add_argument("--test", action="store_true", help="install dev tools and run the test suite")
    ap.add_argument("--docker", action="store_true", help="use docker compose instead of a local venv")
    args = ap.parse_args()

    if sys.version_info < MIN_PY:
        die(f"Python {MIN_PY[0]}.{MIN_PY[1]}+ is required (found {sys.version.split()[0]})")
    if args.docker:
        return docker(args)
    py = ensure_venv()
    ensure_deps(py, "dev" if args.test else "api", args.reinstall)
    if args.test:
        return run([py, "-m", "pytest", "-q", "-p", "no:warnings"])
    return serve(args, py)


if __name__ == "__main__":
    sys.exit(main())

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "run_launcher", Path(__file__).resolve().parents[1] / "run.py"
)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_dotenv_does_not_override_and_skips_empty(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("# c\nA_KEY=from_file\nexport B_KEY='quoted'\nEMPTY=\nC_KEY=x=y\n")
    monkeypatch.setenv("A_KEY", "already")
    for k in ("B_KEY", "EMPTY", "C_KEY"):
        monkeypatch.delenv(k, raising=False)
    launcher.load_dotenv(env)
    import os

    assert os.environ["A_KEY"] == "already"
    assert os.environ["B_KEY"] == "quoted"
    assert os.environ["C_KEY"] == "x=y"
    assert "EMPTY" not in os.environ


def test_api_key_is_generated_once_and_env_wins(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "STATE", tmp_path / "state")
    monkeypatch.delenv("MARLFIN_API_KEYS", raising=False)
    first = launcher.api_key()
    assert len(first) >= 16 and launcher.api_key() == first
    monkeypatch.setenv("MARLFIN_API_KEYS", "k1,k2")
    assert launcher.api_key() == "k1"


def test_free_port_skips_busy_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        assert launcher.free_port("127.0.0.1", busy) != busy


def test_bundled_data_and_checkpoint_present():
    root = Path(launcher.ROOT)
    assert launcher.data_ready(root / "data" / "real")
    assert (root / "models" / "marl_default.pt").exists()

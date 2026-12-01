"""Feature flags: declared in YAML, read through `FeatureDecisions`, changed at runtime with an audit trail."""

from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import yaml

DEFAULT_DEFS = Path(__file__).with_name("flags.yaml")
CATEGORIES = ("release", "experiment", "ops", "permission")


class FlagError(ValueError):
    pass


@dataclass(frozen=True)
class FlagDef:
    name: str
    category: str
    type: str
    default: Any
    description: str
    owner: str
    choices: tuple[str, ...] = ()
    expires: date | None = None
    locked: bool = False

    def coerce(self, value: Any) -> Any:
        if self.type == "bool":
            if isinstance(value, str) and value.lower() in ("true", "false", "1", "0", "on", "off"):
                return value.lower() in ("true", "1", "on")
            if isinstance(value, bool):
                return value
            raise FlagError(f"{self.name}: expected a boolean")
        if value not in self.choices:
            raise FlagError(f"{self.name}: must be one of {list(self.choices)}")
        return value

    def is_expired(self, today: date) -> bool:
        return self.expires is not None and today > self.expires


def load_definitions(path: str | Path = DEFAULT_DEFS) -> dict[str, FlagDef]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["flags"]
    defs: dict[str, FlagDef] = {}
    for r in raw:
        if r["category"] not in CATEGORIES:
            raise FlagError(f"{r['name']}: unknown category {r['category']}")
        if r["name"] in defs:
            raise FlagError(f"duplicate flag {r['name']}")
        d = FlagDef(
            name=r["name"], category=r["category"], type=r["type"], default=r["default"],
            description=r["description"], owner=r["owner"],
            choices=tuple(r.get("choices", ())), expires=r.get("expires"),
            locked=bool(r.get("locked", False)),
        )  # fmt: skip
        d.coerce(d.default)
        defs[d.name] = d
    return defs


def parse_overrides(text: str) -> dict[str, str]:
    """'a=true,b=hrp' -> {'a': 'true', 'b': 'hrp'}"""
    out: dict[str, str] = {}
    for part in (text or "").split(","):
        if part.strip():
            k, _, v = part.partition("=")
            out[k.strip()] = v.strip()
    return out


@dataclass
class FlagStore:
    defs: dict[str, FlagDef]
    initial: dict[str, Any] = field(default_factory=dict)
    state_path: Path | None = None
    audit_maxlen: int = 500

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._audit: deque[dict] = deque(maxlen=self.audit_maxlen)
        self._values = {n: d.default for n, d in self.defs.items()}
        saved: dict[str, Any] = {}
        if self.state_path and Path(self.state_path).exists():
            saved = json.loads(Path(self.state_path).read_text(encoding="utf-8"))
        for source in (saved, self.initial):
            for name, v in source.items():
                d = self._def(name)
                if d.locked:
                    continue
                self._values[name] = d.coerce(v)

    def _def(self, name: str) -> FlagDef:
        if name not in self.defs:
            raise KeyError(name)
        return self.defs[name]

    def get(self, name: str) -> Any:
        self._def(name)
        with self._lock:
            return self._values[name]

    def set(self, name: str, value: Any, actor: str) -> dict:
        d = self._def(name)
        new = d.coerce(value)
        with self._lock:
            old = self._values[name]
            if d.locked and new != old:
                raise FlagError(f"{name} is locked")
            self._values[name] = new
            entry = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "flag": name, "old": old, "new": new, "actor": actor,
            }  # fmt: skip
            self._audit.append(entry)
            self._persist()
        return entry

    def _persist(self) -> None:
        if not self.state_path:
            return
        changed = {n: v for n, v in self._values.items() if v != self.defs[n].default}
        p = Path(self.state_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(changed, indent=2), encoding="utf-8")

    def snapshot(self, today: date | None = None) -> list[dict]:
        today = today or date.today()
        with self._lock:
            vals = dict(self._values)
        return [
            {
                "name": d.name, "category": d.category, "type": d.type, "value": vals[n],
                "default": d.default, "choices": list(d.choices), "description": d.description,
                "owner": d.owner, "expires": d.expires.isoformat() if d.expires else None,
                "expired": d.is_expired(today), "locked": d.locked,
            }
            for n, d in self.defs.items()
        ]  # fmt: skip

    def audit(self, limit: int = 100) -> list[dict]:
        with self._lock:
            return list(self._audit)[-limit:]

    def expired(self, today: date | None = None) -> list[str]:
        today = today or date.today()
        return [n for n, d in self.defs.items() if d.is_expired(today)]


class FeatureDecisions:
    """The one place the rest of the code asks 'is X on?'. No other module reads raw flags."""

    def __init__(self, store: FlagStore):
        self.store = store

    @property
    def strategy(self) -> str:
        return self.store.get("strategy.active")

    @property
    def vol_target(self) -> bool:
        return self.store.get("overlay.vol_target")

    @property
    def regime_filter(self) -> bool:
        return self.store.get("overlay.regime_filter")

    @property
    def drawdown_breaker(self) -> bool:
        return self.store.get("risk.drawdown_breaker")

    @property
    def turnover_cap(self) -> bool:
        return self.store.get("risk.turnover_cap")

    @property
    def kill_switch(self) -> bool:
        return self.store.get("engine.kill_switch")

    @property
    def live_feed(self) -> bool:
        return self.store.get("feed.live")

    @property
    def llm_briefing(self) -> bool:
        return self.store.get("llm.briefing")

    @property
    def llm_research_agent(self) -> bool:
        return self.store.get("llm.research_agent")

    @property
    def require_human_approval(self) -> bool:
        return self.store.get("llm.require_human_approval")


def build_flags(
    overrides: str = "", state_path: str | Path | None = None, defs_path: str | Path = DEFAULT_DEFS
) -> FeatureDecisions:
    defs = load_definitions(defs_path)
    store = FlagStore(defs, parse_overrides(overrides), Path(state_path) if state_path else None)
    return FeatureDecisions(store)

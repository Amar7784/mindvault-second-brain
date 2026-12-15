"""Helpers for running MindVault as a public demo (DEMO_MODE=true).

Every visitor works in a private copy of the sample vaults, tied to their browser tab by an unguessable
id the page sends in a header. Their questions, notes, uploads and new vaults stay in that copy, which
nobody else can reach and which is deleted after a set time. The shared sample data is never changed.
"""
from __future__ import annotations

import ipaddress
import re
import shutil
import tempfile
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path

from starlette.requests import Request

from .brain import SecondBrain
from .config import Settings
from .memory import MemoryManager
from .vault import VaultManager

SESSION_HEADER = "X-MindVault-Session"
SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{22,64}$")


@dataclass
class Workspace:
    sid: str
    root: Path
    created: float
    brain: SecondBrain
    uploads: list[str] = field(default_factory=list)
    new_vaults: list[str] = field(default_factory=list)
    owner: str = ""  # the visitor's address


class SessionStore:
    """Private per-visitor copies of the sample vaults, with a fixed lifetime and a cap on how many exist."""

    def __init__(self, settings: Settings, base: SecondBrain, ttl_seconds: int, max_sessions: int) -> None:
        self.settings = settings
        self.base = base
        self.ttl = ttl_seconds
        self.max_sessions = max_sessions
        self.dir = Path(tempfile.mkdtemp(prefix="mindvault-sessions-"))
        self._items: dict[str, Workspace] = {}
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def _drop(self, sid: str) -> None:
        ws = self._items.pop(sid, None)
        if ws:
            shutil.rmtree(ws.root, ignore_errors=True)

    def purge_expired(self, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            for sid in [s for s, ws in self._items.items() if now - ws.created > self.ttl]:
                self._drop(sid)

    def get(self, sid: str | None) -> Workspace | None:
        if not sid or not SESSION_ID.match(sid):
            return None
        self.purge_expired()
        return self._items.get(sid)

    def _make_room(self, owner: str) -> None:
        """When full, drop the oldest session of whoever holds the most, so one visitor can't push the others out."""
        held = Counter(ws.owner for ws in self._items.values())
        held[owner] += 1
        while len(self._items) >= self.max_sessions:
            victim = min(self._items.values(), key=lambda w: (-held[w.owner], w.created))
            held[victim.owner] -= 1
            self._drop(victim.sid)

    def get_or_create(self, sid: str | None, owner: str = "") -> Workspace | None:
        """The visitor's workspace, made on their first change. None if the id is missing or malformed."""
        if not sid or not SESSION_ID.match(sid):
            return None
        ws = self.get(sid)
        if ws:
            return ws
        with self._lock:
            if sid in self._items:
                return self._items[sid]
            self._make_room(owner)
            root = self.dir / sid
            src = self.settings.data_dir
            # copytree keeps file times, so the copied index matches its files and nothing is OCR'd again
            shutil.copytree(src / "vaults", root / "vaults")
            if (src / "index").exists():
                shutil.copytree(src / "index", root / "index")
            own = self.settings.model_copy(update={"data_dir": root, "max_notes": self.settings.demo_max_notes})
            shared = self.base
            brain = SecondBrain(own, vaults=VaultManager(own, shared.vaults.ocr, shared.vaults.reranker),
                                generator=shared.generator, memory=MemoryManager(own.memory_dir, own.max_notes))
            ws = Workspace(sid=sid, root=root, created=time.time(), brain=brain, owner=owner)
            self._items[sid] = ws
            return ws

    def expires_in(self, ws: Workspace) -> int:
        return max(0, int(ws.created + self.ttl - time.time()))

    def close(self) -> None:
        with self._lock:
            self._items.clear()
        shutil.rmtree(self.dir, ignore_errors=True)


class RateLimiter:
    """Sliding-window limiter: at most `limit` events per `window` seconds for each key."""

    def __init__(self, limit: int, window: float) -> None:
        self.limit = limit
        self.window = window
        self._events: dict[str, deque] = {}
        self._next_sweep = 0.0
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        with self._lock:
            if now >= self._next_sweep:  # forget visitors who have gone quiet, so memory stays bounded
                self._events = {k: v for k, v in self._events.items() if v and now - v[-1] < self.window}
                self._next_sweep = now + self.window
            q = self._events.setdefault(key, deque())
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


def client_ip(request: Request, settings: Settings) -> str:
    """The visitor's address for the per-visitor limits, only from places a visitor can't write to.

    Anyone can send X-Forwarded-For, and proxies add to the end of it, so its first entry proves nothing."""
    peer = request.client.host if request.client else ""
    header = settings.client_ip_header or ("cf-connecting-ip" if settings.render else "")
    candidates = [request.headers.get(header, "").split(",")[-1]] if header else []
    if settings.render and not settings.client_ip_header:
        # Only if Render stops passing Cloudflare's header on: every visitor would otherwise share one limit.
        # This one can be faked, so the demo's overall limits are what still hold.
        candidates.append(request.headers.get("x-forwarded-for", "").split(",")[0])
    for value in [*candidates, peer]:
        try:
            ip = ipaddress.ip_address(value.strip())
        except ValueError:
            continue
        if ip.version == 6:  # one connection usually gets a whole /64, so count it as one visitor
            return str(ip.ipv4_mapped or ipaddress.ip_network((ip, 64), strict=False))
        return str(ip)
    return peer or "unknown"

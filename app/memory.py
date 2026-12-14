"""Per-vault memory.

Two kinds, both stored in data/memory/<vault>.json and never shared between vaults:

- Chats: each conversation's turns. The recent turns are used to understand follow-up
  questions ("and what time does it leave?"), and past chats can be reopened later.
- Notes: long-term facts the user asked the vault to remember ("remember that I prefer
  aisle seats"). Notes are searched together with the documents and cited like them.
"""
from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .chunking import Chunk
from .text import tokenize

REMEMBER = re.compile(r"^\s*(?:please\s+)?(?:remember|note|keep in mind)(?:\s+that|\s*:)?\s+(?P<fact>.{3,})$",
                      re.IGNORECASE | re.DOTALL)
FOLLOW_UP_START = re.compile(r"^\s*(and|also|what about|how about|same for|then)\b", re.IGNORECASE)
FOLLOW_UP_WORDS = {"it", "its", "that", "this", "those", "these", "they", "them", "there", "he", "she", "one"}


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_remember(message: str) -> str | None:
    """'Remember that my seat preference is aisle.' -> 'My seat preference is aisle.'"""
    m = REMEMBER.match(message)
    if not m:
        return None
    fact = m.group("fact").strip()
    return fact[:1].upper() + fact[1:] if fact else None


def needs_context(question: str) -> bool:
    words = re.findall(r"[a-z']+", question.lower())
    return bool(FOLLOW_UP_START.match(question)) or bool(FOLLOW_UP_WORDS & set(words)) or len(tokenize(question)) <= 2


def heuristic_rewrite(question: str, history: list[dict]) -> str:
    """Offline follow-up handling: add the previous question to a question that leans on it."""
    previous = next((t["query"] for t in reversed(history)
                     if t["role"] == "user" and t.get("query") and not parse_remember(t.get("text", ""))), None)
    if previous and needs_context(question):
        return f"{question} ({previous})"
    return question


class MemoryStore:
    def __init__(self, path: Path, max_notes: int = 200) -> None:
        self.path = path
        self.max_notes = max_notes
        self._lock = threading.Lock()
        try:
            self.data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {}
        self.data.setdefault("notes", [])
        self.data.setdefault("chats", {})

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        tmp.replace(self.path)

    # ------------------------------------------------------------------ notes
    def add_note(self, text: str, chat_id: str | None = None) -> dict:
        note = {"id": uuid.uuid4().hex[:10], "text": text.strip(), "created": now(), "chat_id": chat_id}
        with self._lock:
            self.data["notes"].append(note)
            self.data["notes"] = self.data["notes"][-self.max_notes:]
            self._save()
        return note

    def notes(self) -> list[dict]:
        return list(self.data["notes"])

    def delete_note(self, note_id: str) -> bool:
        with self._lock:
            before = len(self.data["notes"])
            self.data["notes"] = [n for n in self.data["notes"] if n["id"] != note_id]
            changed = len(self.data["notes"]) != before
            if changed:
                self._save()
        return changed

    def note_chunks(self) -> list[Chunk]:
        return [Chunk(id=f"memory#{n['id']}", document="Memory note", section=n["created"][:10], text=n["text"],
                      kind="memory", method="memory", metadata={"note_id": n["id"]}) for n in self.data["notes"]]

    # ------------------------------------------------------------------ chats
    def append_turn(self, chat_id: str, turn: dict) -> None:
        with self._lock:
            chat = self.data["chats"].setdefault(chat_id, {"id": chat_id, "title": "", "created": now(), "turns": []})
            if not chat["title"] and turn["role"] == "user":
                chat["title"] = turn["text"][:60]
            chat["turns"].append({**turn, "at": now()})
            chat["updated"] = now()
            self._save()

    def history(self, chat_id: str, turns: int) -> list[dict]:
        chat = self.data["chats"].get(chat_id)
        return chat["turns"][-turns:] if chat else []

    def chats(self) -> list[dict]:
        items = [{"id": c["id"], "title": c["title"], "turns": len(c["turns"]), "updated": c.get("updated", c["created"])}
                 for c in self.data["chats"].values()]
        return sorted(items, key=lambda c: c["updated"], reverse=True)

    def chat(self, chat_id: str) -> dict | None:
        return self.data["chats"].get(chat_id)

    def delete_chat(self, chat_id: str) -> bool:
        with self._lock:
            found = self.data["chats"].pop(chat_id, None) is not None
            if found:
                self._save()
        return found


class MemoryManager:
    def __init__(self, directory: Path, max_notes: int = 200) -> None:
        self.directory = directory
        self.max_notes = max_notes
        self._stores: dict[str, MemoryStore] = {}
        self._lock = threading.Lock()

    def for_vault(self, vault: str) -> MemoryStore:
        with self._lock:
            if vault not in self._stores:
                self._stores[vault] = MemoryStore(self.directory / f"{vault}.json", self.max_notes)
            return self._stores[vault]

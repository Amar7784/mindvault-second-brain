"""The question-answering pipeline:

message -> (save a note | rewrite follow-up -> hybrid search over vault + notes -> refuse | answer) -> cite -> remember the turn
"""
from __future__ import annotations

import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from urllib.parse import quote

from .chunking import Chunk
from .config import Settings
from .llm import REFUSAL, AnswerGenerator, build_generator
from .memory import MemoryManager, parse_remember
from .ocr import build_ocr
from .search import Hit, build_reranker
from .vault import VaultManager


@dataclass
class Source:
    n: int
    document: str
    section: str
    kind: str
    page: int | None
    method: str
    relevance: float
    keyword_rank: int | None
    vector_rank: int | None
    snippet: str
    file_url: str | None = None
    note_id: str | None = None


@dataclass
class Answer:
    answer: str
    refused: bool
    sources: list[Source]
    chat_id: str
    query: str
    top_relevance: float
    latency_ms: int
    remembered: dict | None = None
    debug: list[dict] = field(default_factory=list)


class SecondBrain:
    def __init__(self, settings: Settings, vaults: VaultManager | None = None,
                 generator: AnswerGenerator | None = None, memory: MemoryManager | None = None) -> None:
        self.settings = settings
        self.vaults = vaults or VaultManager(settings, build_ocr(settings), build_reranker(settings))
        self.generator = generator or build_generator(settings)
        self.memory = memory or MemoryManager(settings.memory_dir, settings.max_notes)

    def ask(self, vault_name: str, message: str, chat_id: str | None = None, top_k: int | None = None) -> Answer:
        start = time.perf_counter()
        vault = self.vaults.get(vault_name)  # KeyError if it doesn't exist
        mem = self.memory.for_vault(vault.name)
        chat_id = chat_id or uuid.uuid4().hex[:12]
        message = message.strip()

        def done(text: str, refused: bool, sources: list[Source], query: str, top: float,
                 hits: list[Hit] | None = None, remembered: dict | None = None) -> Answer:
            mem.append_turn(chat_id, {"role": "user", "text": message, "query": query})
            mem.append_turn(chat_id, {"role": "assistant", "text": text, "refused": refused,
                                      "sources": [asdict(s) for s in sources]})
            debug = [{"document": h.chunk.document, "page": h.chunk.page, "relevance": round(h.relevance, 3),
                      "keyword_rank": h.keyword_rank, "vector_rank": h.vector_rank} for h in (hits or [])[:6]]
            return Answer(text, refused, sources, chat_id, query, round(top, 4),
                          int((time.perf_counter() - start) * 1000), remembered, debug)

        # 1. "Remember that ..." becomes a long-term note for this vault only.
        fact = parse_remember(message)
        if fact:
            note = mem.add_note(fact, chat_id)
            return done(f"Got it. I'll remember this in the {vault.name} vault: \"{fact}\"", False, [], message, 1.0,
                        remembered=note)

        # 2. Follow-ups lean on the chat so far: turn them into a standalone search query.
        history = mem.history(chat_id, self.settings.history_turns)
        query = self.generator.rewrite(message, history)[:400]

        # 3. Hybrid search over this vault's documents plus its memory notes.
        hits = vault.search(query, extra=mem.note_chunks())
        top = hits[0].relevance if hits else 0.0

        # Guardrail 1: nothing relevant enough -> refuse without calling the LLM.
        if not hits or top < self.settings.threshold:
            return done(REFUSAL, True, [], query, top, hits)

        floor = max(self.settings.threshold * 0.6, top * 0.5)
        hits = [h for h in hits[: top_k or self.settings.top_k] if h.relevance >= floor]
        context = query if query != message else ""
        text = self.generator.answer(message, [h.chunk for h in hits], history, context).strip()

        # Guardrail 2: the model itself said the passages don't cover it.
        if not text or text.rstrip(".").lower().startswith(REFUSAL.rstrip(".").lower()):
            return done(REFUSAL, True, [], query, top, hits)

        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(hits)})
        sources = [self._source(vault.name, n, hits[n - 1]) for n in (cited or range(1, len(hits) + 1))]
        return done(text, False, sources, query, top, hits)

    @staticmethod
    def _source(vault: str, n: int, hit: Hit) -> Source:
        c: Chunk = hit.chunk
        url = None
        if c.kind in ("image", "pdf"):
            url = f"/api/vaults/{vault}/files/{quote(c.document)}"
        return Source(n=n, document=c.document, section=c.section, kind=c.kind, page=c.page, method=c.method,
                      relevance=round(hit.relevance, 3), keyword_rank=hit.keyword_rank, vector_rank=hit.vector_rank,
                      snippet=snippet(c.text, c.section), file_url=url, note_id=c.metadata.get("note_id"))


def snippet(text: str, section: str, limit: int = 280) -> str:
    if section and text.startswith(section):
        text = text[len(section):]
    text = re.sub(r"(^|\n)\s*([-*•]|\d+[.)])\s+", r"\1", text)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"

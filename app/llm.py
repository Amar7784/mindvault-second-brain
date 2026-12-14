"""Answer generators. Each takes the question, numbered passages and recent chat turns.

All of them can also rewrite a follow-up question into a standalone search query."""
from __future__ import annotations

import math
import re
from typing import Protocol

from .chunking import Chunk
from .google_ai import ConfigError
from .memory import heuristic_rewrite
from .text import synonyms, tokenize

REFUSAL = "I don't know based on this vault."

SYSTEM_PROMPT = f"""You are a personal knowledge assistant. Answer using ONLY the numbered passages, which come from
the user's own files (documents, PDFs, and text read from screenshots) and from notes the user asked you to remember.
Rules:
- Base every statement on the passages. Do not use outside knowledge.
- Cite the passages you used inline with their numbers, like [1] or [2][3].
- Text read from screenshots can contain small OCR errors; read through them, but never invent details.
- Be concise: a few sentences, or a short list when the answer is a list.
- If the passages do not contain the answer, reply with exactly: {REFUSAL}"""

REWRITE_PROMPT = """Rewrite the user's last message as one standalone search query, using the conversation only to
resolve words like "it", "that" or "there". Keep names, numbers and codes exactly. Output only the query."""


def label(c: Chunk) -> str:
    if c.kind == "memory":
        return f"memory note saved {c.section}"
    where = c.document + (f", page {c.page}" if c.page else "") + (f" / {c.section}" if c.section else "")
    return where + (" (text read from an image)" if c.method == "ocr" else "")


def format_context(passages: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] ({label(c)})\n{c.text}" for i, c in enumerate(passages, start=1))


def format_history(history: list[dict]) -> str:
    return "\n".join(f"{t['role']}: {t['text']}" for t in history[-6:])


def user_prompt(question: str, passages: list[Chunk], history: list[dict]) -> str:
    convo = f"Earlier in this chat:\n{format_history(history)}\n\n" if history else ""
    return f"{convo}Passages:\n\n{format_context(passages)}\n\nQuestion: {question}"


class AnswerGenerator(Protocol):
    name: str

    def answer(self, question: str, passages: list[Chunk], history: list[dict], context: str = "") -> str: ...
    def rewrite(self, question: str, history: list[dict]) -> str: ...


# --------------------------------------------------------------------------- extractive (offline)
def _lines(body: str) -> list[str]:
    """Clean lines, re-joining lines that a screenshot or PDF wrapped mid-sentence."""
    out: list[str] = []
    for raw in body.splitlines():
        line = raw.strip().lstrip("-*•●○▪◦").strip().strip("|").strip()
        if not line or line.startswith("---"):
            out.append("")
            continue
        line = re.sub(r"\s*\|\s*", ", ", line)  # table rows read as one sentence
        if out and out[-1] and out[-1][-1:] not in ".!?:" and line[:1].islower():
            out[-1] = f"{out[-1]} {line}"
        else:
            out.append(line)
    return [ln for ln in out if ln]


def _is_label(line: str) -> bool:
    """A short heading or field label whose value is on the next line ("Booking reference" / "QX7K2M")."""
    if line[-1:] in ".!?:," or len(line.split()) > 3:
        return False
    return not re.search(r"\d", line) or bool(re.match(r"^\d+\.\s*[A-Za-z]", line))


def _is_table_header(line: str) -> bool:
    """A row of column names ("Plan Price Users Storage") above rows of values."""
    words = line.split()
    return 3 <= len(words) <= 8 and not re.search(r"[\d.!?:,]", line) and all(w[:1].isupper() for w in words)


def _sentences(chunk: Chunk) -> list[str]:
    body = chunk.text
    if chunk.section and body.startswith(chunk.section):
        body = body[len(chunk.section):]
    lines = _lines(body)
    merged: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_table_header(line):  # repeat the column names on every row that follows
            j = i + 1
            while j < len(lines) and re.search(r"\d", lines[j]) and not _is_table_header(lines[j]):
                merged.append(f"{line}: {lines[j]}")
                j += 1
            if j == i + 1:
                merged.append(line)
            i = j
        elif _is_label(line) and i + 1 < len(lines) and not _is_table_header(lines[i + 1]):  # "Booking reference" + "QX7K2M"
            merged.append(f"{line}: {lines[i + 1]}")
            i += 2
        else:
            merged.append(line)
            i += 1
    parts: list[str] = []
    for line in merged:
        parts.extend(s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", line) if s.strip())
    return parts


NEEDS_NUMBER = re.compile(r"\b(how (much|many|long|often|old)|what (time|date|day)|when|until|cost|price|fee|"
                          r"which version|how soon)\b", re.IGNORECASE)


NEEDS_TIME = re.compile(r"\b(what time|when does .*\b(leave|depart|arrive|land|open|close|start))\b", re.IGNORECASE)
NEEDS_DATE = re.compile(r"\b(when|what date|what day|until when|by when)\b", re.IGNORECASE)
DATE_WORDS = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b|\b(mon|tues|wednes|thurs|fri|satur|sun)day\b|"
                        r"\b\d{4}-\d{2}-\d{2}\b|\bq[1-4]\b", re.IGNORECASE)
QUESTION_FORMS = re.compile(r"\b(what time|how much|how many|how long|how often|what date|what day)\b", re.IGNORECASE)


class ExtractiveGenerator:
    """No-LLM mode: returns the retrieved sentences that best match the question, with citations."""

    name = "extractive"

    def __init__(self, max_sentences: int = 3) -> None:
        self.max_sentences = max_sentences

    def rewrite(self, question: str, history: list[dict]) -> str:
        return heuristic_rewrite(question, history)

    def answer(self, question: str, passages: list[Chunk], history: list[dict], context: str = "") -> str:
        base = set(tokenize(QUESTION_FORMS.sub(" ", question)))
        own = base | {s for t in base for s in synonyms(t)}
        ctx = set(tokenize(QUESTION_FORMS.sub(" ", context)))
        ctx = (ctx | {s for t in ctx for s in synonyms(t)}) - own
        q = own | ctx  # words from earlier in the chat count, but less than the question's own words
        wants_number = bool(NEEDS_NUMBER.search(question))
        wants_time = bool(NEEDS_TIME.search(question))
        wants_date = bool(NEEDS_DATE.search(question)) and not wants_time
        candidates = [(rank, pos, sent, set(tokenize(sent)))
                      for rank, chunk in enumerate(passages, start=1)
                      for pos, sent in enumerate(_sentences(chunk))]
        if not q or not candidates:
            return REFUSAL
        n = len(candidates)  # weight each question term by how rare it is among the candidates (IDF)
        weight = {t: math.log(1 + n / (1 + sum(t in c[3] for c in candidates))) * (0.3 if t in ctx else 1.0)
                  for t in q}
        scored, seen = [], set()
        for rank, pos, sent, terms in candidates:
            if sent.lower() in seen:
                continue
            seen.add(sent.lower())
            score = sum(weight[t] for t in q & terms)
            if not score:
                continue
            score *= 1 - 0.08 * (rank - 1)  # earlier passages ranked higher by the search
            if wants_number and not re.search(r"\d", sent):
                score *= 0.5  # "how much / when" questions want a figure or a date
            if wants_time and not re.search(r"\b\d{1,2}[:.]\d{2}\b", sent):
                score *= 0.5  # "what time" questions want a clock time
            if wants_date and not DATE_WORDS.search(sent):
                score *= 0.5  # "when" questions want a date
            if len(sent.split()) < 5:
                score *= 0.6  # bare labels and names make poor answers
            scored.append((score, rank, pos, sent))
        if not scored:
            return REFUSAL
        scored.sort(key=lambda s: -s[0])
        best = [s for s in scored if s[0] >= 0.7 * scored[0][0]][: self.max_sentences]
        best.sort(key=lambda s: (s[1], s[2]))  # keep document order
        out = []
        for _, rank, _, sent in best:
            sent = sent.rstrip()
            out.append(f"{sent}{'' if sent[-1:] in '.!?' else '.'} [{rank}]")
        return " ".join(out)


# --------------------------------------------------------------------------- chat-model base
class _ChatGenerator:
    name = "chat"

    def complete(self, system: str, prompt: str, max_tokens: int) -> str:  # pragma: no cover - network
        raise NotImplementedError

    def answer(self, question: str, passages: list[Chunk], history: list[dict], context: str = "") -> str:
        return self.complete(SYSTEM_PROMPT, user_prompt(question, passages, history), self.max_tokens).strip()

    def rewrite(self, question: str, history: list[dict]) -> str:
        if not history:
            return question
        prompt = f"Conversation:\n{format_history(history)}\n\nLast message: {question}"
        out = self.complete(REWRITE_PROMPT, prompt, 120).strip().strip('"')
        return out or question


class GeminiGenerator(_ChatGenerator):
    name = "gemini"

    def __init__(self, settings) -> None:
        from .google_ai import gemini_client

        self.client = gemini_client(settings)
        self.model = settings.gemini_model
        self.max_tokens = settings.max_answer_tokens

    def complete(self, system: str, prompt: str, max_tokens: int) -> str:
        from google.genai import types

        resp = self.client.models.generate_content(
            model=self.model, contents=prompt,
            config=types.GenerateContentConfig(system_instruction=system, max_output_tokens=max_tokens, temperature=0),
        )
        return resp.text or ""


class OpenAIGenerator(_ChatGenerator):
    name = "openai"

    def __init__(self, model: str, api_key: str | None, base_url: str | None, max_tokens: int) -> None:
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, prompt: str, max_tokens: int) -> str:
        resp = self.client.chat.completions.create(
            model=self.model, max_tokens=max_tokens, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""


class AnthropicGenerator(_ChatGenerator):
    name = "anthropic"

    def __init__(self, model: str, api_key: str | None, max_tokens: int) -> None:
        import anthropic

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens

    def complete(self, system: str, prompt: str, max_tokens: int) -> str:
        resp = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                           messages=[{"role": "user", "content": prompt}])
        if resp.stop_reason == "refusal":
            return REFUSAL
        return "".join(b.text for b in resp.content if b.type == "text")


def build_generator(settings) -> AnswerGenerator:
    p = settings.llm_provider
    if p == "extractive":
        return ExtractiveGenerator()
    if p == "gemini":
        return GeminiGenerator(settings)
    if p == "openai":
        if not settings.openai_api_key and not settings.openai_base_url:
            raise ConfigError("LLM_PROVIDER=openai needs OPENAI_API_KEY (or OPENAI_BASE_URL for a local server).")
        return OpenAIGenerator(settings.openai_model, settings.openai_api_key or "not-needed",
                               settings.openai_base_url, settings.max_answer_tokens)
    if p == "ollama":  # Ollama exposes an OpenAI-compatible API under /v1
        return OpenAIGenerator(settings.ollama_model, "ollama", settings.ollama_base_url.rstrip("/") + "/v1",
                               settings.max_answer_tokens)
    if p == "anthropic":
        if not settings.anthropic_api_key:
            raise ConfigError("LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY.")
        return AnthropicGenerator(settings.anthropic_model, settings.anthropic_api_key, settings.max_answer_tokens)
    raise ConfigError(f"Unknown LLM_PROVIDER: {p}")

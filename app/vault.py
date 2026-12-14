"""Vaults: isolated knowledge bases. Each has its own files, index, OCR cache and memory.

data/vaults/<vault>/   the source files (md, txt, pdf, png, jpg, webp)
data/index/<vault>/    chunks.json, vectors.npy, the embedder state and the OCR cache
data/memory/<vault>.json  long-term notes and past chats (see memory.py)

Nothing is shared between vaults: a question asked in one can only ever see that vault's chunks.
"""
from __future__ import annotations

import json
import re
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .chunking import SUPPORTED_EXTENSIONS, Chunk, chunk_pages, kind_of, load_pages
from .config import Settings
from .embeddings import Embedder, build_embedder
from .ocr import OCRCache, OCREngine
from .search import BM25, Hit, Reranker, hybrid_search
from .text import expand_query, tokenize

VAULT_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")


class VaultError(ValueError):
    pass


def check_vault_name(name: str) -> str:
    if not VAULT_NAME.match(name or ""):
        raise VaultError("Vault names use lowercase letters, digits and hyphens (max 40 characters).")
    return name


def safe_filename(name: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name or "").name)
    if not name or name.startswith(".") or Path(name).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise VaultError(f"Supported file types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    return name


class Vault:
    def __init__(self, name: str, settings: Settings, embedder: Embedder, ocr: OCREngine | None,
                 reranker: Reranker) -> None:
        self.name = check_vault_name(name)
        self.settings = settings
        self.embedder = embedder
        self.ocr = ocr
        self.reranker = reranker
        self.docs_dir = settings.vaults_dir / name
        self.index_dir = settings.index_dir / name
        self.chunks: list[Chunk] = []
        self.vectors: np.ndarray | None = None
        self.bm25 = BM25([])
        self.info: dict = {}
        self.status: dict = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ files
    def files(self) -> list[Path]:
        if not self.docs_dir.exists():
            return []
        return sorted(p for p in self.docs_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)

    def file_path(self, filename: str) -> Path:
        path = self.docs_dir / safe_filename(filename)
        if not path.exists():
            raise FileNotFoundError(filename)
        return path

    def _fingerprint(self) -> list:
        return [[p.name, p.stat().st_size, int(p.stat().st_mtime)] for p in self.files()]

    # ------------------------------------------------------------------ indexing
    def ingest(self) -> dict:
        with self._lock:
            cache = OCRCache(self.index_dir / "ocr_cache.json")
            chunks: list[Chunk] = []
            skipped: list[str] = []
            for path in self.files():
                pages = load_pages(path, self.ocr, cache)
                file_chunks = chunk_pages(path.name, pages, self.settings.chunk_size, self.settings.chunk_overlap)
                if not file_chunks:
                    skipped.append(path.name)
                chunks.extend(file_chunks)
            self.embedder.fit([c.text for c in chunks])
            self.vectors = self.embedder.embed([c.text for c in chunks]) if chunks else None
            self.chunks = chunks
            self.bm25 = BM25([tokenize(c.text) for c in chunks])
            self.info = {"embedding_provider": self.embedder.name,
                         "ocr_provider": self.ocr.name if self.ocr else "none",
                         "chunk_size": self.settings.chunk_size, "fingerprint": self._fingerprint()}
            self.index_dir.mkdir(parents=True, exist_ok=True)
            cache.save()
            self._save()
            return {"vault": self.name, "documents": len(self.files()), "chunks": len(chunks), "skipped": skipped}

    def _save(self) -> None:
        (self.index_dir / "chunks.json").write_text(
            json.dumps({"info": self.info, "chunks": [asdict(c) for c in self.chunks]}, indent=1), encoding="utf-8")
        if self.vectors is not None:
            np.save(self.index_dir / "vectors.npy", self.vectors)
        self.embedder.save(self.index_dir)

    def load_or_ingest(self) -> dict:
        """Load the saved index if it matches the files and settings, otherwise rebuild it."""
        with self._lock:
            meta = self.index_dir / "chunks.json"
            if meta.exists():
                data = json.loads(meta.read_text(encoding="utf-8"))
                info = data.get("info", {})
                same = (info.get("embedding_provider") == self.embedder.name
                        and info.get("ocr_provider") == (self.ocr.name if self.ocr else "none")
                        and info.get("chunk_size") == self.settings.chunk_size
                        and info.get("fingerprint") == self._fingerprint())
                vec_path = self.index_dir / "vectors.npy"
                if same and (vec_path.exists() or not data["chunks"]):
                    self.info = info
                    self.chunks = [Chunk(**c) for c in data["chunks"]]
                    self.vectors = np.load(vec_path) if vec_path.exists() else None
                    self.bm25 = BM25([tokenize(c.text) for c in self.chunks])
                    self.embedder.load(self.index_dir)
                    return {"vault": self.name, "documents": len(self.files()), "chunks": len(self.chunks),
                            "loaded": True}
            return {**self.ingest(), "loaded": False}

    # ------------------------------------------------------------------ reading
    def documents(self) -> list[dict]:
        per_doc: dict[str, dict] = {}
        for p in self.files():
            per_doc[p.name] = {"name": p.name, "kind": kind_of(p), "chunks": 0, "ocr": False,
                               "size_kb": round(p.stat().st_size / 1024, 1)}
        for c in self.chunks:
            d = per_doc.get(c.document)
            if d:
                d["chunks"] += 1
                d["ocr"] = d["ocr"] or c.method == "ocr"
        return list(per_doc.values())

    def search(self, query: str, *, mode: str | None = None, use_reranker: bool | None = None,
               extra: list[Chunk] | None = None) -> list[Hit]:
        """Search this vault. `extra` lets memory notes compete with the documents."""
        with self._lock:
            chunks, vectors, bm25 = self.chunks, self.vectors, self.bm25
            if extra:
                chunks = chunks + extra
                bm25 = BM25([tokenize(c.text) for c in chunks])
                if vectors is not None:
                    vectors = np.vstack([vectors, self.embedder.embed([c.text for c in extra])])
            qv = self.embedder.embed([expand_query(query)])[0] if chunks else None
            if use_reranker is None:
                use_reranker = self.settings.reranker != "none"
            return hybrid_search(query, chunks, bm25, vectors, qv, mode=mode or self.settings.search_mode,
                                 reranker=self.reranker, use_reranker=use_reranker,
                                 candidates=self.settings.candidates, rrf_k=self.settings.rrf_k)


class VaultManager:
    """Finds vaults on disk, creates new ones and loads each lazily."""

    def __init__(self, settings: Settings, ocr: OCREngine | None, reranker: Reranker,
                 embedder_factory=None) -> None:
        self.settings = settings
        self.ocr = ocr
        self.reranker = reranker
        self._shared_embedder: Embedder | None = None
        self._factory = embedder_factory or self._default_embedder
        self._vaults: dict[str, Vault] = {}
        self._lock = threading.Lock()

    def _default_embedder(self) -> Embedder:
        if self.settings.embedding_provider == "tfidf":
            return build_embedder(self.settings)  # TF-IDF is fitted per vault, so each needs its own
        if self._shared_embedder is None:
            self._shared_embedder = build_embedder(self.settings)
        return self._shared_embedder

    def names(self) -> list[str]:
        d = self.settings.vaults_dir
        if not d.exists():
            return []
        return sorted(p.name for p in d.iterdir() if p.is_dir() and VAULT_NAME.match(p.name))

    def get(self, name: str) -> Vault:
        check_vault_name(name)
        with self._lock:
            if name not in self._vaults:
                if name not in self.names():
                    raise KeyError(name)
                vault = Vault(name, self.settings, self._factory(), self.ocr, self.reranker)
                vault.status = vault.load_or_ingest()
                self._vaults[name] = vault
            return self._vaults[name]

    def create(self, name: str) -> Vault:
        check_vault_name(name)
        if name in self.names():
            raise VaultError(f"Vault '{name}' already exists.")
        (self.settings.vaults_dir / name).mkdir(parents=True)
        return self.get(name)

    def load_all(self) -> list[dict]:
        return [self.get(n).status for n in self.names()]

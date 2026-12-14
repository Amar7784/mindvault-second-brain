"""FastAPI app: JSON API + a small web UI."""
from __future__ import annotations

import secrets
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .brain import SecondBrain
from .config import Settings, get_settings
from .google_ai import ConfigError
from .vault import Vault, VaultError, safe_filename

STATIC_DIR = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    chat_id: str | None = Field(None, pattern=r"^[a-f0-9]{6,32}$")
    top_k: int | None = Field(None, ge=1, le=10)


class NewVault(BaseModel):
    name: str = Field(..., min_length=1, max_length=40)


class NewNote(BaseModel):
    text: str = Field(..., min_length=3, max_length=1000)


def create_app(settings: Settings | None = None, brain: SecondBrain | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.brain = brain or SecondBrain(settings)
        app.state.brain.vaults.load_all()
        yield

    app = FastAPI(title="MindVault", version="1.0.0", lifespan=lifespan,
                  description="A second brain over your documents and screenshots: separate vaults, OCR, "
                              "hybrid search, cited answers, refusals and per-vault memory.")

    def auth(request: Request) -> None:
        if settings.api_token:
            given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
            if not secrets.compare_digest(given, settings.api_token):
                raise HTTPException(401, "Missing or wrong API token.")

    def vault(name: str) -> Vault:
        try:
            return app.state.brain.vaults.get(name)
        except KeyError:
            raise HTTPException(404, f"No vault named '{name}'.") from None
        except VaultError as exc:
            raise HTTPException(400, str(exc)) from None

    api = [Depends(auth)]

    @app.get("/api/health")
    def health():
        b: SecondBrain = app.state.brain
        return {"status": "ok", "llm_provider": settings.llm_provider, "ocr_provider": settings.ocr_provider,
                "embedding_provider": settings.embedding_provider, "search_mode": settings.search_mode,
                "reranker": settings.reranker, "vaults": len(b.vaults.names()),
                "relevance_threshold": settings.threshold, "auth": bool(settings.api_token)}

    @app.get("/api/vaults", dependencies=api)
    def list_vaults():
        b: SecondBrain = app.state.brain
        out = []
        for name in b.vaults.names():
            v, mem = b.vaults.get(name), b.memory.for_vault(name)
            out.append({"name": name, "documents": len(v.files()), "chunks": len(v.chunks),
                        "notes": len(mem.notes()), "chats": len(mem.chats())})
        return out

    @app.post("/api/vaults", dependencies=api, status_code=201)
    def create_vault(body: NewVault):
        if not settings.allow_vault_create:
            raise HTTPException(403, "Creating vaults is disabled (ALLOW_VAULT_CREATE=false).")
        try:
            v = app.state.brain.vaults.create(body.name.strip())
        except VaultError as exc:
            raise HTTPException(400, str(exc)) from None
        return {"name": v.name}

    @app.get("/api/vaults/{name}/documents", dependencies=api)
    def documents(name: str):
        return vault(name).documents()

    @app.post("/api/vaults/{name}/documents", dependencies=api)
    async def upload(name: str, file: UploadFile):
        v = vault(name)
        if not settings.allow_uploads:
            raise HTTPException(403, "Uploads are disabled (ALLOW_UPLOADS=false).")
        try:
            filename = safe_filename(file.filename or "")
        except VaultError as exc:
            raise HTTPException(400, str(exc)) from None
        data = await file.read()
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
        v.docs_dir.mkdir(parents=True, exist_ok=True)
        (v.docs_dir / filename).write_bytes(data)
        try:
            stats = v.ingest()
        except ConfigError as exc:
            raise HTTPException(502, str(exc)) from None
        return {"uploaded": filename, **stats}

    @app.post("/api/vaults/{name}/ingest", dependencies=api)
    def reingest(name: str):
        return vault(name).ingest()

    @app.get("/api/vaults/{name}/files/{filename}", dependencies=api, include_in_schema=False)
    def raw_file(name: str, filename: str):
        try:
            return FileResponse(vault(name).file_path(filename))
        except (FileNotFoundError, VaultError):
            raise HTTPException(404, "File not found.") from None

    @app.post("/api/vaults/{name}/ask", dependencies=api)
    def ask(name: str, req: AskRequest):
        vault(name)
        try:
            result = app.state.brain.ask(name, req.question, req.chat_id, req.top_k)
        except Exception as exc:  # provider errors (bad key, network) -> clean 502
            raise HTTPException(502, f"Answer generation failed: {type(exc).__name__}") from exc
        return asdict(result)

    @app.get("/api/vaults/{name}/memory", dependencies=api)
    def memory(name: str):
        mem = app.state.brain.memory.for_vault(vault(name).name)
        return {"notes": mem.notes(), "chats": mem.chats()}

    @app.post("/api/vaults/{name}/memory", dependencies=api, status_code=201)
    def add_note(name: str, body: NewNote):
        return app.state.brain.memory.for_vault(vault(name).name).add_note(body.text)

    @app.delete("/api/vaults/{name}/memory/{note_id}", dependencies=api)
    def forget(name: str, note_id: str):
        if not app.state.brain.memory.for_vault(vault(name).name).delete_note(note_id):
            raise HTTPException(404, "No such note.")
        return {"deleted": note_id}

    @app.get("/api/vaults/{name}/chats/{chat_id}", dependencies=api)
    def chat(name: str, chat_id: str):
        c = app.state.brain.memory.for_vault(vault(name).name).chat(chat_id)
        if not c:
            raise HTTPException(404, "No such chat.")
        return c

    @app.delete("/api/vaults/{name}/chats/{chat_id}", dependencies=api)
    def delete_chat(name: str, chat_id: str):
        if not app.state.brain.memory.for_vault(vault(name).name).delete_chat(chat_id):
            raise HTTPException(404, "No such chat.")
        return {"deleted": chat_id}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()

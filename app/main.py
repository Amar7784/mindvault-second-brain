"""FastAPI app: JSON API + a small web UI."""
from __future__ import annotations

import io
import secrets
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .auth import check_auth, from_another_site
from .brain import SecondBrain
from .config import Settings, get_settings
from .demo import SESSION_HEADER, RateLimiter, SessionStore, Workspace, client_ip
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
    check_auth(settings)
    demo = settings.demo_mode

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.brain = brain or SecondBrain(settings)
        app.state.brain.vaults.load_all()
        app.state.sessions = None
        if demo:
            app.state.sessions = SessionStore(settings, app.state.brain, settings.demo_session_minutes * 60,
                                              settings.demo_max_sessions)
        yield
        if app.state.sessions:
            app.state.sessions.close()

    app = FastAPI(title="MindVault", version="1.0.0", lifespan=lifespan,
                  description="A second brain over your documents and screenshots: separate vaults, OCR, "
                              "hybrid search, cited answers, refusals and per-vault memory.")

    @app.middleware("http")
    async def refuse_other_sites(request: Request, call_next):
        if from_another_site(request):
            return JSONResponse({"detail": "Requests from other websites are not allowed."}, status_code=403)
        return await call_next(request)

    def auth(request: Request) -> None:
        if settings.api_token:
            given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
            if not secrets.compare_digest(given, settings.api_token):
                raise HTTPException(401, "Missing or wrong API token.")

    ask_limit = RateLimiter(settings.demo_asks_per_minute, 60)
    ask_limit_all = RateLimiter(settings.demo_asks_per_minute * 15, 60)
    upload_limit = RateLimiter(settings.demo_uploads_per_hour, 3600)
    upload_limit_all = RateLimiter(settings.demo_uploads_per_hour * 6, 3600)

    def limit_changes(request: Request) -> None:
        """Questions, notes and new vaults share one limit: the first one copies the sample vaults for the visitor."""
        if demo and not (ask_limit.allow(client_ip(request, settings)) and ask_limit_all.allow("*")):
            raise HTTPException(429, "Too many requests in a short time. Please wait a minute and try again.")

    ingest_lock = threading.Lock()  # one file is read at a time, so OCR memory stays bounded

    def workspace(request: Request, create: bool = False) -> Workspace | None:
        """In the demo: the visitor's private copy (made on their first change). Otherwise None."""
        if not demo:
            return None
        sessions: SessionStore = app.state.sessions
        sid = request.headers.get(SESSION_HEADER)
        ws = sessions.get_or_create(sid, client_ip(request, settings)) if create else sessions.get(sid)
        if create and ws is None:
            raise HTTPException(400, "The demo needs a browser session. Please reload the page.")
        return ws

    def brain_for(request: Request, create: bool = False) -> SecondBrain:
        ws = workspace(request, create)
        return ws.brain if ws else app.state.brain

    def vault(name: str, b: SecondBrain | None = None) -> Vault:
        try:
            return (b or app.state.brain).vaults.get(name)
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
                "relevance_threshold": settings.threshold, "auth": bool(settings.api_token),
                "allow_uploads": settings.allow_uploads, "max_upload_mb": settings.max_upload_mb,
                "max_pdf_pages": settings.max_pdf_pages or None,
                "demo_mode": demo,
                "demo_session_minutes": settings.demo_session_minutes if demo else None,
                "demo_max_uploads": settings.demo_max_uploads if demo else None,
                "project_url": settings.project_url, "author_name": settings.author_name,
                "author_url": settings.author_url}

    @app.get("/api/vaults", dependencies=api)
    def list_vaults(request: Request):
        b: SecondBrain = brain_for(request)
        out = []
        for name in b.vaults.names():
            v, mem = b.vaults.get(name), b.memory.for_vault(name)
            out.append({"name": name, "documents": len(v.files()), "chunks": len(v.chunks),
                        "notes": len(mem.notes()), "chats": len(mem.chats())})
        return out

    @app.post("/api/vaults", dependencies=api, status_code=201)
    def create_vault(body: NewVault, request: Request):
        if not settings.allow_vault_create:
            raise HTTPException(403, "Creating vaults is disabled (ALLOW_VAULT_CREATE=false).")
        limit_changes(request)
        ws = workspace(request, create=True)
        if ws and len(ws.new_vaults) >= settings.demo_max_new_vaults:
            raise HTTPException(409, f"The demo lets you add up to {settings.demo_max_new_vaults} vaults.")
        try:
            v = (ws.brain if ws else app.state.brain).vaults.create(body.name.strip())
        except VaultError as exc:
            raise HTTPException(400, str(exc)) from None
        if ws:
            ws.new_vaults.append(v.name)
        return {"name": v.name}

    @app.get("/api/vaults/{name}/documents", dependencies=api)
    def documents(name: str, request: Request):
        return vault(name, brain_for(request)).documents()

    def check_file(filename: str, data: bytes) -> None:
        if not data.strip():
            raise HTTPException(400, "The file is empty.")
        ext = filename.rsplit(".", 1)[-1].lower()
        if ext == "pdf":
            from pypdf import PdfReader

            try:
                pages = len(PdfReader(io.BytesIO(data)).pages)
            except Exception as exc:
                raise HTTPException(400, "Could not read that PDF.") from exc
            if settings.max_pdf_pages and pages > settings.max_pdf_pages:
                raise HTTPException(413, f"PDFs are limited to {settings.max_pdf_pages} pages.")
        elif ext in ("png", "jpg", "jpeg", "webp"):
            from PIL import Image

            try:
                with Image.open(io.BytesIO(data)) as img:
                    width, height = img.size
            except Exception as exc:
                raise HTTPException(400, "Could not read that image.") from exc
            if settings.max_image_megapixels and width * height > settings.max_image_megapixels * 1_000_000:
                raise HTTPException(413, f"Images are limited to {settings.max_image_megapixels} megapixels.")

    def ingest(v: Vault, path) -> dict:
        with ingest_lock:
            try:
                return v.ingest()
            except ConfigError as exc:
                raise HTTPException(502, str(exc)) from None
            except Exception as exc:
                if demo:  # a broken upload must not leave the vault unusable
                    path.unlink(missing_ok=True)
                    v.ingest()
                    raise HTTPException(400, "Could not read that file. Is it a readable PDF, image or text file?") from exc
                raise

    @app.post("/api/vaults/{name}/documents", dependencies=api)
    async def upload(name: str, file: UploadFile, request: Request):
        if not settings.allow_uploads:
            raise HTTPException(403, "Uploads are disabled (ALLOW_UPLOADS=false).")
        if demo and not (upload_limit.allow(client_ip(request, settings)) and upload_limit_all.allow("*")):
            raise HTTPException(429, "Upload limit reached for now. Please try again later.")
        ws = workspace(request, create=True)
        v = vault(name, ws.brain if ws else None)
        if ws and len(ws.uploads) >= settings.demo_max_uploads:
            raise HTTPException(409, f"The demo keeps up to {settings.demo_max_uploads} of your files at a time.")
        try:
            filename = safe_filename(file.filename or "")
        except VaultError as exc:
            raise HTTPException(400, str(exc)) from None
        data = await file.read(settings.max_upload_mb * 1024 * 1024 + 1)
        if len(data) > settings.max_upload_mb * 1024 * 1024:
            raise HTTPException(413, f"File is larger than {settings.max_upload_mb} MB.")
        check_file(filename, data)
        v.docs_dir.mkdir(parents=True, exist_ok=True)
        path = v.docs_dir / filename
        path.write_bytes(data)
        stats = await run_in_threadpool(ingest, v, path)
        out = {"uploaded": filename, **stats}
        if ws:
            ws.uploads.append(f"{name}/{filename}")
            out.update(private=True, expires_in_seconds=app.state.sessions.expires_in(ws))
        return out

    @app.post("/api/vaults/{name}/ingest", dependencies=api)
    def reingest(name: str):
        if demo:
            raise HTTPException(403, "Re-indexing is turned off in the public demo.")
        return vault(name).ingest()

    @app.get("/api/vaults/{name}/files/{filename}", dependencies=api, include_in_schema=False)
    def raw_file(name: str, filename: str, request: Request):
        try:
            return FileResponse(vault(name, brain_for(request)).file_path(filename))
        except (FileNotFoundError, VaultError):
            raise HTTPException(404, "File not found.") from None

    @app.post("/api/vaults/{name}/ask", dependencies=api)
    def ask(name: str, req: AskRequest, request: Request):
        limit_changes(request)
        b = brain_for(request, create=demo)
        vault(name, b)
        try:
            result = b.ask(name, req.question, req.chat_id, req.top_k)
        except Exception as exc:  # provider errors (bad key, network) -> clean 502
            raise HTTPException(502, f"Answer generation failed: {type(exc).__name__}") from exc
        return asdict(result)

    @app.get("/api/vaults/{name}/memory", dependencies=api)
    def memory(name: str, request: Request):
        b = brain_for(request)
        mem = b.memory.for_vault(vault(name, b).name)
        return {"notes": mem.notes(), "chats": mem.chats()}

    @app.post("/api/vaults/{name}/memory", dependencies=api, status_code=201)
    def add_note(name: str, body: NewNote, request: Request):
        limit_changes(request)
        b = brain_for(request, create=demo)
        return b.memory.for_vault(vault(name, b).name).add_note(body.text)

    @app.delete("/api/vaults/{name}/memory/{note_id}", dependencies=api)
    def forget(name: str, note_id: str, request: Request):
        limit_changes(request)
        b = brain_for(request, create=demo)
        if not b.memory.for_vault(vault(name, b).name).delete_note(note_id):
            raise HTTPException(404, "No such note.")
        return {"deleted": note_id}

    @app.get("/api/vaults/{name}/chats/{chat_id}", dependencies=api)
    def chat(name: str, chat_id: str, request: Request):
        b = brain_for(request)
        c = b.memory.for_vault(vault(name, b).name).chat(chat_id)
        if not c:
            raise HTTPException(404, "No such chat.")
        return c

    @app.delete("/api/vaults/{name}/chats/{chat_id}", dependencies=api)
    def delete_chat(name: str, chat_id: str, request: Request):
        limit_changes(request)
        b = brain_for(request, create=demo)
        if not b.memory.for_vault(vault(name, b).name).delete_chat(chat_id):
            raise HTTPException(404, "No such chat.")
        return {"deleted": chat_id}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()

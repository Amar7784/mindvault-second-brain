"""Public demo mode: private per-visitor copies, limits, and a shared sample set that never changes."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.brain import SecondBrain
from app.demo import SESSION_HEADER, RateLimiter
from app.main import create_app
from tests.conftest import make_settings

A = {SESSION_HEADER: "a" * 32}
B = {SESSION_HEADER: "b" * 32}


@pytest.fixture
def demo(data_dir):
    settings = make_settings(data_dir, demo_mode=True, max_upload_mb=1, max_pdf_pages=2,
                             max_image_megapixels=1, demo_max_uploads=2, demo_max_new_vaults=1,
                             ocr_max_side=1024, ocr_threads=1, ocr_rec_batch=1,
                             project_url="https://github.com/example/mindvault", author_name="Test Author")
    brain = SecondBrain(settings)
    with TestClient(create_app(settings, brain)) as c:
        yield c


def png(size=(400, 120), text="Locker code is 4471"):
    from PIL import ImageDraw, ImageFont
    img = Image.new("RGB", size, "white")
    ImageDraw.Draw(img).text((10, 40), text, fill="black", font=ImageFont.load_default(size=28))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_health_reports_demo(demo):
    h = demo.get("/api/health").json()
    assert h["demo_mode"] and h["demo_session_minutes"] == 60 and h["max_pdf_pages"] == 2
    assert h["project_url"] == "https://github.com/example/mindvault" and h["author_name"] == "Test Author"


def test_notes_and_chats_are_private(demo):
    r = demo.post("/api/vaults/travel/ask", json={"question": "Remember that Sam is allergic to peanuts"}, headers=A)
    assert r.json()["remembered"]
    assert len(demo.get("/api/vaults/travel/memory", headers=A).json()["notes"]) == 1
    for other in (B, {}):
        mem = demo.get("/api/vaults/travel/memory", headers=other).json()
        assert mem["notes"] == [] and mem["chats"] == []


def test_upload_is_private_and_answers(demo):
    r = demo.post("/api/vaults/travel/documents", headers=A, files={"file": ("locker.png", png(), "image/png")})
    assert r.status_code == 200, r.text
    assert r.json()["private"] and r.json()["expires_in_seconds"] > 3000
    names = {d["name"] for d in demo.get("/api/vaults/travel/documents", headers=A).json()}
    assert "locker.png" in names
    assert "locker.png" not in {d["name"] for d in demo.get("/api/vaults/travel/documents", headers=B).json()}
    assert "locker.png" not in {d["name"] for d in demo.get("/api/vaults/travel/documents").json()}
    assert demo.get("/api/vaults/travel/files/locker.png", headers=B).status_code == 404
    ans = demo.post("/api/vaults/travel/ask", headers=A, json={"question": "What is the locker code?"}).json()
    assert "4471" in ans["answer"]


def test_new_vaults_are_private_and_capped(demo):
    assert demo.post("/api/vaults", headers=A, json={"name": "mine"}).status_code == 201
    assert demo.post("/api/vaults", headers=A, json={"name": "mine-two"}).status_code == 409
    assert "mine" in {v["name"] for v in demo.get("/api/vaults", headers=A).json()}
    assert "mine" not in {v["name"] for v in demo.get("/api/vaults", headers=B).json()}


def test_limits(demo):
    big = b"x" * (1024 * 1024 + 10)
    assert demo.post("/api/vaults/travel/documents", headers=A, files={"file": ("a.txt", big)}).status_code == 413
    huge = png(size=(1500, 1000))
    assert demo.post("/api/vaults/travel/documents", headers=A, files={"file": ("h.png", huge)}).status_code == 413
    from pypdf import PdfWriter
    w = PdfWriter()
    for _ in range(3):
        w.add_blank_page(200, 200)
    buf = io.BytesIO()
    w.write(buf)
    assert demo.post("/api/vaults/travel/documents", headers=A,
                     files={"file": ("long.pdf", buf.getvalue())}).status_code == 413
    for i in range(2):
        assert demo.post("/api/vaults/travel/documents", headers=A,
                         files={"file": (f"n{i}.md", b"# Note\nThe gate code is 1234.")}).status_code == 200
    assert demo.post("/api/vaults/travel/documents", headers=A,
                     files={"file": ("n3.md", b"# Note\nMore text here.")}).status_code == 409
    assert demo.post("/api/vaults/travel/ingest", headers=A).status_code == 403


def test_changes_need_a_session(demo):
    assert demo.post("/api/vaults/travel/ask", json={"question": "Where is the hotel?"}).status_code == 400
    assert demo.post("/api/vaults/travel/ask", headers={SESSION_HEADER: "short"},
                     json={"question": "Where is the hotel?"}).status_code == 400


def test_bad_upload_does_not_break_the_vault(demo):
    r = demo.post("/api/vaults/travel/documents", headers=A, files={"file": ("broken.pdf", b"%PDF-1.4 nonsense")})
    assert r.status_code == 400
    ans = demo.post("/api/vaults/travel/ask", headers=A, json={"question": "What time does my flight leave?"}).json()
    assert not ans["refused"]


def test_rate_limiter_window():
    rl = RateLimiter(2, 60)
    assert rl.allow("ip", 0) and rl.allow("ip", 1) and not rl.allow("ip", 2) and rl.allow("ip", 61)

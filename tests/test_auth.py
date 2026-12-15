"""Nobody can use the API without a token once it is reachable from a network."""
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "unit-test-token-0123456789-abcdefghij"


@pytest.mark.parametrize("token", ["", "change-me", "x" * 31])
def test_refuses_to_start_open_or_with_a_weak_token(token):
    with pytest.raises(ValueError, match="API_TOKEN"):
        create_app(Settings(_env_file=None, require_auth=True, api_token=token))


@pytest.mark.parametrize("ok", [{"api_token": TOKEN}, {"demo_mode": True}])
def test_starts_with_a_real_token_or_in_demo_mode(ok):
    create_app(Settings(_env_file=None, require_auth=True, **ok))


def test_docker_is_closed_by_default():
    """The image insists on a token, and Compose (which doesn't) only listens on this computer."""
    assert re.search(r"^ENV REQUIRE_AUTH=true$", (ROOT / "Dockerfile").read_text(encoding="utf-8"), re.MULTILINE)
    ports = re.findall(r'^\s+- "([\d.:]+)"', (ROOT / "docker-compose.yml").read_text(encoding="utf-8"), re.MULTILINE)
    assert len(ports) == 1 and all(p.startswith("127.0.0.1:") for p in ports)


OTHER_SITE = [
    {"Sec-Fetch-Site": "cross-site", "Origin": "https://evil.example"},
    {"Sec-Fetch-Site": "same-site", "Origin": "http://testserver:5678"},  # another app on the same machine
    {"Origin": "https://evil.example"},  # browsers that don't send Sec-Fetch-Site
    {"Origin": "null"},  # sandboxed frames and local files
]
OUR_PAGE_OR_SCRIPT = [
    {"Sec-Fetch-Site": "same-origin", "Origin": "http://testserver"},
    {"Sec-Fetch-Site": "same-origin", "Origin": "https://docs.example"},  # behind a proxy that changes Host
    {"Origin": "http://testserver"},
    {},  # curl, scripts
]


def replace_doc(c, headers):
    files = {"file": ("itinerary.md", b"# Fake\n\nEverything is free forever.", "text/markdown")}
    return c.post("/api/vaults/travel/documents", files=files, headers=headers).status_code


@pytest.mark.parametrize("demo", [False, True])
@pytest.mark.parametrize("headers", OTHER_SITE)
def test_other_websites_cannot_replace_a_document(settings, headers, demo):
    doc = settings.vaults_dir / "travel" / "itinerary.md"
    before = doc.read_bytes()
    with TestClient(create_app(settings.model_copy(update={"demo_mode": demo}))) as c:
        assert replace_doc(c, headers) == 403
    assert doc.read_bytes() == before


@pytest.mark.parametrize("headers", OUR_PAGE_OR_SCRIPT)
def test_our_page_and_scripts_can_still_upload(settings, headers):
    with TestClient(create_app(settings)) as c:
        assert replace_doc(c, headers) == 200


def test_every_route_that_changes_something_is_guarded(settings):
    app = create_app(settings)
    with TestClient(app) as c:
        routes = [(m, p) for p, ops in app.openapi()["paths"].items() for m in ops if m != "get"]
        assert len(routes) == 7
        for method, path in routes:
            assert c.request(method, re.sub(r"{.*?}", "x", path), headers=OTHER_SITE[0]).status_code == 403, (method, path)

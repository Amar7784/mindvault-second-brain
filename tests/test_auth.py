"""Nobody can use the API without a token once it is reachable from a network."""
import re
from pathlib import Path

import pytest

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

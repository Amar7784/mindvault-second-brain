"""Startup check: refuse to serve the API to a network without a login (REQUIRE_AUTH, API_TOKEN)."""
from __future__ import annotations

from .config import Settings

MIN_TOKEN_LENGTH = 32


def check_auth(settings: Settings) -> None:
    """Raise ValueError if REQUIRE_AUTH is on (the Docker image sets it) and the API would be open or easy to guess."""
    if not settings.require_auth or settings.demo_mode:
        return
    if len(settings.api_token or "") < MIN_TOKEN_LENGTH:
        raise ValueError(
            f"API_TOKEN must be a random value of at least {MIN_TOKEN_LENGTH} characters, because REQUIRE_AUTH is on. "
            'Generate one with: python3 -c "import secrets; print(secrets.token_urlsafe(32))". Or set DEMO_MODE=true for a public demo, or REQUIRE_AUTH=false if only you can reach the port.'
        )

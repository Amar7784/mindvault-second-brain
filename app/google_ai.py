"""One place to build the Google Gen AI client, for the Gemini API or Vertex AI.

Gemini API:  GEMINI_API_KEY=...
Vertex AI:   GOOGLE_GENAI_USE_VERTEXAI=true, GOOGLE_CLOUD_PROJECT=..., GOOGLE_CLOUD_LOCATION=...
             (credentials come from Application Default Credentials, e.g. the Cloud Run service account)
"""
from __future__ import annotations


class ConfigError(RuntimeError):
    pass


def gemini_client(settings):
    from google import genai

    if settings.google_genai_use_vertexai:
        if not settings.google_cloud_project:
            raise ConfigError("Vertex AI needs GOOGLE_CLOUD_PROJECT.")
        return genai.Client(vertexai=True, project=settings.google_cloud_project,
                            location=settings.google_cloud_location)
    if not settings.gemini_api_key:
        raise ConfigError("The Gemini API needs GEMINI_API_KEY (or set GOOGLE_GENAI_USE_VERTEXAI=true).")
    return genai.Client(api_key=settings.gemini_api_key)

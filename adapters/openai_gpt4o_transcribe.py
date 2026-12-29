"""OpenAI gpt-4o-transcribe commercial API adapter."""

from __future__ import annotations

import os
import requests

from adapters.base import ASRAdapter, MissingEnvVarError, ModelMeta

ENDPOINT = "https://api.openai.com/v1/audio/transcriptions"


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="openai_gpt4o_transcribe",
        display_name="OpenAI gpt-4o-transcribe",
        family="openai",
        kind="commercial_stub",
        repo_or_endpoint=ENDPOINT,
        version="gpt-4o-transcribe",
        params="API",
        license="Commercial API",
        commercial_ok=True,
        notes="POST /v1/audio/transcriptions with model=gpt-4o-transcribe, language=ka.",
        docs_url="https://platform.openai.com/docs/guides/speech-to-text",
        required_env_vars=["OPENAI_API_KEY"],
    )

    def __init__(self) -> None:
        self._api_key = ""

    def load(self) -> None:
        missing = self.check_env()
        if missing:
            raise MissingEnvVarError(f"Missing required env vars: {', '.join(missing)}")
        self._api_key = os.environ["OPENAI_API_KEY"]

    def transcribe(self, wav_path: str) -> str:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        with open(wav_path, "rb") as f:
            resp = requests.post(
                ENDPOINT,
                headers=headers,
                files={"file": (os.path.basename(wav_path), f, "audio/wav")},
                data={"model": "gpt-4o-transcribe", "language": "ka"},
                timeout=120,
            )
        resp.raise_for_status()
        return (resp.json().get("text") or "").strip()

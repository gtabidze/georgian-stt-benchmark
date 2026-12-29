"""ElevenLabs Scribe (scribe_v3 with fallback to scribe_v2) commercial API adapter."""

from __future__ import annotations

import os
import requests

from adapters.base import ASRAdapter, MissingEnvVarError, ModelMeta

ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="elevenlabs_scribe",
        display_name="ElevenLabs Scribe (scribe_v3 / fallback scribe_v2)",
        family="elevenlabs",
        kind="commercial_stub",
        repo_or_endpoint=ENDPOINT,
        version="scribe_v3 (fallback: scribe_v2)",
        params="API",
        license="Commercial API",
        commercial_ok=True,
        notes="POST /v1/speech-to-text with xi-api-key, model_id=scribe_v3 (fallback scribe_v2), language_code=ka.",
        docs_url="https://elevenlabs.io/docs/api-reference/speech-to-text/convert",
        required_env_vars=["ELEVENLABS_API_KEY"],
    )

    def __init__(self) -> None:
        self._api_key = ""
        self._model_id = "scribe_v3"

    def load(self) -> None:
        missing = self.check_env()
        if missing:
            raise MissingEnvVarError(f"Missing required env vars: {', '.join(missing)}")
        self._api_key = os.environ["ELEVENLABS_API_KEY"]

    def transcribe(self, wav_path: str) -> str:
        headers = {"xi-api-key": self._api_key}
        for model_id in (self._model_id, "scribe_v2"):
            with open(wav_path, "rb") as f:
                resp = requests.post(
                    ENDPOINT,
                    headers=headers,
                    files={"file": (os.path.basename(wav_path), f, "audio/wav")},
                    data={"model_id": model_id, "language_code": "ka"},
                    timeout=120,
                )
            if resp.status_code == 200:
                self._model_id = model_id
                self.meta.version = model_id
                return (resp.json().get("text") or "").strip()
            if model_id == "scribe_v3" and resp.status_code in (400, 404, 422):
                continue
            resp.raise_for_status()
        raise RuntimeError("ElevenLabs transcription failed for both scribe_v3 and scribe_v2")

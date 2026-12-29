"""ElevenLabs Scribe (scribe_v2) commercial API adapter with hard 7h cumulative spend cap."""

from __future__ import annotations

import os
import requests
import soundfile as sf

from adapters.base import ASRAdapter, MissingEnvVarError, ModelMeta
from adapters.elevenlabs_ledger import reserve_and_record

ENDPOINT = "https://api.elevenlabs.io/v1/speech-to-text"
MODEL_ID = "scribe_v2"


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="elevenlabs_scribe_v2",
        display_name="ElevenLabs Scribe v2 (scribe_v2)",
        family="elevenlabs",
        kind="commercial_api",
        repo_or_endpoint=ENDPOINT,
        version=MODEL_ID,
        params="API",
        license="Commercial API",
        commercial_ok=True,
        notes="POST /v1/speech-to-text with model_id=scribe_v2, language_code=ka. Hard 7h cumulative cap.",
        docs_url="https://elevenlabs.io/docs/api-reference/speech-to-text/convert",
        required_env_vars=["ELEVENLABS_API_KEY"],
    )

    def __init__(self) -> None:
        self._api_key = ""
        self._session = None

    def load(self) -> None:
        missing = self.check_env()
        if missing:
            raise MissingEnvVarError(f"Missing required env vars: {', '.join(missing)}")
        self._api_key = os.environ["ELEVENLABS_API_KEY"]
        self._session = requests.Session()
        self._session.headers.update({"xi-api-key": self._api_key})

    def transcribe(self, wav_path: str) -> str:
        dur = float(sf.info(wav_path).duration)
        reserve_and_record(self.meta.id, dur)
        with open(wav_path, "rb") as f:
            resp = self._session.post(
                ENDPOINT,
                files={"file": (os.path.basename(wav_path), f, "audio/wav")},
                data={"model_id": MODEL_ID, "language_code": "ka"},
                timeout=120,
            )
        if resp.status_code != 200:
            raise RuntimeError(f"ElevenLabs HTTP {resp.status_code}: {resp.text[:300]}")
        return (resp.json().get("text") or "").strip()

    def close(self) -> None:
        if self._session is not None:
            self._session.close()
            self._session = None

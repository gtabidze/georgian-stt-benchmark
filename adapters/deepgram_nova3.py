"""Deepgram Nova-3 commercial API adapter (Georgian: ka / ka-GE verified on live docs)."""

from __future__ import annotations

import os
import requests

from adapters.base import ASRAdapter, MissingEnvVarError, ModelMeta

ENDPOINT = "https://api.deepgram.com/v1/listen"


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="deepgram_nova3",
        display_name="Deepgram Nova-3 (ka)",
        family="deepgram",
        kind="commercial_stub",
        repo_or_endpoint=ENDPOINT,
        version="nova-3",
        params="API",
        license="Commercial API",
        commercial_ok=True,
        notes="Georgian (ka, ka-GE) confirmed in Nova-3 monolingual language table on live Deepgram docs.",
        docs_url="https://developers.deepgram.com/docs/models-languages-overview",
        required_env_vars=["DEEPGRAM_API_KEY"],
    )

    def __init__(self) -> None:
        self._api_key = ""

    def load(self) -> None:
        missing = self.check_env()
        if missing:
            raise MissingEnvVarError(f"Missing required env vars: {', '.join(missing)}")
        self._api_key = os.environ["DEEPGRAM_API_KEY"]

    def transcribe(self, wav_path: str) -> str:
        headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": "audio/wav",
        }
        with open(wav_path, "rb") as f:
            resp = requests.post(
                ENDPOINT,
                headers=headers,
                params={"model": "nova-3", "language": "ka"},
                data=f.read(),
                timeout=120,
            )
        resp.raise_for_status()
        data = resp.json()
        return (
            data.get("results", {})
            .get("channels", [{}])[0]
            .get("alternatives", [{}])[0]
            .get("transcript", "")
            .strip()
        )

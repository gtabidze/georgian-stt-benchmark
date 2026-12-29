"""Google Cloud Speech-to-Text v2 (Chirp) commercial API adapter (ka-GE)."""

from __future__ import annotations

import os
from adapters.base import ASRAdapter, MissingEnvVarError, ModelMeta


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="google_chirp",
        display_name="Google Cloud Speech-to-Text v2 (Chirp, ka-GE)",
        family="google-cloud-stt",
        kind="commercial_stub",
        repo_or_endpoint="https://speech.googleapis.com/v2",
        version="chirp_2",
        params="API",
        license="Commercial API",
        commercial_ok=True,
        notes="Requires GOOGLE_APPLICATION_CREDENTIALS (+ optional GOOGLE_CLOUD_PROJECT). Language ka-GE.",
        docs_url="https://cloud.google.com/speech-to-text/v2/docs/speech-to-text-supported-languages",
        required_env_vars=["GOOGLE_APPLICATION_CREDENTIALS"],
    )

    def load(self) -> None:
        missing = self.check_env()
        if missing:
            raise MissingEnvVarError(f"Missing required env vars: {', '.join(missing)}")

    def transcribe(self, wav_path: str) -> str:
        from google.cloud.speech_v2 import SpeechClient
        from google.cloud.speech_v2.types import cloud_speech

        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
        if not project:
            raise MissingEnvVarError("Set GOOGLE_CLOUD_PROJECT alongside GOOGLE_APPLICATION_CREDENTIALS")
        client = SpeechClient(client_options={"api_endpoint": f"{location}-speech.googleapis.com"})
        with open(wav_path, "rb") as f:
            content = f.read()
        config = cloud_speech.RecognitionConfig(
            auto_decoding_config=cloud_speech.AutoDetectDecodingConfig(),
            language_codes=["ka-GE"],
            model="chirp_2",
        )
        req = cloud_speech.RecognizeRequest(
            recognizer=f"projects/{project}/locations/{location}/recognizers/_",
            config=config,
            content=content,
        )
        resp = client.recognize(request=req)
        return " ".join(
            r.alternatives[0].transcript for r in resp.results if r.alternatives
        ).strip()

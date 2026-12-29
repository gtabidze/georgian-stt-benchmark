"""Azure AI Speech (ka-GE) commercial API adapter."""

from __future__ import annotations

import os
import requests

from adapters.base import ASRAdapter, MissingEnvVarError, ModelMeta


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="azure_speech",
        display_name="Azure AI Speech (ka-GE)",
        family="azure-speech",
        kind="commercial_stub",
        repo_or_endpoint="https://<region>.stt.speech.microsoft.com/speech/recognition/conversation/cognitiveservices/v1",
        version="azure-stt-v1",
        params="API",
        license="Commercial API",
        commercial_ok=True,
        notes="REST short-audio endpoint with language=ka-GE.",
        docs_url="https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=stt",
        required_env_vars=["AZURE_SPEECH_KEY", "AZURE_SPEECH_REGION"],
    )

    def __init__(self) -> None:
        self._key = ""
        self._region = ""

    def load(self) -> None:
        missing = self.check_env()
        if missing:
            raise MissingEnvVarError(f"Missing required env vars: {', '.join(missing)}")
        self._key = os.environ["AZURE_SPEECH_KEY"]
        self._region = os.environ["AZURE_SPEECH_REGION"]

    def transcribe(self, wav_path: str) -> str:
        url = (
            f"https://{self._region}.stt.speech.microsoft.com/"
            "speech/recognition/conversation/cognitiveservices/v1?language=ka-GE"
        )
        headers = {
            "Ocp-Apim-Subscription-Key": self._key,
            "Content-Type": "audio/wav; codecs=audio/pcm; samplerate=16000",
        }
        with open(wav_path, "rb") as f:
            resp = requests.post(url, headers=headers, data=f.read(), timeout=120)
        resp.raise_for_status()
        return (resp.json().get("DisplayText") or "").strip()

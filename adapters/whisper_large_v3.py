"""OpenAI Whisper large-v3 via faster-whisper (CTranslate2 INT8 on CPU)."""

from __future__ import annotations

import os
import soundfile as sf
from faster_whisper import WhisperModel

from adapters.base import ASRAdapter, ModelMeta


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="whisper_large_v3",
        display_name="OpenAI Whisper large-v3 (faster-whisper int8)",
        family="whisper",
        kind="open",
        repo_or_endpoint="openai/whisper-large-v3 (faster-whisper: large-v3)",
        version="large-v3 (CTranslate2 int8)",
        params="1.55B",
        license="Apache-2.0",
        commercial_ok=True,
        notes="faster-whisper CPU int8, language='ka', beam_size=5, vad_filter=False.",
        docs_url="https://huggingface.co/openai/whisper-large-v3",
    )

    def __init__(self) -> None:
        self._model = None

    def load(self) -> None:
        self._model = WhisperModel(
            "large-v3",
            device="cpu",
            compute_type="int8",
            cpu_threads=min(os.cpu_count() or 4, 8),
        )

    def transcribe(self, wav_path: str) -> str:
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if sr != 16000:
            raise ValueError(f"Expected 16kHz audio, got {sr}")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        segments, _ = self._model.transcribe(
            audio,
            language="ka",
            beam_size=5,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

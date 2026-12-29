"""GigaAM Multilingual v2 (ai-sage/GigaAM-Multilingual-v2, rnnt revision), CPU, full-context, language=ka."""

from __future__ import annotations

import os

import soundfile as sf
import torch
from transformers import AutoModel

from adapters.base import ASRAdapter, ModelMeta

REPO_ID = "ai-sage/GigaAM-Multilingual-v2"
REV = "c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"  # rnnt branch head
HEAD = "raw"  # unformatted head: no punctuation/ITN, closest to FLEURS raw references


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="gigaam_multilingual_v2",
        display_name="GigaAM Multilingual v2 (776M, RNN-T)",
        family="gigaam",
        kind="open",
        repo_or_endpoint=REPO_ID,
        version=REV,
        params="776M",
        license="MIT",
        commercial_ok=True,
        notes=(
            "CPU fp32, full-context transcribe, language='ka', raw (unformatted) RNN-T head. "
            "Clips over 30 s use transcribe_longform (VAD). "
            "Telegram TinyASR benchmark page reports 6.16 WER on 400 FLEURS Georgian clips (vendor-run, unreproduced)."
        ),
        docs_url="https://huggingface.co/ai-sage/GigaAM-Multilingual-v2",
    )

    def __init__(self) -> None:
        self._model = None

    def load(self) -> None:
        torch.set_num_threads(min(os.cpu_count() or 4, 8))
        self._model = AutoModel.from_pretrained(
            REPO_ID, revision=REV, trust_remote_code=True,
        ).eval()
        self._model.to("cpu")

    def transcribe(self, wav_path: str) -> str:
        dur = float(sf.info(wav_path).duration)
        with torch.no_grad():
            if dur > 30.0:
                res = self._model.transcribe_longform(wav_path, language="ka")
                # Dual-head models return {head: LongformTranscriptionResult}.
                text = res[HEAD].text if isinstance(res, dict) else res.text
            else:
                res = self._model.transcribe(wav_path, language="ka")
                text = res[HEAD].text
        return (text or "").strip()

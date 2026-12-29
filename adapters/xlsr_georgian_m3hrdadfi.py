"""m3hrdadfi/wav2vec2-large-xlsr-georgian (Apache-2.0, Common Voice trained)."""

from __future__ import annotations

import os
import soundfile as sf
import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

from adapters.base import ASRAdapter, ModelMeta

REPO_ID = "m3hrdadfi/wav2vec2-large-xlsr-georgian"


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="xlsr_georgian_m3hrdadfi",
        display_name="Wav2Vec2-Large-XLSR-53 Georgian (m3hrdadfi)",
        family="wav2vec2-xlsr",
        kind="open",
        repo_or_endpoint=REPO_ID,
        version="main",
        params="315M",
        license="Apache-2.0",
        commercial_ok=True,
        notes="Fine-tuned on Common Voice ka (zero FLEURS train overlap).",
        docs_url="https://huggingface.co/m3hrdadfi/wav2vec2-large-xlsr-georgian",
    )

    def __init__(self) -> None:
        self._processor = None
        self._model = None

    def load(self) -> None:
        torch.set_num_threads(min(os.cpu_count() or 4, 8))
        self._processor = Wav2Vec2Processor.from_pretrained(REPO_ID)
        self._model = Wav2Vec2ForCTC.from_pretrained(REPO_ID)
        self._model.eval()
        from huggingface_hub import HfApi
        self.meta.version = HfApi().model_info(REPO_ID).sha or "main"

    def transcribe(self, wav_path: str) -> str:
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        inputs = self._processor(audio, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = self._model(**inputs).logits
        pred_ids = torch.argmax(logits, dim=-1)
        return self._processor.batch_decode(pred_ids)[0].strip()

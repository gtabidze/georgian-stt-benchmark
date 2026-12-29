"""Meta Omnilingual ASR CTC 300M v2 (HF port bezzam/omniasr-ctc-300m-v2)."""

from __future__ import annotations

import os
import soundfile as sf
import torch
from transformers import AutoModelForCTC, AutoProcessor

from adapters.base import ASRAdapter, ModelMeta

REPO_ID = "bezzam/omniasr-ctc-300m-v2"


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="omniasr_ctc_300m",
        display_name="Meta Omnilingual ASR CTC 300M v2",
        family="omnilingual-asr",
        kind="open",
        repo_or_endpoint=REPO_ID,
        version="da69ad8324841eeb56612525acbc385d927614f4",
        params="300M",
        license="Apache-2.0",
        commercial_ok=True,
        notes="Smallest Meta Omnilingual ASR CTC variant supporting kat (1600+ langs, Apache-2.0).",
        docs_url="https://huggingface.co/bezzam/omniasr-ctc-300m-v2",
    )

    def __init__(self) -> None:
        self._processor = None
        self._model = None

    def load(self) -> None:
        torch.set_num_threads(min(os.cpu_count() or 4, 8))
        self._processor = AutoProcessor.from_pretrained(REPO_ID, trust_remote_code=True)
        self._model = AutoModelForCTC.from_pretrained(REPO_ID, trust_remote_code=True)
        self._model.eval()
        from huggingface_hub import HfApi
        self.meta.version = HfApi().model_info(REPO_ID).sha or self.meta.version

    def transcribe(self, wav_path: str) -> str:
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        inputs = self._processor(audio, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = self._model(**inputs).logits
        pred_ids = torch.argmax(logits, dim=-1)
        return self._processor.batch_decode(pred_ids, skip_special_tokens=True)[0].strip()

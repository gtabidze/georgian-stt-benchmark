"""Meta MMS-1b-all with Georgian (kat) language adapter."""

from __future__ import annotations

import os
import soundfile as sf
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

from adapters.base import ASRAdapter, ModelMeta

REPO_ID = "facebook/mms-1b-all"
REV = "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="mms_1b_all",
        display_name="Meta MMS-1b-all (kat adapter)",
        family="mms",
        kind="open",
        repo_or_endpoint=REPO_ID,
        version=REV,
        params="1B",
        license="CC-BY-NC-4.0",
        commercial_ok=False,
        notes="Non-commercial (CC-BY-NC-4.0). Uses kat CTC adapter.",
        docs_url="https://huggingface.co/facebook/mms-1b-all",
    )

    def __init__(self) -> None:
        self._processor = None
        self._model = None

    def load(self) -> None:
        torch.set_num_threads(min(os.cpu_count() or 4, 8))
        self._processor = AutoProcessor.from_pretrained(REPO_ID, revision=REV)
        self._model = Wav2Vec2ForCTC.from_pretrained(REPO_ID, revision=REV)
        self._processor.tokenizer.set_target_lang("kat")
        self._model.load_adapter("kat")
        self._model.eval()

    def transcribe(self, wav_path: str) -> str:
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        inputs = self._processor(audio, sampling_rate=sr, return_tensors="pt")
        with torch.no_grad():
            logits = self._model(**inputs).logits
        pred_ids = torch.argmax(logits, dim=-1)
        return self._processor.batch_decode(pred_ids)[0].strip()

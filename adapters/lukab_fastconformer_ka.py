"""lukab/ka-fastconformer Georgian fine-tune (transducer branch via sherpa-onnx fp32 export)."""

from __future__ import annotations

import os
import soundfile as sf
import sherpa_onnx
from huggingface_hub import snapshot_download

from adapters.base import ASRAdapter, ModelMeta

ONNX_REPO = "Sporer/sherpa-onnx-stt_ka_fastconformer_hybrid_large_pc_lukab"
ONNX_REV = "3e2e361ecf4dfa212d9dd49003ebe3e9ce0c3557"


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="lukab_fastconformer_ka",
        display_name="lukab/ka-fastconformer (115M)",
        family="fastconformer",
        kind="open",
        repo_or_endpoint="lukab/ka-fastconformer",
        version="d2fecea799013991d77b8cbefe9140f6a8807f52 (onnx: 3e2e361e)",
        params="115M",
        license="CC-BY-4.0",
        commercial_ok=True,
        notes="fp32 ONNX transducer export via sherpa-onnx. Fine-tuned on 501h Georgian incl. FLEURS train.",
        docs_url="https://huggingface.co/lukab/ka-fastconformer",
    )

    def __init__(self) -> None:
        self._recognizer = None

    def load(self) -> None:
        local_dir = snapshot_download(repo_id=ONNX_REPO, revision=ONNX_REV)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=os.path.join(local_dir, "encoder.onnx"),
            decoder=os.path.join(local_dir, "decoder.onnx"),
            joiner=os.path.join(local_dir, "joiner.onnx"),
            tokens=os.path.join(local_dir, "tokens.txt"),
            num_threads=min(os.cpu_count() or 4, 8),
            model_type="nemo_transducer",
            decoding_method="greedy_search",
        )

    def transcribe(self, wav_path: str) -> str:
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sr, audio)
        self._recognizer.decode_stream(stream)
        return (stream.result.text or "").strip()

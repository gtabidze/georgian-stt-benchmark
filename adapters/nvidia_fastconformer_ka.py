"""NVIDIA FastConformer Hybrid Large Georgian (transducer branch via sherpa-onnx fp32 export)."""

from __future__ import annotations

import os
import soundfile as sf
import sherpa_onnx
from huggingface_hub import snapshot_download

from adapters.base import ASRAdapter, ModelMeta

ONNX_REPO = "LukeJacob2023/sherpa-onnx-stt_ka_fastconformer_hybrid_large_pc"
ONNX_REV = "00084a83348b0502af895bdd35dd9b6863de0b0f"


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="nvidia_fastconformer_ka",
        display_name="NVIDIA FastConformer Hybrid Large (ka)",
        family="fastconformer",
        kind="open",
        repo_or_endpoint="nvidia/stt_ka_fastconformer_hybrid_large_pc",
        version="bdfd7871e0574001e650e741d6201d40205db6bb (onnx: 00084a83)",
        params="115M",
        license="CC-BY-4.0",
        commercial_ok=True,
        notes="fp32 ONNX transducer export via sherpa-onnx. Base model trained on Common Voice + FLEURS train.",
        docs_url="https://huggingface.co/nvidia/stt_ka_fastconformer_hybrid_large_pc",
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

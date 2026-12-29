"""Telegram TinyASR Georgian (ka-hy) INT4 Zipformer/Zapformer adapter via libtinyasr.so."""

from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from adapters.base import ASRAdapter, ModelMeta

ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = ROOT / "bin" / "libtinyasr.so"
ASR_MODEL_PATH = ROOT / "tools" / "tinyasr_models" / "ka-hy.tzf"
VAD_MODEL_PATH = ROOT / "tools" / "tinyasr_models" / "silero_vad.onnx"


class Adapter(ASRAdapter):
    meta = ModelMeta(
        id="tinyasr_ka",
        display_name="Telegram TinyASR (ka-hy INT4)",
        family="tinyasr",
        kind="open",
        repo_or_endpoint="TelegramMessenger/TinyASR (models/ka-hy.tzf.gz)",
        version="fd84d0d9d53869464859e521b7e783ddae89f056",
        params="~32 MiB INT4 (~40 MB unpacked)",
        license="GPL-3.0",
        commercial_ok=False,
        notes="GPL-3.0 (benchmarking OK; copyleft if bundled). Full-context file mode, beam=4, lang=ka.",
        docs_url="https://huggingface.co/TelegramMessenger/TinyASR",
    )

    def __init__(self) -> None:
        self._lib = None
        self._models = None

    def load(self) -> None:
        lib = ctypes.CDLL(str(LIB_PATH))
        lib.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_set_threads.restype = None
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_free.restype = None

        lib.tinyasr_file_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_file_new.restype = ctypes.c_void_p
        lib.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
        lib.tinyasr_file_push.restype = None
        lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_finish.restype = None
        lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_next.restype = ctypes.c_char_p
        lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.tinyasr_file_free.restype = None

        err = ctypes.create_string_buffer(512)
        m = lib.tinyasr_load_file(
            str(ASR_MODEL_PATH).encode("utf-8"),
            str(VAD_MODEL_PATH).encode("utf-8"),
            err,
            len(err),
        )
        if not m:
            raise RuntimeError(f"tinyasr_load_file failed: {err.value.decode('utf-8', 'replace')}")
        lib.tinyasr_set_threads(m, min(os.cpu_count() or 4, 8))
        self._lib = lib
        self._models = m

    def transcribe(self, wav_path: str) -> str:
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if sr != 16000:
            raise ValueError(f"Expected 16kHz audio, got {sr}")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        audio = np.ascontiguousarray(audio, dtype=np.float32)

        err = ctypes.create_string_buffer(512)
        f = self._lib.tinyasr_file_new(self._models, b"ka", 0, err, len(err))
        if not f:
            raise RuntimeError(f"tinyasr_file_new failed: {err.value.decode('utf-8', 'replace')}")

        words: list[str] = []
        try:
            chunk = 16000 * 4
            for off in range(0, len(audio), chunk):
                sub = audio[off : off + chunk]
                ptr = sub.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                self._lib.tinyasr_file_push(f, ptr, len(sub))
                while True:
                    res = self._lib.tinyasr_file_next(f)
                    if not res:
                        break
                    for w in json.loads(res.decode("utf-8")):
                        if w.get("text"):
                            words.append(w["text"])
            self._lib.tinyasr_file_finish(f)
            while True:
                res = self._lib.tinyasr_file_next(f)
                if not res:
                    break
                for w in json.loads(res.decode("utf-8")):
                    if w.get("text"):
                        words.append(w["text"])
        finally:
            self._lib.tinyasr_file_free(f)
        return " ".join(words).strip()

    def close(self) -> None:
        if self._lib and self._models:
            self._lib.tinyasr_free(self._models)
            self._models = None

#!/usr/bin/env python3
"""Canonical normalizer and corpus-level WER/CER scorer for Georgian FLEURS ASR benchmark."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import unicodedata
from pathlib import Path
from typing import Any

import jiwer
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "fleurs_ka_ge"
MANIFEST_PATH = DATA_DIR / "manifest.jsonl"
DATASET_INFO_PATH = DATA_DIR / "dataset_info.json"
CACHE_DIR = BASE_DIR / "cache"
RESULTS_DIR = BASE_DIR / "results"

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42

# Sentence-cluster bootstrap: FLEURS records each sentence several times (different speakers).
# Clips that share a FLEURS sentence id are one cluster; clusters are resampled with replacement.
CLUSTER_BOOTSTRAP_RESAMPLES = 1000
CLUSTER_BOOTSTRAP_SEED = 42
CLUSTER_KEY_FIELD = "fleurs_id"

# Hugging Face hub cache that holds the model weights (used only for parameter counts / sizes).
# Defaults to the standard HF cache location; override with HF_HUB_CACHE or HF_HOME.
HF_HUB = Path(
    os.environ.get("HF_HUB_CACHE")
    or (Path(os.environ["HF_HOME"]) / "hub" if os.environ.get("HF_HOME") else None)
    or (Path.home() / ".cache" / "huggingface" / "hub")
)


def _display_path(path: Path) -> str:
    """Repo-relative path when inside the repo, otherwise a path relative to the HF hub cache."""
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    # Do not follow symlinks: HF snapshot files link into blobs/, and the snapshot path is readable.
    ap = Path(os.path.abspath(path))
    try:
        return ap.relative_to(Path(os.path.abspath(BASE_DIR))).as_posix()
    except ValueError:
        pass
    try:
        return "<HF_HUB_CACHE>/" + ap.relative_to(Path(os.path.abspath(HF_HUB))).as_posix()
    except ValueError:
        pass
    parts = ap.parts
    if "tools" in parts:  # e.g. an old absolute path to tools/tinyasr/models/ka-hy.tzf.gz
        return Path(*parts[parts.index("tools"):]).as_posix()
    return path.name


SIZE_FIELDS = (
    "param_count", "weights_size_mib", "weights_size_bytes", "weights_unpacked_mib",
    "weights_format", "weights_dtypes", "weights_files", "weights_size_note",
)


def _previous_size_info() -> dict[str, dict[str, Any]]:
    """Size fields recorded in the published results.json, used when the weight files are absent."""
    prev_path = RESULTS_DIR / "results.json"
    if not prev_path.exists():
        return {}
    try:
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for r in prev.get("results", []):
        if r.get("param_count") not in (None, "[VERIFY]"):
            out.setdefault(r["model"], {k: r[k] for k in SIZE_FIELDS if k in r})
    return out

_DASH_TO_SPACE_RE = re.compile(r"[\u2010-\u2015\u2212\-/]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DIGIT_RE = re.compile(r"[0-9]")


def normalize_text(text: str) -> str:
    """Canonical Georgian ASR text normalization applied identically to ref and hyp."""
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text)
    s = s.lower()
    s = _DASH_TO_SPACE_RE.sub(" ", s)
    out_chars: list[str] = []
    for ch in s:
        if ch.isspace():
            out_chars.append(" ")
            continue
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "S", "C"):
            continue
        out_chars.append(ch)
    s = "".join(out_chars)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def compute_corpus_metrics(refs: list[str], hyps: list[str]) -> dict[str, Any]:
    """Compute corpus-level WER, CER, and 95% bootstrap CIs (1000 resamples, seed=42)."""
    assert len(refs) == len(hyps) and len(refs) > 0
    w_out = jiwer.process_words(refs, hyps)
    c_out = jiwer.process_characters(refs, hyps)
    wer = float(w_out.wer)
    cer = float(c_out.cer)

    n = len(refs)
    w_err = np.empty(n, dtype=np.int64)
    w_ref = np.empty(n, dtype=np.int64)
    c_err = np.empty(n, dtype=np.int64)
    c_ref = np.empty(n, dtype=np.int64)

    for i, (r, h) in enumerate(zip(refs, hyps)):
        if r == "":
            w_err[i] = len(h.split()) if h else 0
            w_ref[i] = 0
            c_err[i] = len(h)
            c_ref[i] = 0
            continue
        pw = jiwer.process_words(r, h)
        w_err[i] = pw.substitutions + pw.deletions + pw.insertions
        w_ref[i] = pw.hits + pw.substitutions + pw.deletions
        pc = jiwer.process_characters(r, h)
        c_err[i] = pc.substitutions + pc.deletions + pc.insertions
        c_ref[i] = pc.hits + pc.substitutions + pc.deletions

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))
    boot_wer = w_err[idx].sum(axis=1) / np.maximum(w_ref[idx].sum(axis=1), 1)
    boot_cer = c_err[idx].sum(axis=1) / np.maximum(c_ref[idx].sum(axis=1), 1)

    wer_ci_low, wer_ci_high = np.percentile(boot_wer, [2.5, 97.5])
    cer_ci_low, cer_ci_high = np.percentile(boot_cer, [2.5, 97.5])

    return {
        "wer": round(wer, 6),
        "cer": round(cer, 6),
        "ci_low": round(float(wer_ci_low), 6),
        "ci_high": round(float(wer_ci_high), 6),
        "cer_ci_low": round(float(cer_ci_low), 6),
        "cer_ci_high": round(float(cer_ci_high), 6),
        "word_substitutions": int(w_out.substitutions),
        "word_deletions": int(w_out.deletions),
        "word_insertions": int(w_out.insertions),
        "word_hits": int(w_out.hits),
        "ref_words": int(w_out.hits + w_out.substitutions + w_out.deletions),
        "ref_chars": int(c_out.hits + c_out.substitutions + c_out.deletions),
    }


def per_clip_counts(refs: list[str], hyps: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-clip word/char edit counts and reference lengths (same rules as compute_corpus_metrics)."""
    n = len(refs)
    w_err = np.empty(n, dtype=np.int64)
    w_ref = np.empty(n, dtype=np.int64)
    c_err = np.empty(n, dtype=np.int64)
    c_ref = np.empty(n, dtype=np.int64)
    for i, (r, h) in enumerate(zip(refs, hyps)):
        if r == "":
            w_err[i] = len(h.split()) if h else 0
            w_ref[i] = 0
            c_err[i] = len(h)
            c_ref[i] = 0
            continue
        pw = jiwer.process_words(r, h)
        w_err[i] = pw.substitutions + pw.deletions + pw.insertions
        w_ref[i] = pw.hits + pw.substitutions + pw.deletions
        pc = jiwer.process_characters(r, h)
        c_err[i] = pc.substitutions + pc.deletions + pc.insertions
        c_ref[i] = pc.hits + pc.substitutions + pc.deletions
    return w_err, w_ref, c_err, c_ref


def cluster_bootstrap_ci(
    refs: list[str],
    hyps: list[str],
    clusters: list[str],
    n_resamples: int = CLUSTER_BOOTSTRAP_RESAMPLES,
    seed: int = CLUSTER_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """95% percentile CI from resampling sentence clusters (not clips) with replacement.

    Each resample draws len(clusters_unique) clusters with replacement; every clip of a drawn
    cluster is included (as many times as the cluster was drawn). Corpus WER/CER are recomputed
    per resample as sum(edits) / sum(reference units).
    """
    assert len(refs) == len(hyps) == len(clusters) and len(refs) > 0
    w_err, w_ref, c_err, c_ref = per_clip_counts(refs, hyps)
    keys = sorted(set(clusters))
    k_index = {k: i for i, k in enumerate(keys)}
    K = len(keys)
    cw_err = np.zeros(K, dtype=np.int64)
    cw_ref = np.zeros(K, dtype=np.int64)
    cc_err = np.zeros(K, dtype=np.int64)
    cc_ref = np.zeros(K, dtype=np.int64)
    for i, k in enumerate(clusters):
        j = k_index[k]
        cw_err[j] += w_err[i]
        cw_ref[j] += w_ref[i]
        cc_err[j] += c_err[i]
        cc_ref[j] += c_ref[i]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(n_resamples, K))
    boot_wer = cw_err[idx].sum(axis=1) / np.maximum(cw_ref[idx].sum(axis=1), 1)
    boot_cer = cc_err[idx].sum(axis=1) / np.maximum(cc_ref[idx].sum(axis=1), 1)
    wl, wh = np.percentile(boot_wer, [2.5, 97.5])
    cl, ch = np.percentile(boot_cer, [2.5, 97.5])
    return {
        "n_clusters": K,
        "wer_ci_low": round(float(wl), 6),
        "wer_ci_high": round(float(wh), 6),
        "cer_ci_low": round(float(cl), 6),
        "cer_ci_high": round(float(ch), 6),
    }


def speed_stats(durations: list[float], elapsed: list[float]) -> dict[str, Any]:
    """Corpus RTFx (audio seconds / processing seconds) and per-clip latency median / p95."""
    if not elapsed:
        return {"rtfx": None, "latency_median_sec": None, "latency_p95_sec": None}
    d = np.asarray(durations, dtype=np.float64)
    e = np.asarray(elapsed, dtype=np.float64)
    rtfx = float(d.sum() / e.sum()) if e.sum() > 0 else None
    return {
        "rtfx": round(rtfx, 3) if rtfx is not None else None,
        "latency_median_sec": round(float(np.median(e)), 4),
        "latency_p95_sec": round(float(np.percentile(e, 95)), 4),
    }


def script_fidelity(hyps_raw: list[str]) -> dict[str, Any]:
    """Share of alphabetic characters (Unicode category L*) in raw hypotheses by script.

    mkhedruli = U+10D0..U+10FF; latin = Unicode name starts with 'LATIN'; other = any other letter
    (e.g. Cyrillic, Armenian, Georgian Mtavruli/Asomtavruli).
    """
    mk = la = ot = 0
    other_scripts: dict[str, int] = {}
    for h in hyps_raw:
        for ch in h or "":
            if not unicodedata.category(ch).startswith("L"):
                continue
            cp = ord(ch)
            if 0x10D0 <= cp <= 0x10FF:
                mk += 1
                continue
            try:
                name = unicodedata.name(ch)
            except ValueError:
                name = ""
            if name.startswith("LATIN"):
                la += 1
            else:
                ot += 1
                script = name.split(" ")[0] if name else "UNKNOWN"
                other_scripts[script] = other_scripts.get(script, 0) + 1
    total = mk + la + ot
    share = lambda x: round(x / total, 6) if total else None
    return {
        "script_alpha_chars": total,
        "script_mkhedruli_share": share(mk),
        "script_latin_share": share(la),
        "script_other_share": share(ot),
        "script_other_breakdown": dict(sorted(other_scripts.items(), key=lambda kv: -kv[1])),
    }


def _mib(n_bytes: int) -> float:
    return round(n_bytes / (1024 * 1024), 1)


def _safetensors_params(path: Path) -> tuple[int, dict[str, int]]:
    import math
    from safetensors import safe_open
    n = 0
    dtypes: dict[str, int] = {}
    with safe_open(str(path), framework="pt") as f:
        for key in f.keys():
            sl = f.get_slice(key)
            shape = sl.get_shape()
            c = math.prod(shape) if shape else 1
            n += c
            dtypes[sl.get_dtype()] = dtypes.get(sl.get_dtype(), 0) + c
    return n, dtypes


def _onnx_params(path: Path) -> tuple[int, dict[str, int]]:
    """Count initializer elements in an ONNX file with a minimal protobuf reader (incl. subgraphs)."""
    import math
    b = path.read_bytes()
    dt_names = {1: "FLOAT", 2: "UINT8", 3: "INT8", 4: "UINT16", 5: "INT16", 6: "INT32", 7: "INT64",
                9: "BOOL", 10: "FLOAT16", 11: "DOUBLE", 16: "BFLOAT16"}

    def rv(i: int) -> tuple[int, int]:
        r = 0
        sh = 0
        while True:
            c = b[i]
            i += 1
            r |= (c & 0x7F) << sh
            sh += 7
            if c < 0x80:
                return r, i

    def fields(start: int, end: int):
        i = start
        while i < end:
            k, i = rv(i)
            f, wt = k >> 3, k & 7
            if wt == 0:
                v, i = rv(i)
                yield f, wt, v
            elif wt == 1:
                yield f, wt, b[i:i + 8]
                i += 8
            elif wt == 2:
                n, i = rv(i)
                yield f, wt, (i, i + n)
                i += n
            elif wt == 5:
                yield f, wt, b[i:i + 4]
                i += 4
            else:
                raise ValueError(f"bad wire type {wt}")

    out: list[tuple[list[int], str]] = []

    def graph(gs: int, ge: int) -> None:
        for f, wt, v in fields(gs, ge):
            if f == 5 and wt == 2:  # initializer
                dims: list[int] = []
                dt = None
                for f2, wt2, v2 in fields(*v):
                    if f2 == 1 and wt2 == 0:
                        dims.append(v2)
                    elif f2 == 1 and wt2 == 2:
                        i, e = v2
                        while i < e:
                            x, i = rv(i)
                            dims.append(x)
                    elif f2 == 2:
                        dt = v2
                out.append((dims, dt_names.get(dt, str(dt))))
            elif f == 1 and wt == 2:  # node -> attributes -> subgraphs
                for f2, wt2, v2 in fields(*v):
                    if f2 == 5 and wt2 == 2:
                        for f3, wt3, v3 in fields(*v2):
                            if f3 in (6, 11) and wt3 == 2:
                                graph(*v3)

    for f, wt, v in fields(0, len(b)):
        if f == 7 and wt == 2:
            graph(*v)
    dtypes: dict[str, int] = {}
    total = 0
    for dims, dt in out:
        c = math.prod(dims) if dims else 1
        total += c
        dtypes[dt] = dtypes.get(dt, 0) + c
    return total, dtypes


def _ct2_params(path: Path) -> tuple[int, dict[str, int]]:
    """Count stored tensor elements in a CTranslate2 model.bin (binary format v6 header layout)."""
    import math
    import struct
    b = path.read_bytes()
    off = 0

    def u32() -> int:
        nonlocal off
        v = struct.unpack_from("<I", b, off)[0]
        off += 4
        return v

    def u16() -> int:
        nonlocal off
        v = struct.unpack_from("<H", b, off)[0]
        off += 2
        return v

    def u8() -> int:
        nonlocal off
        v = b[off]
        off += 1
        return v

    def st() -> str:
        nonlocal off
        n = u16()
        v = b[off:off + n - 1].decode("utf-8", "replace")
        off += n
        return v

    ver = u32()
    if ver >= 3:
        st()
        u32()
    names = ("float32", "int8", "int16", "int32", "float16", "bfloat16")
    nvar = u32()
    dtypes: dict[str, int] = {}
    total = 0
    for _ in range(nvar):
        st()
        rank = u8()
        dims = [u32() for _ in range(rank)]
        dt = u8()
        ln = u32()
        off += ln
        if not dims:
            continue  # scalar metadata (activation flags, alignment heads)
        c = math.prod(dims)
        total += c
        nm = names[dt] if dt < len(names) else str(dt)
        dtypes[nm] = dtypes.get(nm, 0) + c
    return total, dtypes


def _tzf_params(path: Path) -> tuple[int, dict[str, int]]:
    """Count tensor elements in a tinyasr TZF2-7 model file (layout from tinyasr src/model.rs)."""
    import math
    import struct
    b = path.read_bytes()
    off = 0

    def u32() -> int:
        nonlocal off
        v = struct.unpack_from("<I", b, off)[0]
        off += 4
        return v

    def u16() -> int:
        nonlocal off
        v = struct.unpack_from("<H", b, off)[0]
        off += 2
        return v

    def u8() -> int:
        nonlocal off
        v = b[off]
        off += 1
        return v

    def st() -> str:
        nonlocal off
        n = u16()
        v = b[off:off + n].decode("utf-8", "replace")
        off += n
        return v

    def align4() -> None:
        nonlocal off
        off += (4 - off % 4) % 4

    magic = b[:4]
    off = 4
    v2 = magic != b"TZF1"
    v3 = magic not in (b"TZF1", b"TZF2")
    for _ in range(u32()):
        st()
        u32()
    if v3:
        for _ in range(u32()):
            st()
            st()
    dtypes: dict[str, int] = {}
    total = 0
    for _ in range(u32()):
        st()
        integer = v2 and u8() == 1
        nd = u8()
        dims = [u32() for _ in range(nd)]
        n = math.prod(dims) if dims else 1
        total += n
        if not integer:
            align4()
            off += n * 4
            dtypes["float32"] = dtypes.get("float32", 0) + n
            continue
        bits = u8()
        group = u32()
        stype = u8()
        align4()
        rows = dims[0]
        row = math.ceil((n // rows) / group) * group
        tot = rows * row
        off += tot if bits == 8 else math.ceil(tot / 2)
        align4()
        ns = tot // group
        off += ns * (2 if stype == 1 else 4)
        key = f"int{bits}"
        dtypes[key] = dtypes.get(key, 0) + n
    return total, dtypes


def _model_size_info_from_files(model_id: str, kind: str) -> dict[str, Any]:
    """Parameter count and on-disk size of the exact weights run, read from local cache files."""
    if kind in ("commercial_api", "commercial_stub") or model_id.startswith("elevenlabs_"):
        return {
            "param_count": "n/a (API)",
            "weights_size_mib": "n/a (API)",
            "weights_format": "n/a (API)",
            "weights_files": [],
        }
    try:
        if model_id in ("lukab_fastconformer_ka", "nvidia_fastconformer_ka"):
            snap = {
                "lukab_fastconformer_ka": HF_HUB / "models--Sporer--sherpa-onnx-stt_ka_fastconformer_hybrid_large_pc_lukab/snapshots/3e2e361ecf4dfa212d9dd49003ebe3e9ce0c3557",
                "nvidia_fastconformer_ka": HF_HUB / "models--LukeJacob2023--sherpa-onnx-stt_ka_fastconformer_hybrid_large_pc/snapshots/00084a83348b0502af895bdd35dd9b6863de0b0f",
            }[model_id]
            files = [snap / f for f in ("encoder.onnx", "decoder.onnx", "joiner.onnx")]
            n = 0
            dts: dict[str, int] = {}
            for f in files:
                c, d = _onnx_params(f)
                n += c
                for k, v in d.items():
                    dts[k] = dts.get(k, 0) + v
            fmt = "ONNX fp32 (sherpa-onnx transducer export: encoder+decoder+joiner)"
        elif model_id == "tinyasr_ka":
            files = [BASE_DIR / "tools" / "tinyasr_models" / "ka-hy.tzf"]
            gz = BASE_DIR / "tools" / "tinyasr" / "models" / "ka-hy.tzf.gz"
            n, dts = _tzf_params(files[0])
            fmt = "tinyasr TZF7, INT4 group-64 weights (+ some INT8/fp32 tensors), fp16 scales"
            size = sum(f.stat().st_size for f in files)
            return {
                "param_count": n,
                "weights_size_mib": _mib(gz.stat().st_size) if gz.exists() else _mib(size),
                "weights_size_bytes": gz.stat().st_size if gz.exists() else size,
                "weights_unpacked_mib": _mib(size),
                "weights_format": fmt,
                "weights_dtypes": dts,
                "weights_files": [str(gz if gz.exists() else files[0])],
                "weights_size_note": "Download size = published ka-hy.tzf.gz; unpacked .tzf loaded at runtime is weights_unpacked_mib. Excludes silero_vad.onnx (2.1 MiB) used for VAD.",
            }
        elif model_id in ("whisper_large_v3_turbo", "whisper_large_v3"):
            snap = {
                "whisper_large_v3_turbo": HF_HUB / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots/0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
                "whisper_large_v3": HF_HUB / "models--Systran--faster-whisper-large-v3/snapshots/edaa852ec7e145841d8ffdb056a99866b5f0a478",
            }[model_id]
            files = [snap / "model.bin"]
            n, dts = _ct2_params(files[0])
            fmt = "CTranslate2 model.bin stored as float16; run with compute_type=int8 (quantized at load)"
        elif model_id == "gigaam_multilingual_v2":
            snap = HF_HUB / "models--ai-sage--GigaAM-Multilingual-v2/snapshots/c21483b5e185ff32f6fb2e2c801f92f4e7fbfee8"
            files = [snap / "model.safetensors"]
            n, dts = _safetensors_params(files[0])
            fmt = "safetensors, mixed fp16 weights + fp32 tensors (encoder stored fp16, run fp32 on CPU)"
        elif model_id == "mms_1b_all":
            snap = HF_HUB / "models--facebook--mms-1b-all/snapshots/3d33597edbdaaba14a8e858e2c8caa76e3cec0cd"
            files = [snap / "model.safetensors", snap / "adapter.kat.safetensors"]
            n = 0
            dts = {}
            for f in files:
                c, d = _safetensors_params(f)
                n += c
                for k, v in d.items():
                    dts[k] = dts.get(k, 0) + v
            fmt = "safetensors fp32 (base + kat language adapter)"
        elif model_id == "xlsr_georgian_m3hrdadfi":
            snap = HF_HUB / "models--m3hrdadfi--wav2vec2-large-xlsr-georgian/snapshots/a36185cbc4f4cdea7625ceab52bdeaa8d754079f"
            files = [snap / "pytorch_model.bin"]
            import torch
            sd = torch.load(str(files[0]), map_location="cpu", weights_only=True)
            n = 0
            dts = {}
            for v in sd.values():
                n += v.numel()
                dts[str(v.dtype).replace("torch.", "")] = dts.get(str(v.dtype).replace("torch.", ""), 0) + v.numel()
            fmt = "PyTorch pickle checkpoint (pytorch_model.bin) fp32"
        else:
            snap = {
                "lukab_omniasr_ctc_1b": HF_HUB / "models--lukab--ka-omniasr-ctc-1b/snapshots/bc4cbc39fd7035ae62d3889c955f10718541abd3",
                "omniasr_ctc_300m": HF_HUB / "models--bezzam--omniasr-ctc-300m-v2/snapshots/da69ad8324841eeb56612525acbc385d927614f4",
            }.get(model_id)
            if snap is None:
                return {"param_count": "[VERIFY]", "weights_size_mib": "[VERIFY]", "weights_format": "[VERIFY]", "weights_files": []}
            files = [snap / "model.safetensors"]
            n, dts = _safetensors_params(files[0])
            fmt = "safetensors fp32"
        size = sum(f.stat().st_size for f in files)
        return {
            "param_count": n,
            "weights_size_mib": _mib(size),
            "weights_size_bytes": size,
            "weights_format": fmt,
            "weights_dtypes": dts,
            "weights_files": [str(f) for f in files],
        }
    except Exception as e:  # missing cache file etc.
        return {"param_count": "[VERIFY]", "weights_size_mib": "[VERIFY]", "weights_format": f"[VERIFY] {type(e).__name__}: {e}", "weights_files": []}


def model_size_info(model_id: str, kind: str) -> dict[str, Any]:
    """Parameter count and weight size; falls back to the published results.json when weights are absent."""
    info = _model_size_info_from_files(model_id, kind)
    if info.get("param_count") == "[VERIFY]":
        prev = _previous_size_info().get(model_id)
        if prev:
            info = dict(prev)
            info["weights_size_source"] = "published results.json (weight files not present locally)"
    if "weights_files" in info:
        info["weights_files"] = [
            f if str(f).startswith("<HF_HUB_CACHE>/") else _display_path(Path(f)) for f in info["weights_files"]
        ]
    return info


def load_manifest() -> list[dict[str, Any]]:
    rows = []
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def detect_hardware() -> str:
    cpu = "x86_64 CPU"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except Exception:
        cpu = platform.processor() or platform.machine()
    cores = os.cpu_count() or 1
    return f"{cpu} ({cores} vCPU, CPU-only)"


def score_all() -> dict[str, Any]:
    manifest = load_manifest()
    dataset_info = json.loads(DATASET_INFO_PATH.read_text(encoding="utf-8"))
    hw_default = detect_hardware()

    billed_ledger_path = CACHE_DIR / "elevenlabs_billed_seconds.json"
    billed_by_model = {}
    if billed_ledger_path.exists():
        billed_by_model = json.loads(billed_ledger_path.read_text(encoding="utf-8")).get("by_model", {})
    rows_out: list[dict[str, Any]] = []
    skipped_or_failed: list[dict[str, Any]] = []
    size_by_model: dict[str, dict[str, Any]] = {}

    for meta_path in sorted(CACHE_DIR.glob("*.meta.json")):
        model_id = meta_path.name.replace(".meta.json", "")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        jsonl_path = CACHE_DIR / f"{model_id}.jsonl"

        if meta.get("status") != "completed" or not jsonl_path.exists():
            skipped_or_failed.append({
                "model": model_id,
                "display_name": meta.get("display_name", model_id),
                "kind": meta.get("kind", "unknown"),
                "license": meta.get("license", ""),
                "commercial_ok": meta.get("commercial_ok", False),
                "status": meta.get("status", "unknown"),
                "reason": meta.get("error") or meta.get("reason", ""),
                "docs_url": meta.get("docs_url", ""),
                "required_env_vars": meta.get("required_env_vars", []),
            })
            continue

        preds: dict[str, dict[str, Any]] = {}
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    preds[rec["id"]] = rec

        utts_with_latin = 0
        utts_with_digits = 0
        for rec in preds.values():
            raw_h = rec.get("hypothesis", "") or ""
            if _LATIN_RE.search(raw_h):
                utts_with_latin += 1
            if _DIGIT_RE.search(raw_h):
                utts_with_digits += 1
        outputs_latin_digits = (utts_with_latin > 0) or (utts_with_digits > 0)

        for slice_name in ("full", "no_digits"):
            slice_manifest = manifest if slice_name == "full" else [r for r in manifest if not r["has_digits"]]
            refs_norm: list[str] = []
            hyps_norm: list[str] = []
            hyps_raw: list[str] = []
            clusters: list[str] = []
            durations: list[float] = []
            elapsed: list[float] = []
            audio_sec = 0.0
            proc_sec = 0.0
            missing = 0

            for item in slice_manifest:
                rec = preds.get(item["id"])
                if rec is None:
                    missing += 1
                    continue
                refs_norm.append(normalize_text(item["reference"]))
                hyps_norm.append(normalize_text(rec.get("hypothesis", "") or ""))
                hyps_raw.append(rec.get("hypothesis", "") or "")
                clusters.append(str(item[CLUSTER_KEY_FIELD]))
                durations.append(float(item["duration"]))
                elapsed.append(float(rec.get("elapsed_sec", 0.0)))
                audio_sec += float(item["duration"])
                proc_sec += float(rec.get("elapsed_sec", 0.0))

            if not refs_norm:
                continue

            m = compute_corpus_metrics(refs_norm, hyps_norm)
            cb = cluster_bootstrap_ci(refs_norm, hyps_norm, clusters)
            sp = speed_stats(durations, elapsed)
            sfid = script_fidelity(hyps_raw)
            size = size_by_model.setdefault(model_id, model_size_info(model_id, meta.get("kind", "")))
            is_api = meta.get("kind") in ("commercial_api", "commercial_stub")
            rtf = round(proc_sec / audio_sec, 4) if audio_sec > 0 else None

            rows_out.append({
                "model": model_id,
                "display_name": meta.get("display_name", model_id),
                "family": meta.get("family", ""),
                "repo_or_endpoint": meta.get("repo_or_endpoint", ""),
                "version": meta.get("version", ""),
                "params": meta.get("params", ""),
                "license": meta.get("license", ""),
                "commercial_ok": meta.get("commercial_ok", False),
                "run_by": meta.get("run_by", "brano-harness"),
                "slice": slice_name,
                "n_utts": len(refs_norm),
                "missing_utts": missing,
                "audio_hours": round(audio_sec / 3600.0, 4),
                "wer": m["wer"],
                "cer": m["cer"],
                # Primary CIs: sentence-cluster bootstrap.
                "ci_low": cb["wer_ci_low"],
                "ci_high": cb["wer_ci_high"],
                "wer_ci_low": cb["wer_ci_low"],
                "wer_ci_high": cb["wer_ci_high"],
                "cer_ci_low": cb["cer_ci_low"],
                "cer_ci_high": cb["cer_ci_high"],
                "ci_method": "sentence_cluster_bootstrap",
                "n_sentence_clusters": cb["n_clusters"],
                # Previous clip-level bootstrap CIs, kept for comparison.
                "wer_ci_low_clip": m["ci_low"],
                "wer_ci_high_clip": m["ci_high"],
                "cer_ci_low_clip": m["cer_ci_low"],
                "cer_ci_high_clip": m["cer_ci_high"],
                "rtf": rtf,
                "rtfx": sp["rtfx"],
                "latency_median_sec": sp["latency_median_sec"],
                "latency_p95_sec": sp["latency_p95_sec"],
                "latency_kind": "end_to_end_api" if is_api else "local_cpu",
                **sfid,
                **size,
                "billed_seconds": round(float(billed_by_model[model_id]), 2) if model_id in billed_by_model else None,
                "outputs_latin_digits": outputs_latin_digits,
                "utts_with_latin": utts_with_latin,
                "utts_with_digits": utts_with_digits,
                "hardware": meta.get("hardware", hw_default),
                "run_date": meta.get("run_date", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")),
                "notes": meta.get("notes", ""),
            })

    rows_out.sort(key=lambda r: (0 if r["slice"] == "full" else 1, r["wer"]))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "benchmark": "Georgian (ka) ASR Benchmark on FLEURS ka_ge test",
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset": dataset_info,
        "scorer": {
            "library": "jiwer",
            "level": "corpus",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "ci_method": "sentence_cluster_bootstrap",
            "cluster_key": "FLEURS sentence id (manifest field fleurs_id, column 1 of test.tsv)",
            "cluster_bootstrap_resamples": CLUSTER_BOOTSTRAP_RESAMPLES,
            "cluster_bootstrap_seed": CLUSTER_BOOTSTRAP_SEED,
            "clip_bootstrap_fields": "wer_ci_*_clip / cer_ci_*_clip keep the earlier clip-level bootstrap",
            "sentence_clusters": {
                "full": len({str(r[CLUSTER_KEY_FIELD]) for r in manifest}),
                "no_digits": len({str(r[CLUSTER_KEY_FIELD]) for r in manifest if not r["has_digits"]}),
            },
            "normalization": (
                "Unicode NFC, lowercase Latin/Mtavruli, hyphens/dashes/slashes->space, "
                "strip all Unicode punctuation (P*) incl. Georgian quotes „“ and «» and symbols (S*), "
                "collapse whitespace; Georgian Mkhedruli, Latin words, and digits 0-9 left as written."
            ),
        },
        "results": rows_out,
        "stubs_and_failures": skipped_or_failed,
    }
    (RESULTS_DIR / "results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_readme(payload)
    return payload


def fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def write_readme(payload: dict[str, Any]) -> None:
    ds = payload["dataset"]
    bt = chr(96)
    lines: list[str] = [
        f"# Georgian (ka) Speech-to-Text Benchmark — FLEURS {bt}ka_ge{bt} Test",
        "",
        "Reproducible, corpus-level Georgian ASR benchmark built on the public Google FLEURS Georgian test split.",
        "",
        "## Dataset",
        "",
        f"- **Dataset**: {bt}{ds['dataset']}{bt} (config {bt}{ds['config']}{bt}, split {bt}{ds['split']}{bt})",
        f"- **Hugging Face commit**: {bt}{ds['revision']}{bt}",
        f"- **{bt}test.tsv{bt} SHA-256**: {bt}{ds['test_tsv_sha256']}{bt}",
        f"- **Full test split ({bt}full{bt})**: {ds['n_utts_full']} utterances, {ds['audio_hours_full']:.4f} hours ({ds['audio_seconds_full']:.2f} s), 16 kHz mono WAV",
        f"- **No-digits slice ({bt}no_digits{bt})**: {ds['n_utts_no_digits']} utterances, {ds['audio_hours_no_digits']:.4f} hours ({ds['audio_seconds_no_digits']:.2f} s) — excludes every utterance whose raw reference contains any ASCII digit 0-9.",
        "",
        "## Normalization & Scoring Methodology",
        "",
        f"Both reference ({bt}raw_transcription{bt}, column 2 of {bt}test.tsv{bt}) and model hypothesis are normalized identically by {bt}score.py{bt}:",
        "1. Unicode NFC normalization.",
        "2. Lowercase Latin letters (and Georgian Mtavruli to Mkhedruli; Mkhedruli is unicameral and unchanged).",
        "3. Hyphens, en/em dashes, minus signs, and slashes are replaced with spaces.",
        "4. All Unicode punctuation (category P*, including Georgian quotes „“ and guillemets «») and symbols (S*) are stripped.",
        "5. Whitespace runs are collapsed to a single space.",
        "6. **Numbers are left as written** (no digit/word conversion). Both full and no_digits slices are reported.",
        "",
        f"Metrics are **corpus-level** WER and CER via {bt}jiwer{bt} (sum of edits divided by sum of reference units, not mean of per-utterance rates), with **95% bootstrap confidence intervals**.",
        "",
        "### Confidence intervals: sentence-cluster bootstrap (primary)",
        "",
        f"FLEURS records each sentence several times with different speakers. The {bt}full{bt} test split has "
        f"{ds['n_utts_full']} clips but only **{payload['scorer']['sentence_clusters']['full']} distinct sentences** "
        f"(FLEURS sentence id, column 1 of {bt}test.tsv{bt}; the distinct raw-reference count is identical, and each id maps to exactly one reference). "
        f"The {bt}no_digits{bt} slice has {ds['n_utts_no_digits']} clips and **{payload['scorer']['sentence_clusters']['no_digits']} distinct sentences**. "
        "Clips of the same sentence are not independent, so resampling clips understates uncertainty.",
        "",
        f"- **Primary CI** ({bt}ci_low{bt}/{bt}ci_high{bt}, {bt}wer_ci_low{bt}/{bt}wer_ci_high{bt}, {bt}cer_ci_low{bt}/{bt}cer_ci_high{bt}): sentence-cluster bootstrap. "
        "Sentence clusters are resampled with replacement (draw as many clusters as the slice has), every clip of a drawn cluster is included, "
        f"and corpus WER/CER are recomputed for each of {CLUSTER_BOOTSTRAP_RESAMPLES:,} resamples (seed {CLUSTER_BOOTSTRAP_SEED}); the 2.5th and 97.5th percentiles are reported.",
        f"- **Clip-level CI** ({bt}wer_ci_low_clip{bt}/{bt}wer_ci_high_clip{bt}, {bt}cer_ci_low_clip{bt}/{bt}cer_ci_high_clip{bt}): the earlier method, kept for comparison "
        f"({BOOTSTRAP_RESAMPLES:,} clip-level resamples, seed {BOOTSTRAP_SEED}).",
        "- Two models are **tied** when their primary (cluster) 95% WER intervals overlap. Overlapping intervals are not ranked.",
        f"- The paired Scribe v3 vs v2 comparison is redone as a cluster-paired bootstrap (10,000 resamples, seed 42) in {bt}results/paired_scribe_v3_vs_v2_cluster.json{bt} ({bt}paired_bootstrap_cluster.py{bt}); "
        f"the earlier clip-paired result stays in {bt}results/paired_scribe_v3_vs_v2.json{bt}.",
        "",
        "### Other per-model fields",
        "",
        f"- {bt}rtf{bt}: processing seconds / audio seconds (as before). {bt}rtfx{bt}: audio seconds / processing seconds (corpus-level, inverse of RTF).",
        f"- {bt}latency_median_sec{bt}, {bt}latency_p95_sec{bt}: median and 95th percentile of per-clip {bt}elapsed_sec{bt} from the cache, for the clips in that slice.",
        f"- {bt}latency_kind{bt}: {bt}local_cpu{bt} (wall time of local inference on the recorded hardware) or {bt}end_to_end_api{bt} (wall time of the HTTP request, including upload, network and server time). "
        "Model loading time is excluded for all models. Local runs used up to 8 CPU threads. Speed depends on machine load, so treat it as indicative.",
        f"- {bt}script_mkhedruli_share{bt}, {bt}script_latin_share{bt}, {bt}script_other_share{bt}: share of alphabetic characters (Unicode category L*) in the raw hypotheses that are Georgian Mkhedruli (U+10D0–U+10FF), Latin (Unicode name starts with LATIN), or any other letter. {bt}script_other_breakdown{bt} lists the other scripts.",
        f"- {bt}param_count{bt}, {bt}weights_size_mib{bt}, {bt}weights_format{bt}: parameters counted from the exact weight files run (local HF cache / local model files) and their on-disk size in MiB (1 MiB = 2^20 bytes), with stored precision/format. APIs: {bt}n/a (API){bt}.",
        f"- {bt}gigaam_multilingual_v2{bt}: needs transformers<5 (model card). The harness venv has transformers 5.27.1, where loading fails with a meta-device error, so it was run in a separate virtualenv with transformers 4.57.6 ({bt}python run.py --model gigaam_multilingual_v2{bt}). Settings: rnnt revision c21483b5, CPU fp32, language='ka', raw (unformatted) head. The raw head writes numbers as words and outputs no digits, so references that contain digits count as errors on the full slice.",
        f"- {bt}whisper_large_v3_turbo{bt}: scored as run, but its cached outputs are degenerate (805 of 979 clips contain Unicode replacement characters U+FFFD, 22 are empty, and 59% of letters are Latin). Treat this row as a failed or broken run, not as a measurement of Whisper large-v3-turbo quality, until it is diagnosed and rerun.",
        f"- Script fidelity, {bt}other{bt}: for {bt}tinyasr_ka{bt} the 'other' letters are Georgian Mtavruli capitals (U+1C90 block), which normalization lowercases to Mkhedruli before scoring.",
        "",
    ]

    for slice_name, title in [
        ("full", f"Results — Full Test Set ({ds['n_utts_full']} utterances, {ds['audio_hours_full']:.2f} h)"),
        ("no_digits", f"Results — No-Digits Slice ({ds['n_utts_no_digits']} utterances, {ds['audio_hours_no_digits']:.2f} h)"),
    ]:
        srows = [r for r in payload["results"] if r["slice"] == slice_name]
        lines.append(f"## {title}")
        lines.append("")
        if not srows:
            lines.append("_No completed runs yet._")
            lines.append("")
            continue
        lines.append("| Model | License | Commercial | WER | 95% CI (WER), cluster | 95% CI (WER), clip | CER | 95% CI (CER), cluster | RTF | Outputs Latin/Digits | Notes |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|---|")
        for r in srows:
            ci = f"[{fmt_pct(r['ci_low'])}, {fmt_pct(r['ci_high'])}]"
            ci_clip = f"[{fmt_pct(r['wer_ci_low_clip'])}, {fmt_pct(r['wer_ci_high_clip'])}]"
            cer_ci = f"[{fmt_pct(r['cer_ci_low'])}, {fmt_pct(r['cer_ci_high'])}]"
            rtf = f"{r['rtf']:.3f}" if r["rtf"] is not None else "—"
            comm = "Yes" if r["commercial_ok"] else "No"
            ld = f"Yes ({r['utts_with_latin']}L/{r['utts_with_digits']}D)" if r["outputs_latin_digits"] else "No"
            lines.append(f"| {bt}{r['model']}{bt} | {r['license']} | {comm} | {fmt_pct(r['wer'])} | {ci} | {ci_clip} | {fmt_pct(r['cer'])} | {cer_ci} | {rtf} | {ld} | {r['notes']} |")
        lines.append("")

    full_rows = [r for r in payload["results"] if r["slice"] == "full"]
    if full_rows:
        lines.append("## Speed, Script Fidelity and Size — Full Test Set")
        lines.append("")
        lines.append("| Model | RTFx | Median latency (s) | p95 latency (s) | Latency kind | Mkhedruli | Latin | Other | Params | Weights (MiB) | Format |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|")
        def pc(x):
            return f"{x * 100:.2f}%" if isinstance(x, (int, float)) else "—"
        for r in full_rows:
            params = f"{r['param_count']:,}" if isinstance(r["param_count"], int) else str(r["param_count"])
            size = f"{r['weights_size_mib']:.1f}" if isinstance(r["weights_size_mib"], (int, float)) else str(r["weights_size_mib"])
            rtfx = f"{r['rtfx']:.2f}" if r["rtfx"] is not None else "—"
            lines.append(
                f"| {bt}{r['model']}{bt} | {rtfx} | {r['latency_median_sec']} | {r['latency_p95_sec']} | {r['latency_kind']} | "
                f"{pc(r['script_mkhedruli_share'])} | {pc(r['script_latin_share'])} | {pc(r['script_other_share'])} | {params} | {size} | {r['weights_format']} |"
            )
        lines.append("")
        hw = sorted({r["hardware"] for r in full_rows})
        lines.append("Hardware: " + "; ".join(hw) + ". API latency is end-to-end from this machine, including network.")
        lines.append("")

    if payload["stubs_and_failures"]:
        lines.append("## Commercial API Stubs & Skipped/Failed Models")
        lines.append("")
        lines.append("| Model | Status | Required Env Vars | Docs / Reason |")
        lines.append("|---|---|---|---|")
        for s in payload["stubs_and_failures"]:
            envs = ", ".join(f"{bt}{v}{bt}" for v in s.get("required_env_vars", [])) or "—"
            info = s.get("docs_url") or s.get("reason") or ""
            if s.get("docs_url") and s.get("reason"):
                info = f"{s['reason']} ({s['docs_url']})"
            lines.append(f"| {bt}{s['model']}{bt} | {s['status']} | {envs} | {info} |")
        lines.append("")

    fence = bt * 3
    lines.extend([
        "## Exact Reproduction Commands",
        "",
        f"{fence}bash",
        "python prepare_data.py   # downloads FLEURS ka_ge test at the pinned commit",
        "python run.py --model <model_id>",
        "python score.py",
        f"{fence}",
        "",
    ])
    (RESULTS_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score cached Georgian ASR benchmark runs.")
    parser.parse_args()
    payload = score_all()
    print(f"Scored {len(payload['results'])} slice rows; {len(payload['stubs_and_failures'])} stubs/failures.")
    print(f"Wrote {RESULTS_DIR / 'results.json'} and {RESULTS_DIR / 'README.md'}")


if __name__ == "__main__":
    main()

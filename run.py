#!/usr/bin/env python3
"""Pluggable runner for the Georgian FLEURS ASR benchmark with JSONL caching & resume."""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from adapters.base import ASRAdapter, MissingEnvVarError
from score import detect_hardware, load_manifest

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"

REGISTRY: dict[str, str] = {
    # Open models
    "tinyasr_ka": "adapters.tinyasr_ka",
    "nvidia_fastconformer_ka": "adapters.nvidia_fastconformer_ka",
    "lukab_fastconformer_ka": "adapters.lukab_fastconformer_ka",
    "omniasr_ctc_300m": "adapters.omniasr_ctc_300m",
    "lukab_omniasr_ctc_1b": "adapters.lukab_omniasr_ctc_1b",
    "mms_1b_all": "adapters.mms_1b_all",
    "xlsr_georgian_m3hrdadfi": "adapters.xlsr_georgian_m3hrdadfi",
    "whisper_large_v3_turbo": "adapters.whisper_large_v3_turbo",
    "whisper_large_v3": "adapters.whisper_large_v3",
    "gigaam_multilingual_v2": "adapters.gigaam_multilingual_v2",
    # Commercial API stubs (env-var gated)
    "elevenlabs_scribe_v3": "adapters.elevenlabs_scribe_v3",
    "elevenlabs_scribe_v2": "adapters.elevenlabs_scribe_v2",
    "google_chirp": "adapters.google_chirp",
    "azure_speech": "adapters.azure_speech",
    "openai_gpt4o_transcribe": "adapters.openai_gpt4o_transcribe",
    "deepgram_nova3": "adapters.deepgram_nova3",
    "aws_transcribe": "adapters.aws_transcribe",
}


def load_adapter(model_id: str) -> ASRAdapter:
    if model_id not in REGISTRY:
        raise ValueError(f"Unknown model {model_id!r}. Available: {', '.join(REGISTRY)}")
    mod = importlib.import_module(REGISTRY[model_id])
    return mod.Adapter()


def write_meta(model_id: str, meta_dict: dict[str, Any]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{model_id}.meta.json").write_text(
        json.dumps(meta_dict, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def run_model(model_id: str, limit: int | None = None, max_retries: int = 3) -> int:
    adapter = load_adapter(model_id)
    hw = detect_hardware()
    run_date = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    meta_dict = dataclasses.asdict(adapter.meta)
    meta_dict["hardware"] = hw
    meta_dict["run_date"] = run_date

    missing_env = adapter.check_env()
    if missing_env:
        reason = f"Skipped (missing env vars: {', '.join(missing_env)})"
        print(f"[{model_id}] {reason}", flush=True)
        meta_dict["status"] = "skipped_missing_env"
        meta_dict["reason"] = reason
        write_meta(model_id, meta_dict)
        return 0

    manifest = load_manifest()
    if limit is not None:
        manifest = manifest[:limit]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jsonl_path = CACHE_DIR / f"{model_id}.jsonl"
    done_ids: set[str] = set()
    if jsonl_path.exists():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass

    remaining = [r for r in manifest if r["id"] not in done_ids]
    print(f"[{model_id}] Total={len(manifest)}, cached={len(done_ids)}, remaining={len(remaining)}", flush=True)

    if not remaining:
        meta_dict["status"] = "completed" if limit is None else "partial_pilot"
        write_meta(model_id, meta_dict)
        return 0

    # Load model with retries
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.perf_counter()
            adapter.load()
            print(f"[{model_id}] Loaded in {time.perf_counter() - t0:.1f}s (version={adapter.meta.version})", flush=True)
            last_err = None
            break
        except MissingEnvVarError as e:
            meta_dict["status"] = "skipped_missing_env"
            meta_dict["reason"] = str(e)
            write_meta(model_id, meta_dict)
            print(f"[{model_id}] {e}", flush=True)
            return 0
        except Exception as e:
            last_err = e
            print(f"[{model_id}] Load attempt {attempt}/{max_retries} failed: {e}", file=sys.stderr, flush=True)
            time.sleep(2 * attempt)

    if last_err is not None:
        meta_dict["status"] = "failed"
        meta_dict["error"] = f"Load failed after {max_retries} attempts: {last_err}"
        write_meta(model_id, meta_dict)
        return 1

    meta_dict.update(dataclasses.asdict(adapter.meta))
    meta_dict["hardware"] = hw
    meta_dict["run_date"] = run_date
    meta_dict["status"] = "running"
    write_meta(model_id, meta_dict)

    total_audio = 0.0
    total_proc = 0.0
    processed = 0
    failed_utts = 0

    try:
        with jsonl_path.open("a", encoding="utf-8") as out:
            for item in remaining:
                hyp = ""
                elapsed = 0.0
                utt_err: Exception | None = None
                for attempt in range(1, max_retries + 1):
                    try:
                        t_s = time.perf_counter()
                        hyp = adapter.transcribe(str(BASE_DIR / item["rel_path"]))
                        elapsed = time.perf_counter() - t_s
                        utt_err = None
                        break
                    except Exception as e:
                        utt_err = e
                        print(f"[{model_id}] utt {item['id']} attempt {attempt}/{max_retries} failed: {e}", file=sys.stderr, flush=True)
                        time.sleep(1.0)
                if utt_err is not None:
                    failed_utts += 1
                    if failed_utts >= 10:
                        raise RuntimeError(f"Aborting after {failed_utts} utterance failures; last: {utt_err}")
                    continue

                rec = {
                    "id": item["id"],
                    "duration": item["duration"],
                    "elapsed_sec": round(elapsed, 4),
                    "hypothesis": hyp,
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                total_audio += float(item["duration"])
                total_proc += elapsed
                processed += 1
                if processed % 50 == 0 or processed == len(remaining):
                    rtf = total_proc / total_audio if total_audio > 0 else 0.0
                    rem_audio = sum(float(r["duration"]) for r in remaining[processed:])
                    eta_min = (rem_audio * rtf) / 60.0
                    print(
                        f"[{model_id}] {len(done_ids) + processed}/{len(manifest)} "
                        f"RTF={rtf:.3f} ETA={eta_min:.1f}m",
                        flush=True,
                    )
    except Exception as e:
        meta_dict["status"] = "failed"
        meta_dict["error"] = str(e)
        write_meta(model_id, meta_dict)
        print(f"[{model_id}] FAILED: {e}", file=sys.stderr, flush=True)
        return 1
    finally:
        adapter.close()

    meta_dict["status"] = "completed" if (limit is None and failed_utts == 0) else ("partial_pilot" if limit is not None else "failed")
    if failed_utts > 0:
        meta_dict["error"] = f"{failed_utts} utterances failed"
    write_meta(model_id, meta_dict)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Georgian FLEURS ASR benchmark model(s).")
    parser.add_argument("--model", type=str, help="Model ID from registry")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N utterances (pilot)")
    parser.add_argument("--list", action="store_true", help="List available models")
    parser.add_argument("--check-stubs", action="store_true", help="Verify all commercial stubs skip cleanly")
    args = parser.parse_args()

    if args.list:
        for mid in REGISTRY:
            a = load_adapter(mid)
            print(f"{mid:28s} | {a.meta.kind:15s} | {a.meta.license:15s} | {a.meta.display_name}")
        return

    if args.check_stubs:
        for mid in REGISTRY:
            a = load_adapter(mid)
            if a.meta.kind == "commercial_stub":
                run_model(mid)
        return

    if not args.model:
        parser.error("--model is required (or use --list / --check-stubs)")

    sys.exit(run_model(args.model, limit=args.limit))


if __name__ == "__main__":
    main()

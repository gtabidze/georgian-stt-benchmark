#!/usr/bin/env python3
"""Download google/fleurs ka_ge test (pinned commit) and prepare the canonical manifest.

Downloads `data/ka_ge/test.tsv` and `data/ka_ge/audio/test.tar.gz` from the Hugging Face Hub at
revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd (skipped if already present), extracts the audio
under data/fleurs_ka_ge/audio/, checks the test.tsv SHA-256, and writes manifest.jsonl and
dataset_info.json. Audio is not stored in this repository; FLEURS is CC-BY-4.0.
"""

import hashlib
import json
import re
import shutil
import tarfile
from pathlib import Path
import soundfile as sf

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "fleurs_ka_ge"
TSV_PATH = DATA_DIR / "test.tsv"
AUDIO_DIR = DATA_DIR / "audio"
MANIFEST_PATH = DATA_DIR / "manifest.jsonl"
INFO_PATH = DATA_DIR / "dataset_info.json"

HF_DATASET = "google/fleurs"
HF_CONFIG = "ka_ge"
HF_SPLIT = "test"
HF_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
TEST_TSV_SHA256 = "3794232660b992556ba41662131ca24733a3bdb660ac23491ff3ab1498b98b02"


def _safe_extract(tar_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            target = (dest / m.name).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise RuntimeError(f"Unsafe path in archive: {m.name}")
        try:
            tf.extractall(dest, filter="data")
        except TypeError:  # Python < 3.12
            tf.extractall(dest)


def download() -> None:
    """Fetch test.tsv and the test audio from HF at the pinned revision if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    have_audio = AUDIO_DIR.exists() and any(AUDIO_DIR.rglob("*.wav"))
    if TSV_PATH.exists() and have_audio:
        return
    from huggingface_hub import hf_hub_download

    if not TSV_PATH.exists():
        src = hf_hub_download(HF_DATASET, f"data/{HF_CONFIG}/test.tsv", repo_type="dataset", revision=HF_REVISION)
        shutil.copyfile(src, TSV_PATH)
        print(f"Downloaded {TSV_PATH.relative_to(BASE_DIR)}")
    if not have_audio:
        tar_path = hf_hub_download(
            HF_DATASET, f"data/{HF_CONFIG}/audio/test.tar.gz", repo_type="dataset", revision=HF_REVISION
        )
        _safe_extract(Path(tar_path), AUDIO_DIR)
        print(f"Extracted test audio into {AUDIO_DIR.relative_to(BASE_DIR)}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    download()
    tsv_sha = sha256_file(TSV_PATH)
    if tsv_sha != TEST_TSV_SHA256:
        raise SystemExit(f"test.tsv SHA-256 mismatch: {tsv_sha} != {TEST_TSV_SHA256}")
    wav_map = {p.name: p for p in AUDIO_DIR.rglob("*.wav")}
    rows = []
    total_dur = 0.0
    no_digits_dur = 0.0
    no_digits_count = 0
    sample_rates = set()

    with TSV_PATH.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                raise ValueError(f"Unexpected TSV row {idx}: {len(parts)} cols")
            utt_id, filename, raw_text, norm_text = parts[0], parts[1], parts[2], parts[3]
            gender = parts[6] if len(parts) > 6 else ""
            wav_path = wav_map.get(filename)
            if wav_path is None:
                raise FileNotFoundError(f"Missing audio file: {filename}")
            info = sf.info(wav_path)
            dur = float(info.duration)
            sample_rates.add(info.samplerate)
            has_digits = bool(re.search(r"[0-9]", raw_text))
            total_dur += dur
            if not has_digits:
                no_digits_count += 1
                no_digits_dur += dur
            # Unique key per utterance (fleurs test.tsv can share numeric sentence id across speakers)
            uid = f"{utt_id}_{Path(filename).stem}"
            rows.append({
                "id": uid,
                "fleurs_id": utt_id,
                "filename": filename,
                    "rel_path": str(wav_path.relative_to(BASE_DIR)),
                "duration": round(dur, 4),
                "sample_rate": info.samplerate,
                "reference": raw_text,
                "fleurs_normalized": norm_text,
                "has_digits": has_digits,
                "gender": gender,
            })

    with MANIFEST_PATH.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    info = {
        "dataset": HF_DATASET,
        "config": HF_CONFIG,
        "split": HF_SPLIT,
        "revision": HF_REVISION,
        "test_tsv_sha256": sha256_file(TSV_PATH),
        "n_utts_full": len(rows),
        "audio_seconds_full": round(total_dur, 2),
        "audio_hours_full": round(total_dur / 3600.0, 4),
        "n_utts_no_digits": no_digits_count,
        "audio_seconds_no_digits": round(no_digits_dur, 2),
        "audio_hours_no_digits": round(no_digits_dur / 3600.0, 4),
        "sample_rates": sorted(sample_rates),
        "reference_column": "raw_transcription (col 2 of test.tsv)",
    }
    INFO_PATH.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

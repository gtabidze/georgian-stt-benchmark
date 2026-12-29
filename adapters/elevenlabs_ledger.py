"""Shared ElevenLabs billed-seconds ledger with hard 7.0-hour (25,200s) spend cap."""

from __future__ import annotations

import json
import threading
from pathlib import Path

LEDGER_PATH = Path(__file__).resolve().parent.parent / "cache" / "elevenlabs_billed_seconds.json"
HARD_CAP_SECONDS = 7.0 * 3600.0  # 25,200.0 s

_LOCK = threading.Lock()


def _load() -> dict:
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    return {"hard_cap_seconds": HARD_CAP_SECONDS, "total_billed_seconds": 0.0, "by_model": {}}


def reserve_and_record(model_id: str, duration_sec: float) -> float:
    """Check hard cap BEFORE calling API; raise RuntimeError if cap would be exceeded."""
    with _LOCK:
        data = _load()
        total = float(data.get("total_billed_seconds", 0.0))
        if total + duration_sec > HARD_CAP_SECONDS:
            raise RuntimeError(
                f"ElevenLabs hard spend cap reached: {total:.2f}s + {duration_sec:.2f}s > {HARD_CAP_SECONDS:.0f}s (7.0h)"
            )
        total += duration_sec
        by_model = data.setdefault("by_model", {})
        by_model[model_id] = round(float(by_model.get(model_id, 0.0)) + duration_sec, 4)
        data["total_billed_seconds"] = round(total, 4)
        data["hard_cap_seconds"] = HARD_CAP_SECONDS
        LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
        LEDGER_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return by_model[model_id]


def get_billed_seconds(model_id: str) -> float:
    data = _load()
    return float(data.get("by_model", {}).get(model_id, 0.0))

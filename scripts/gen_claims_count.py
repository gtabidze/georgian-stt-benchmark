#!/usr/bin/env python3
"""Generate claims_count.json from the meeting note-taker survey in enterprise_claims.csv."""
import argparse
import csv
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]

def compute(root=ROOT):
    root = Path(root)
    src = root / "enterprise_claims.csv"
    raw = src.read_bytes()
    with src.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"id", "organization", "category", "notes", "source_url", "checked_date"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{src}: missing CSV columns: {', '.join(sorted(missing))}")
        rows = list(reader)

    groups = {}
    excluded = []
    for r in rows:
        if r["category"] != "language support":
            continue
        tool = r["organization"].strip()
        if not tool:
            raise ValueError(f"{r['id']}: language support row has no organization")
        if re.search(r"outside the (?:surveyed-tool|\d+-tool) comparison", r["notes"], re.I):
            excluded.append(tool)
            continue
        groups.setdefault(tool, []).append(r)

    if not groups:
        raise ValueError(f"{src}: no surveyed tools found")
    listing, skipping, sources = [], [], []
    for tool, evidence in groups.items():
        if tool in excluded:
            raise ValueError(f"{tool}: both included in and excluded from the survey")
        primary = evidence[0]
        notes = primary["notes"]
        negative = bool(re.match(
            r"(?:Not listed\b|Georgian (?:not listed|absent)\b|Georgian appears only in the historical list\b)",
            notes, re.I))
        positive = bool(re.match(
            r"(?:Listed\b|Georgian is listed\b|Transcription and automatic detection: yes\b|Monolingual transcription\b)",
            notes, re.I))
        if negative == positive:
            raise ValueError(f"{primary['id']}: cannot determine Georgian support for {tool}; "
                             "the first language-support row must state whether Georgian is listed")
        sourced = [r for r in evidence if r["source_url"] or r["checked_date"]]
        if positive:
            if not sourced:
                raise ValueError(f"{tool}: lists Georgian but has no source_url/checked_date")
            for r in sourced:
                if not r["source_url"].startswith(("https://", "http://")) or not r["checked_date"]:
                    raise ValueError(f"{r['id']}: incomplete source_url/checked_date for {tool}")
                datetime.strptime(r["checked_date"], "%Y-%m-%d")
            listing.append(tool)
            r = sourced[0]
            sources.append({
                "tool": tool,
                "source_url": r["source_url"],
                "checked_date": r["checked_date"],
                "csv_id": r["id"],
            })
        else:
            if sourced:
                raise ValueError(f"{tool}: primary row says Georgian is not listed, but a Georgian source is recorded")
            skipping.append(tool)

    return {
        "tools_surveyed": len(groups),
        "list_georgian": len(listing),
        "skip_georgian": len(skipping),
        "list_georgian_tools": listing,
        "skip_georgian_tools": skipping,
        "excluded_tools": list(dict.fromkeys(excluded)),
        "sources": sources,
        "source_csv": "enterprise_claims.csv",
        "source_csv_sha256": hashlib.sha256(raw).hexdigest(),
    }

def generate(root=ROOT):
    data = compute(root)
    data["generated_at"] = datetime.now(ZoneInfo("Asia/Tbilisi")).isoformat(timespec="seconds")
    path = Path(root) / "claims_count.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return data

def load(root=ROOT):
    root = Path(root)
    path = root / "claims_count.json"
    if not path.exists():
        raise ValueError(f"{path} is missing; run scripts/gen_claims_count.py")
    data = json.loads(path.read_text(encoding="utf-8"))
    current = compute(root)
    stale = [k for k, v in current.items() if data.get(k) != v]
    if stale:
        raise ValueError(f"{path} is out of date with enterprise_claims.csv ({', '.join(stale)}); "
                         "run scripts/gen_claims_count.py")
    if not data.get("generated_at"):
        raise ValueError(f"{path}: missing generated_at")
    return data

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    args = ap.parse_args()
    try:
        data = generate(args.root)
    except (OSError, ValueError, csv.Error) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    sys.exit(main())

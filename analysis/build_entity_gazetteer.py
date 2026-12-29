#!/usr/bin/env python3
"""Deterministic Georgian Wikipedia + Wikidata gazetteer builder for FLEURS ka_ge tokens."""
import json
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "data" / "fleurs_ka_ge" / "manifest.jsonl"
OUT_CACHE = REPO_ROOT / "analysis" / "ka_wiki_wikidata_cache.json"

_DASH_TO_SPACE_RE = re.compile(r"[\u2010-\u2015\u2212\-/]+")
_MULTI_SPACE_RE = re.compile(r"\s+")

def normalize_text(text: str) -> str:
    if not text:
        return ""
    s = unicodedata.normalize("NFC", text).lower()
    s = _DASH_TO_SPACE_RE.sub(" ", s)
    out = []
    for ch in s:
        if ch.isspace():
            out.append(" ")
        elif unicodedata.category(ch)[0] not in ("P", "S", "C"):
            out.append(ch)
    return _MULTI_SPACE_RE.sub(" ", "".join(out)).strip()

SUFFIXES = [
    "ებისთვის", "ებისგან", "ებისა", "ებმა", "ების", "ებით", "ებად", "ებში", "ებზე", "ებთან", "ებამდე", "ებს", "ები",
    "ისთვის", "ისგან", "ისაკენ", "ისა", "ამდე", "იდან", "დან", "თან", "ში", "ზე", "ით", "ად", "მა", "ის", "ს", "მ", "თ",
]

KA_RE = re.compile(r"^[\u10D0-\u10FF]{3,}$")

def generate_candidates(tok: str) -> list[str]:
    if not KA_RE.match(tok):
        return []
    cands = {tok}
    for suf in SUFFIXES:
        if tok.endswith(suf) and len(tok) - len(suf) >= 2:
            stem = tok[:-len(suf)]
            cands.add(stem)
            if stem[-1] not in "იაეოუ":
                cands.add(stem + "ი")
            if suf in ("ის", "ით", "ისა", "ისგან", "ისთვის", "ამდე", "ში", "ზე", "დან", "თან"):
                cands.add(stem + "ა")
            if suf in ("ის", "ით"):
                cands.add(stem + "ე")
    return sorted(c for c in cands if len(c) >= 2)

def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "BranoGeorgianSTTResearch/1.0 (https://meetbrano.com)"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))

def main():
    unique_tokens = set()
    with MANIFEST.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            for tok in normalize_text(r["reference"]).split():
                unique_tokens.add(tok)

    tok_to_cands = {}
    all_cands = set()
    for tok in sorted(unique_tokens):
        cands = generate_candidates(tok)
        if cands:
            tok_to_cands[tok] = cands
            all_cands.update(cands)
    all_cands = sorted(all_cands)
    print(f"Unique Georgian tokens >=3: {len(tok_to_cands)}, unique candidate titles: {len(all_cands)}")

    title_to_wiki = {}
    batch_size = 50
    for i in range(0, len(all_cands), batch_size):
        batch = all_cands[i:i+batch_size]
        url = (
            "https://ka.wikipedia.org/w/api.php?action=query&titles="
            + urllib.parse.quote("|".join(batch), safe="")
            + "&prop=pageprops&ppprop=wikibase_item&redirects=1&format=json"
        )
        try:
            data = fetch_json(url)
        except Exception as e:
            time.sleep(1.0)
            data = fetch_json(url)
        q = data.get("query", {})
        norm_map = {n["from"]: n["to"] for n in q.get("normalized", [])}
        redir_map = {r["from"]: r["to"] for r in q.get("redirects", [])}
        page_by_title = {}
        for p in q.get("pages", {}).values():
            qid = p.get("pageprops", {}).get("wikibase_item")
            if p.get("pageid") and qid:
                page_by_title[p["title"]] = {"title": p["title"], "qid": qid}
        for orig in batch:
            cur = redir_map.get(norm_map.get(orig, orig), norm_map.get(orig, orig))
            if cur in page_by_title:
                title_to_wiki[orig] = page_by_title[cur]
        if (i // batch_size) % 40 == 0:
            print(f"  wiki batch {i // batch_size + 1}/{(len(all_cands) + batch_size - 1) // batch_size} (hits={len(title_to_wiki)})")

    unique_qids = sorted({v["qid"] for v in title_to_wiki.values()})
    print(f"Matched titles: {len(title_to_wiki)}, unique QIDs: {len(unique_qids)}")

    qid_info = {}
    for i in range(0, len(unique_qids), 50):
        batch = unique_qids[i:i+50]
        url = (
            "https://www.wikidata.org/w/api.php?action=wbgetentities&ids="
            + urllib.parse.quote("|".join(batch), safe="")
            + "&props=labels|descriptions&languages=en&format=json"
        )
        try:
            data = fetch_json(url)
        except Exception:
            time.sleep(1.0)
            data = fetch_json(url)
        for qid, ent in data.get("entities", {}).items():
            qid_info[qid] = {
                "en_label": ent.get("labels", {}).get("en", {}).get("value", ""),
                "en_desc": ent.get("descriptions", {}).get("en", {}).get("value", ""),
            }

    print(f"Fetched Wikidata metadata for {len(qid_info)} QIDs")
    OUT_CACHE.write_text(json.dumps({
        "tok_to_cands": tok_to_cands,
        "title_to_wiki": title_to_wiki,
        "qid_info": qid_info,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {OUT_CACHE}")

if __name__ == "__main__":
    main()

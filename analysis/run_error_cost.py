#!/usr/bin/env python3
"""Critical-token error analysis for Georgian FLEURS ASR benchmark.

Deterministic, reproducible annotation of FLEURS ka_ge references into 4 classes:
  1. latin_term  - tokens containing ASCII Latin letters [a-z]
  2. number      - digits, Georgian cardinal/ordinal/multiplier number words, and calendar months
  3. proper_name - Georgian tokens matching ka.wikipedia -> Wikidata uppercase named entities
  4. other       - all remaining tokens

Computes per-class token error rates (strict + semantic number-equivalent mode) with
350-cluster sentence bootstrap 95% CIs (1000 resamples, seed=42), matching score.py.
"""

from __future__ import annotations

import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ka_numwords

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT  # harness lives at the repository root
MANIFEST_PATH = BENCH_DIR / "data" / "fleurs_ka_ge" / "manifest.jsonl"
CACHE_DIR = BENCH_DIR / "cache"
ANALYSIS_DIR = REPO_ROOT / "analysis"
WIKI_CACHE_PATH = ANALYSIS_DIR / "ka_wiki_wikidata_cache.json"

MODELS = [
    "elevenlabs_scribe_v3",
    "elevenlabs_scribe_v2",
    "gigaam_multilingual_v2",
    "tinyasr_ka",
    "lukab_fastconformer_ka",
    "nvidia_fastconformer_ka",
    "lukab_omniasr_ctc_1b",
    "mms_1b_all",
    "omniasr_ctc_300m",
    "xlsr_georgian_m3hrdadfi",
]

DISPLAY_NAMES = {
    "elevenlabs_scribe_v3": "ElevenLabs Scribe v3",
    "elevenlabs_scribe_v2": "ElevenLabs Scribe v2",
    "gigaam_multilingual_v2": "GigaAM Multilingual v2",
    "tinyasr_ka": "TinyASR-ka",
    "lukab_fastconformer_ka": "lukab FastConformer-ka",
    "nvidia_fastconformer_ka": "NVIDIA FastConformer-ka",
    "lukab_omniasr_ctc_1b": "lukab OmniASR CTC 1B",
    "mms_1b_all": "Meta MMS-1B-all",
    "omniasr_ctc_300m": "OmniASR CTC 300M",
    "xlsr_georgian_m3hrdadfi": "XLSR-53 Georgian",
}

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42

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
            continue
        if unicodedata.category(ch)[0] in ("P", "S", "C"):
            continue
        out.append(ch)
    return _MULTI_SPACE_RE.sub(" ", "".join(out)).strip()

# --- Deterministic number / date recognizer ---
_CASE_SUF = r"(?:ი|ია|მა|ს|ის|ისა|ით|ად|ზე|ში|მდე|ამდე|დან|იდან|თან|ობით|ჯერ|ედ|ებად|ე|ემ|ეს|ეთ)?"

# Exact Georgian cardinal, vigesimal, teen, hundred, thousand, million, ordinal, and month forms
_KA_NUMBER_RE = re.compile(
    r"^(?:"
    r"ნოლ|ნულ|"
    r"ერთ|ორ|სამ|ოთხ|ხუთ|ექვს|შვიდ|რვა|ცხრა|"
    r"ათ|თერთმეტ|თორმეტ|ცამეტ|თოთხმეტ|თხუთმეტ|თექვსმეტ|ჩვიდმეტ|თვრამეტ|ცხრამეტ|"
    r"(?:ოც|ორმოც|სამოც|ოთხმოც)(?:და(?:ერთ|ორ|სამ|ოთხ|ხუთ|ექვს|შვიდ|რვა|ცხრა|ათ|თერთმეტ|თორმეტ|ცამეტ|თოთხმეტ|თხუთმეტ|თექვსმეტ|ჩვიდმეტ|თვრამეტ|ცხრამეტ))?|"
    r"(?:ორ|სამ|ოთხ|ხუთ|ექვს|შვიდ|რვა|ცხრა)ას|ასი|ასმა|ასს|ასამდე|"
    r"ათას|მილიონ|მილიარდ|ტრილიონ|"
    r"პირველ|მეორ|მესამ|მეოთხ|მეხუთ|მეექვს|მეშვიდ|მერვ|მეცხრ|მეათ|"
    r"მეთერთმეტ|მეთორმეტ|მეცამეტ|მეთოთხმეტ|მეთხუთმეტ|მეთექვსმეტ|მეჩვიდმეტ|მეთვრამეტ|მეცხრამეტ|"
    r"მეოც|მეორმოც|მესამოც|მეოთხმოც|მეას|"
    r"იანვარ|იანვრ|თებერვალ|თებერვლ|მარტ|აპრილ|მაის|ივნის|ივლის|აგვისტო|სექტემბერ|სექტემბრ|ოქტომბერ|ოქტომბრ|ნოემბერ|ნოემბრ|დეკემბერ|დეკემბრ"
    r")" + _CASE_SUF + r"$"
)

# Exclude a tiny list of non-numeric Georgian words that happen to collide with short stems + case suffix
_KA_NUM_EXCLUDE = {
    "ერთად", "მარტო", "მარტი",  # wait: მარტი is March! Only exclude მარტო ("alone"), ერთად ("together")
    "ორთ", "სამად", "ასად", "ათად",
}
_KA_NUM_EXCLUDE.discard("მარტი")

# --- Deterministic proper-name classifier via frozen ka.wikipedia + Wikidata cache ---
SUFFIXES = [
    "ებისთვის", "ებისგან", "ებისა", "ებმა", "ების", "ებით", "ებად", "ებში", "ებზე", "ებთან", "ებამდე", "ებს", "ები",
    "ისთვის", "ისგან", "ისაკენ", "ისა", "ამდე", "იდან", "დან", "თან", "ში", "ზე", "ით", "ად", "მა", "ის", "ს", "მ", "თ",
]

# Standard Georgian closed-class function words (pronouns, conjunctions, adverbs, determiners)
KA_CLOSED_CLASS = {
    "ისინი", "ისე", "ისეთ", "ისეთი", "ისეთმა", "ისეთს", "ისეთის",
    "ასე", "ასევე", "ასეთი", "მას", "მათ", "მათი", "ჩვენ", "ჩვენი", "თქვენ",
    "რომელიც", "როგორც", "როდესაც", "რადგან", "თუმცა", "მაგრამ", "ყველა", "ზოგი",
    "მალე", "მანამ", "სანამ", "დიდი", "დიდმა", "დიდს", "დიდის", "დიდად",
    "დილა", "დილით", "დილის", "დროს", "დროის", "დონე", "დონის",
}

NE_DESC_POS = re.compile(
    r"\b(city|town|village|capital|country|sovereign state|federal state|state of|province|region|continent|"
    r"island|archipelago|river|mountain|volcano|lake|sea|ocean|bay|strait|peninsula|desert|forest|"
    r"national park|park|municipality|county|district|territory|oblast|autonomous|empire|kingdom|republic|"
    r"dynasty|civilization|tribe|ethnic group|nationality|language|dialect|human|politician|president|"
    r"prime minister|monarch|king|queen|emperor|scientist|physicist|chemist|biologist|mathematician|"
    r"writer|author|poet|philosopher|artist|painter|composer|musician|singer|actor|actress|director|"
    r"athlete|footballer|player|general|explorer|inventor|architect|economist|historian|journalist|"
    r"astronomer|family name|given name|surname|organization|organisation|agency|company|corporation|"
    r"enterprise|bank|airline|university|college|institute|museum|political party|team|club|band|"
    r"rock band|newspaper|magazine|journal|software|operating system|website|planet|dwarf planet|moon|"
    r"natural satellite|star|constellation|galaxy|spacecraft|telescope|war|battle|treaty|agreement|"
    r"convention|olympics|championship|award|prize|deity|god|goddess|mythological|church|temple|palace|"
    r"monument|pyramid|bridge|airport|stadium|canal|railway|highway|federation|union|gulf)\b",
    re.I,
)

NE_DESC_NEG = re.compile(
    r"\b(wikimedia disambiguation|disambiguation page|genus of|species of|family of|order of|class of|"
    r"phylum of|taxon|chemical element|chemical compound|unit of|SI unit|calendar month|day of the week|"
    r"natural number|integer|color|colour|musical instrument|clothing|garment|food|dish|fruit|vegetable|"
    r"beverage|disease|medical condition|anatomical|organ of|profession|occupation|field of study|"
    r"academic discipline|branch of|sport|game|type of|form of|concept|phenomenon|process|activity|"
    r"emotion|feeling|quality|property|material|substance|mineral|metal|rock|plant|animal|bird|fish|"
    r"insect|mammal|reptile|fungus|bacterium|virus|letter of|punctuation|grammatical|part of speech)\b",
    re.I,
)

def build_proper_name_map(wiki_cache: dict) -> dict[str, dict]:
    tok_to_cands = wiki_cache["tok_to_cands"]
    title_to_wiki = wiki_cache["title_to_wiki"]
    qid_info = wiki_cache["qid_info"]
    proper_map = {}

    for tok, cands in tok_to_cands.items():
        if tok in KA_CLOSED_CLASS:
            continue
        # Block if ANY candidate matches a lowercase common noun on Wikidata
        hit_common = False
        for c in cands:
            w = title_to_wiki.get(c)
            if not w:
                continue
            info = qid_info.get(w["qid"], {})
            lbl = info.get("en_label", "")
            if lbl and lbl[0].islower():
                hit_common = True
                break
        if hit_common:
            continue

        ordered = [tok]
        for suf in SUFFIXES:
            if tok.endswith(suf) and len(tok) - len(suf) >= 2:
                stem = tok[:-len(suf)]
                if stem[-1] not in "იაეოუ":
                    ordered.append(stem + "ი")
                if stem[-1] in "აეოუი":
                    ordered.append(stem)
                if suf in ("ის", "ით", "ისა", "ისგან", "ისთვის", "ამდე", "ში", "ზე", "დან", "თან"):
                    ordered.append(stem + "ა")
                if suf in ("ის", "ით"):
                    ordered.append(stem + "ე")

        for c in ordered:
            w = title_to_wiki.get(c)
            if not w:
                continue
            info = qid_info.get(w["qid"], {})
            lbl = info.get("en_label", "")
            desc = info.get("en_desc", "")
            if lbl and lbl[0].isupper() and not NE_DESC_NEG.search(desc) and NE_DESC_POS.search(desc):
                proper_map[tok] = {
                    "matched_title": c,
                    "qid": w["qid"],
                    "en_label": lbl,
                    "en_desc": desc,
                }
                break
    return proper_map

def classify_token(tok: str, proper_map: dict[str, dict]) -> str:
    if re.search(r"[a-z]", tok):
        return "latin_term"
    if re.search(r"[0-9]", tok):
        return "number"
    if tok not in _KA_NUM_EXCLUDE and _KA_NUMBER_RE.match(tok):
        return "number"
    if tok in proper_map:
        return "proper_name"
    return "other"

# --- Exact Levenshtein word alignment ---
def align_tokens(ref: list[str], hyp: list[str]) -> tuple[list[tuple[str, int, str | None]], int]:
    """Return (per-ref-token alignment [(op, ref_idx, aligned_hyp_tok_or_None)], total_edits).
    op is 'equal', 'sub', or 'del'. Total edits includes insertions.
    """
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ri = ref[i - 1]
        row = dp[i]
        prev = dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            a = prev[j - 1] + cost
            b = prev[j] + 1
            c = row[j - 1] + 1
            row[j] = a if (a <= b and a <= c) else (b if b <= c else c)

    # Backtrack
    i, j = n, m
    ref_align: list[tuple[str, int, str | None]] = [None] * n  # type: ignore
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ref_align[i - 1] = ("equal", i - 1, hyp[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ref_align[i - 1] = ("sub", i - 1, hyp[j - 1])
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ref_align[i - 1] = ("del", i - 1, None)
            i -= 1
        else:
            j -= 1
    return ref_align, dp[n][m]

# --- Semantic number equivalence helper ---
# Map Georgian cardinal stems -> integer value (0..1000) for word->digit equivalence
_KA_WORD_TO_INT: dict[str, int] = {}
for _v in range(0, 100):
    _w = ka_numwords.under100(_v)
    _KA_WORD_TO_INT[_w] = _v
    if _w.endswith("ი") and len(_w) > 2:
        _KA_WORD_TO_INT[_w[:-1]] = _v
for _h in range(1, 10):
    _w = ka_numwords.under1000(_h * 100)
    _KA_WORD_TO_INT[_w] = _h * 100
_KA_WORD_TO_INT["ათასი"] = 1000
_KA_WORD_TO_INT["ათას"] = 1000

def num_token_semantic_hit(ref_tok: str, hyp_text: str, hyp_toks: list[str]) -> bool:
    """Return True if a mismatched reference number token appears in hyp in an equivalent form
    (e.g., digits <-> Georgian number words, or same numeric stem with different case suffix).
    """
    # Case 1: ref is a pure integer digit string (e.g. "100", "1966", "5")
    if ref_tok.isdigit():
        val = int(ref_tok)
        if ref_tok in hyp_toks:
            return True
        if 0 <= val <= 999999:
            words = ka_numwords.cardinal(val)
            if words in hyp_text:
                return True
            # Also accept bare stem of the final word (e.g. "ჩვიდმეტ" for "ჩვიდმეტი")
            w_parts = words.split()
            if len(w_parts) == 1 and w_parts[0].endswith("ი") and len(w_parts[0]) > 2:
                stem = w_parts[0][:-1]
                if any(ht.startswith(stem) for ht in hyp_toks):
                    return True
            # For 4-digit years like 1966, speakers sometimes say "ათას ცხრაას სამოცდაექვს" + case suffix
            if len(w_parts) >= 2:
                prefix = " ".join(w_parts[:-1])
                last_stem = w_parts[-1][:-1] if (w_parts[-1].endswith("ი") and len(w_parts[-1]) > 2) else w_parts[-1]
                if prefix in hyp_text and any(ht.startswith(last_stem) for ht in hyp_toks):
                    return True
        return False

    # Case 2: ref is a Georgian number word -> check if digit form appears in hyp
    for suf in ("", "ი", "მა", "ს", "ის", "ით", "ად", "ზე", "ში", "ამდე", "მდე"):
        base = ref_tok[:-len(suf)] if (suf and ref_tok.endswith(suf)) else ref_tok
        if base in _KA_WORD_TO_INT:
            if str(_KA_WORD_TO_INT[base]) in hyp_toks:
                return True
        if (base + "ი") in _KA_WORD_TO_INT:
            if str(_KA_WORD_TO_INT[base + "ი"]) in hyp_toks:
                return True
    return False

def cluster_bootstrap_rate(
    clip_errs: np.ndarray,
    clip_refs: np.ndarray,
    cluster_ids: list[str],
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    keys = sorted(set(cluster_ids))
    k_idx = {k: i for i, k in enumerate(keys)}
    K = len(keys)
    c_err = np.zeros(K, dtype=np.int64)
    c_ref = np.zeros(K, dtype=np.int64)
    for i, cid in enumerate(cluster_ids):
        j = k_idx[cid]
        c_err[j] += clip_errs[i]
        c_ref[j] += clip_refs[i]
    total_ref = int(c_ref.sum())
    rate = float(c_err.sum() / total_ref) if total_ref > 0 else 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, K, size=(n_resamples, K))
    denom = c_ref[idx].sum(axis=1)
    boot = np.where(denom > 0, c_err[idx].sum(axis=1) / np.maximum(denom, 1), 0.0)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(rate, 6), round(float(lo), 6), round(float(hi), 6)

def main():
    wiki_cache = json.loads(WIKI_CACHE_PATH.read_text(encoding="utf-8"))
    proper_map = build_proper_name_map(wiki_cache)

    manifest = [json.loads(line) for line in MANIFEST_PATH.open(encoding="utf-8")]
    cluster_ids = [str(r["fleurs_id"]) for r in manifest]

    # Annotate all 979 clips
    ref_tokens_list = []
    ref_classes_list = []
    class_counts_979 = Counter()
    unique_by_class = defaultdict(set)

    for r in manifest:
        toks = normalize_text(r["reference"]).split()
        clss = [classify_token(t, proper_map) for t in toks]
        ref_tokens_list.append(toks)
        ref_classes_list.append(clss)
        for t, c in zip(toks, clss):
            class_counts_979[c] += 1
            unique_by_class[c].add(t)

    print("=== Critical-Token Annotation Summary (FLEURS ka_ge, 979 clips, 350 clusters) ===")
    total_toks = sum(class_counts_979.values())
    for c in ("number", "proper_name", "latin_term", "other"):
        n = class_counts_979[c]
        print(f"  {c:12s}: {n:5d} tokens ({100*n/total_toks:5.2f}%), {len(unique_by_class[c]):4d} unique types")
    crit_total = class_counts_979["number"] + class_counts_979["proper_name"] + class_counts_979["latin_term"]
    print(f"  {'ALL_CRITICAL':12s}: {crit_total:5d} tokens ({100*crit_total/total_toks:5.2f}%)")

    # Score all 10 models
    classes = ["number", "proper_name", "latin_term", "other", "critical"]
    model_results = {}

    for model in MODELS:
        cache_path = CACHE_DIR / f"{model}.jsonl"
        hyp_by_id = {}
        with cache_path.open(encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                hyp_by_id[str(obj["id"])] = obj.get("hypothesis", obj.get("text", ""))

        n = len(manifest)
        wer_err = np.zeros(n, dtype=np.int64)
        wer_ref = np.zeros(n, dtype=np.int64)

        strict_err = {c: np.zeros(n, dtype=np.int64) for c in classes}
        sem_err = {c: np.zeros(n, dtype=np.int64) for c in classes}
        cls_ref = {c: np.zeros(n, dtype=np.int64) for c in classes}

        for i, r in enumerate(manifest):
            rtoks = ref_tokens_list[i]
            rclss = ref_classes_list[i]
            htext = normalize_text(hyp_by_id.get(str(r["id"]), ""))
            htoks = htext.split()
            align, total_edits = align_tokens(rtoks, htoks)
            wer_err[i] = total_edits
            wer_ref[i] = len(rtoks)

            for (op, ridx, _ht), tok, cls in zip(align, rtoks, rclss):
                cls_ref[cls][i] += 1
                is_crit = cls in ("number", "proper_name", "latin_term")
                if is_crit:
                    cls_ref["critical"][i] += 1
                is_err_strict = (op != "equal")
                is_err_sem = is_err_strict
                if is_err_strict and cls == "number":
                    if num_token_semantic_hit(tok, htext, htoks):
                        is_err_sem = False
                if is_err_strict:
                    strict_err[cls][i] += 1
                    if is_crit:
                        strict_err["critical"][i] += 1
                if is_err_sem:
                    sem_err[cls][i] += 1
                    if is_crit:
                        sem_err["critical"][i] += 1

        wer_r, wer_lo, wer_hi = cluster_bootstrap_rate(wer_err, wer_ref, cluster_ids)
        m_out: dict[str, Any] = {
            "model": model,
            "display_name": DISPLAY_NAMES[model],
            "wer": {"rate": wer_r, "ci_low": wer_lo, "ci_high": wer_hi},
            "strict": {},
            "semantic": {},
        }
        for c in classes:
            r_s, lo_s, hi_s = cluster_bootstrap_rate(strict_err[c], cls_ref[c], cluster_ids)
            r_m, lo_m, hi_m = cluster_bootstrap_rate(sem_err[c], cls_ref[c], cluster_ids)
            m_out["strict"][c] = {
                "rate": r_s, "ci_low": lo_s, "ci_high": hi_s,
                "errors": int(strict_err[c].sum()), "total": int(cls_ref[c].sum()),
            }
            m_out["semantic"][c] = {
                "rate": r_m, "ci_low": lo_m, "ci_high": hi_m,
                "errors": int(sem_err[c].sum()), "total": int(cls_ref[c].sum()),
            }
        model_results[model] = m_out

    print("\n=== Per-Model Results (Strict Mode, 95% 350-cluster CI) ===")
    hdr = f"{'Model':24s} | {'WER':>7s} | {'Critical':>15s} | {'Numbers(S)':>15s} | {'Numbers(M)':>15s} | {'Names':>15s} | {'Latin':>15s} | {'Other':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for m in MODELS:
        d = model_results[m]
        def fmt(x): return f"{100*x['rate']:5.1f}%[{100*x['ci_low']:4.1f}-{100*x['ci_high']:4.1f}]"
        print(
            f"{d['display_name']:24s} | {100*d['wer']['rate']:6.2f}% | "
            f"{fmt(d['strict']['critical']):>15s} | "
            f"{fmt(d['strict']['number']):>15s} | "
            f"{fmt(d['semantic']['number']):>15s} | "
            f"{fmt(d['strict']['proper_name']):>15s} | "
            f"{fmt(d['strict']['latin_term']):>15s} | "
            f"{100*d['strict']['other']['rate']:6.2f}%"
        )

    # Stratified 40-token sample for manual spot-check (unique sentence occurrences, deterministic seed=42)
    seen_sent = set()
    by_class_occ = defaultdict(list)
    for i, r in enumerate(manifest):
        fid = str(r["fleurs_id"])
        if fid in seen_sent:
            continue
        seen_sent.add(fid)
        for tok, cls in zip(ref_tokens_list[i], ref_classes_list[i]):
            meta = proper_map.get(tok, {}) if cls == "proper_name" else {}
            by_class_occ[cls].append({
                "fleurs_id": fid,
                "token": tok,
                "class": cls,
                "en_label": meta.get("en_label", ""),
                "sentence": r["reference"],
            })

    rng = random.Random(42)
    spot_sample = []
    # 15 proper_name, 12 number, 6 latin_term, 7 other = 40 total
    for cls, k in [("proper_name", 15), ("number", 12), ("latin_term", 6), ("other", 7)]:
        pool = by_class_occ[cls]
        spot_sample.extend(rng.sample(pool, min(k, len(pool))))

    # Pick 20 rich sentences (most numbers + proper names) for Step 3 error propagation
    sent_richness = []
    seen_sent2 = set()
    for i, r in enumerate(manifest):
        fid = str(r["fleurs_id"])
        if fid in seen_sent2:
            continue
        seen_sent2.add(fid)
        n_num = sum(1 for c in ref_classes_list[i] if c == "number")
        n_pn = sum(1 for c in ref_classes_list[i] if c == "proper_name")
        n_lat = sum(1 for c in ref_classes_list[i] if c == "latin_term")
        if n_num >= 1 and (n_pn >= 1 or n_lat >= 1 or n_num >= 2):
            sent_richness.append((n_num * 2 + n_pn * 2 + n_lat, n_num, n_pn, n_lat, i, r))
    sent_richness.sort(key=lambda x: (-x[0], int(x[5]["fleurs_id"])))
    top20 = sent_richness[:20]

    # Load hypotheses for Scribe v3, GigaAM, TinyASR for those 20 clips
    prop_models = ["elevenlabs_scribe_v3", "gigaam_multilingual_v2", "tinyasr_ka"]
    prop_hyps = {}
    for pm in prop_models:
        d = {}
        with (CACHE_DIR / f"{pm}.jsonl").open(encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                d[str(obj["id"])] = obj.get("hypothesis", obj.get("text", ""))
        prop_hyps[pm] = d

    prop_20 = []
    for score, n_num, n_pn, n_lat, idx, r in top20:
        cid = str(r["id"])
        prop_20.append({
            "clip_id": cid,
            "fleurs_id": str(r["fleurs_id"]),
            "n_num": n_num, "n_pn": n_pn, "n_lat": n_lat,
            "reference": r["reference"],
            "critical_tokens": [
                {"token": t, "class": c}
                for t, c in zip(ref_tokens_list[idx], ref_classes_list[idx])
                if c != "other"
            ],
            "hypotheses": {pm: prop_hyps[pm].get(cid, "") for pm in prop_models},
        })

    out = {
        "dataset": "FLEURS ka_ge test (979 clips, 350 sentence clusters)",
        "cv_spontaneous_included": False,
        "annotation_counts_979": dict(class_counts_979),
        "annotation_unique_types": {k: len(v) for k, v in unique_by_class.items()},
        "models": model_results,
        "spot_check_40": spot_sample,
        "propagation_20": prop_20,
    }
    (ANALYSIS_DIR / "error_cost_raw.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {ANALYSIS_DIR / 'error_cost_raw.json'}")

if __name__ == "__main__":
    main()

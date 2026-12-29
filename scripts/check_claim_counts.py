#!/usr/bin/env python3
"""Fail if survey counts in copy, data, reports, or decks disagree with claims_count.json."""
import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gen_claims_count import load, ROOT

SKIP_DIRS = {
    "lit_review", "raw", "commercial_live", "venv", ".venv", "__pycache__", ".git",
    "enterprise_raw", "georgia_impact_raw", "cost_map_live", "node_modules",
}
SKIP_FILES = {"scripts/check_claim_counts.py", "analysis/ka_wiki_wikidata_cache.json"}
EXTS = {".md", ".json", ".py", ".html"}

WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20,
    "ერთი": 1, "ორი": 2, "სამი": 3, "ოთხი": 4, "ხუთი": 5,
    "თოთხმეტი": 14, "თხუთმეტი": 15,
}
KA_FROM = {"ერთიდან": 1, "ორიდან": 2, "სამიდან": 3, "ოთხიდან": 4,
           "ხუთიდან": 5, "თოთხმეტიდან": 14, "თხუთმეტიდან": 15}
KA_WORDS = "|".join(k for k in WORDS if re.search("[ა-ჰ]", k))
EN_WORDS = "|".join(sorted((k for k in WORDS if k.isascii()), key=len, reverse=True))
N = r"(?<![\w.,])(?:\d+|" + EN_WORDS + r")(?![\w%]|[.,]\d)"
KN = r"(?<![\w.,-])(?:\d+|" + KA_WORDS + r")"

TOOL = r"(?:tools?|note[- ]?takers?|notepads?|meeting\s+platforms?|platforms?|meeting\s+apps?|note[- ]taking\s+apps?)"
MOD = r"(?:AI|meeting|surveyed|checked|popular|leading|major|other|remaining|international|ready-made)"
KT = r"(?:ხელსაწყო|ინსტრუმენტ|აპლიკაცი|სერვის|პლატფორმ)\w*"
KM = r"(?:AI|შემოწმებული|გამოკითხული|ჩანაწერების|ჩასაწერი|შეხვედრების|პოპულარული|სხვა)"

RATIO = re.compile(rf"(?P<a>{N})\s*(?:out\s+of|of|/)\s*(?:the\s+|all\s+|our\s+)?(?P<b>{N})(?:\s+(?P<tail>(?:{MOD}\s+)*{TOOL})\b)?", re.I)
OF_TOTAL = re.compile(rf"\b(?:of|out\s+of|among)\s+(?:the\s+|all\s+|our\s+)?(?P<b>{N})\s+(?:{MOD}\s+)*{TOOL}\b", re.I)
TOTAL = re.compile(rf"(?P<n>{N})[\s-]+(?:{MOD}[\s-]+)*(?P<tool>{TOOL})\b", re.I)
KA_RATIO = re.compile(
    rf"(?:(?P<b1>{KN})\s*(?:(?:{KM})\s+)*(?:(?P<tool>{KT})\s*)?[- ]?დან"
    rf"|(?P<b2>{'|'.join(KA_FROM)}))\s*[,:]?\s*(?:მხოლოდ\s+|სულ\s+)?(?P<a>\d+|{KA_WORDS})(?!\d)", re.I)
KA_REVERSE = re.compile(rf"(?P<a>\d+)\s+(?:{KT}\s+)?(?P<b>\d+)\s*[- ]?(?:{KT}\s*)?დან", re.I)
KA_TOTAL = re.compile(rf"(?P<n>{KN})\s+(?:{KM}\s+)*(?P<tool>{KT})", re.I)

ACTION = re.compile(
    r"(?P<skip>\b(?:skip\w*|lack\w*|omit\w*|unsupported|no\s+Georgian)\b"
    r"|\b(?:do\s+not|don't|does\s+not|doesn't|cannot|can't|never)\s+(?:\w+\s+){0,2}(?:list\w*|support\w*|transcrib\w*|produce\w*)"
    r"|გამოტოვ\w*|არ\s+(?:ასახელ\w*|უჭერ\w*|შეიცავ\w*|აქვ\w*))"
    r"|(?P<list>\b(?:list\w*|support\w*|includ\w*|offer\w*|transcrib\w*)\b"
    r"|ასახელ\w*|უჭერ\w*|ჩამოთვლ\w*|შეიცავ\w*)", re.I)
SURVEY = re.compile(
    r"note[- ]?takers?|notepads?|meeting\s+(?:tools?|platforms?)|"
    r"skip\w*\s+Georgian|list\w*\s+Georgian|survey\w*|" + KT, re.I)

def num(s):
    s = s.lower()
    if s.isdigit():
        return int(s)
    return KA_FROM.get(s, WORDS.get(s))

def direction(text):
    m = ACTION.search(text)
    if not m:
        return None
    return "skip_georgian" if m.lastgroup == "skip" else "list_georgian"

def preceding_direction(text):
    t = text[-100:]
    if re.search(r"(?:\bNo\b|skip\w*|lack\w*|unsupported|გამოტოვ\w*)[^.;!?]{0,35}$", t, re.I):
        return "skip_georgian"
    if re.search(r"(?:\bYes\b|\blist\w*|\bsupport\w*)[^.;!?]{0,35}$", t, re.I):
        return "list_georgian"
    return None

def normalize(line):
    line = re.sub(r"data:[^\"'\s)]+", "", line)
    line = line.replace("\\n", " ")
    line = re.sub(r"<[^>]+>", " ", line)
    line = html.unescape(line)
    line = line.replace("**", "").replace("'", "'").replace(chr(96), "")
    return re.sub(r"[ \t]+", " ", line.replace("\u00a0", " ").replace("’", "'"))

def after_clause(line, end):
    t = line[end:end + 110]
    return re.split(r"[.!?;](?:\s|$)|,\s*(?:while|whereas|but)\b|\s+(?:while|whereas|but)\s+|ხოლო", t, maxsplit=1)[0]

def is_deck(rel):
    p = Path(rel)
    return (rel.startswith("deliverables/slides_src/") or rel.startswith("deliverables/new_slides/")
            or (bool(p.parts) and p.parts[0] == "deliverables" and ("deck" in p.name.lower())))

def discover(root):
    found = []
    for d, dirs, files in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in SKIP_DIRS and "backup" not in x.lower())
        for f in sorted(files):
            p = Path(d) / f
            rel = p.relative_to(root).as_posix()
            low = f.lower()
            if ".pre-" in low or ".bak" in low or "backup" in low or rel in SKIP_FILES:
                continue
            if p.suffix in EXTS:
                found.append(p)
    return found

def scan_text(text, c):
    clean = [normalize(x) for x in text.splitlines()]
    failures = []
    checked = 0
    # Join wrapped prose within paragraphs while retaining each original line number.
    for i, line in enumerate(clean):
        if not line.strip():
            continue
        used = []

        def check(start, end, values):
            nonlocal checked
            if any(not (end <= s or start >= e) for s, e in used):
                return
            used.append((start, end))
            checked += 1
            bad = [f"{key} is {value}, expected {c[key]}" for key, value in values if value != c[key]]
            if bad:
                snippet = line[max(0, start-65):min(len(line), end+85)].strip()
                failures.append((i+1, line[start:end].strip(), "; ".join(bad), snippet))

        def ratio(start, end, a, b):
            before = re.split(r"[.!?;]\s+", line[max(0, start-120):start])[-1]
            after = after_clause(line, end)
            d = direction(after)
            previous = preceding_direction(before)
            # For a parenthetical count, the preceding clause determines the meaning:
            # "skip Georgian (11 of 15), and the few that list it ..."
            if previous and (before.rstrip().endswith("(") or not d):
                d = previous
            prev = clean[i-1] if i else ""
            if not d and len(line.strip()) < 180:
                d = preceding_direction(prev)
            vals = [("tools_surveyed", b)]
            if d:
                vals.append((d, a))
            elif a not in (c["list_georgian"], c["skip_georgian"]):
                vals.append(("skip_georgian", a))
            check(start, end, vals)

        for m in RATIO.finditer(line):
            a, b = num(m["a"]), num(m["b"])
            before = re.split(r"[.!?;]\s+", line[max(0, m.start()-100):m.start()])[-1]
            after = after_clause(line, m.end())
            local = before + " " + m[0] + " " + after
            prev = clean[i-1] if i else ""
            # Separate subset: Teams, Meet and Zoom are a subset of the survey.
            if re.search(r"\b(?:big|major)\s+meeting\s+tools", m[0] + " " + line[m.end():m.end()+35], re.I):
                used.append(m.span())
                continue
            if re.match(r"\s*(?:models?|clips?|utterances?|sentences?|languages?|hours?|datasets?|capabilities|episodes?|windows?)\b",
                        line[m.end():], re.I):
                continue
            survey = bool(SURVEY.search(local))
            if not survey and len(line.strip()) < 180 and SURVEY.search(prev):
                survey = True
            if not survey and re.search(r"Georgian|ქართულ", local, re.I):
                survey = bool(ACTION.search(local) or m["tail"])
            if not survey and re.search(r"(?:\bNo|\bYes)\s*\(\s*$", before, re.I):
                survey = bool(re.search(r"Georgian|ქართულ", local, re.I))
            if "/" in m[0] and not m["tail"]:
                survey = bool(re.search(r"note[- ]?takers?|notepads?|meeting\s+tools|ხელსაწყო|skip\w*\s+Georgian", local, re.I))
            if survey:
                ratio(m.start(), m.end(), a, b)

        for m in OF_TOTAL.finditer(line):
            bpos = m.start("b")
            if any(s <= bpos < e for s, e in used):
                continue
            context = line[max(0, m.start()-60):m.end()+140]
            if SURVEY.search(context) or re.search(r"Georgian|checked|survey", context, re.I):
                rest = after_clause(line, m.end())
                key = "tools_surveyed"
                if re.match(r"\s*(?:that|which|who)\s+", rest, re.I):
                    key = direction(rest) or key
                check(m.start(), m.end(), [(key, num(m["b"]))])

        for m in TOTAL.finditer(line):
            n = num(m["n"])
            before = re.split(r"[.!?;]\s+", line[max(0, m.start()-90):m.start()])[-1]
            rest = after_clause(line, m.end())
            direct = re.split(r",|\s+and\s+\d", rest, maxsplit=1)[0]
            local = before + " " + m[0] + " " + direct
            if re.search(r"\b(?:big|major)\b", m[0], re.I):
                continue
            if not re.search(r"Georgian|note[- ]?takers?|notepads?|meeting|survey|comparison|table\s+covers|vendors\s+promise", local, re.I):
                # Plain statements such as "We checked N tools."
                if not (re.search(r"\b(?:checked|surveyed|reviewed|examined)\s*$", before, re.I)
                        and m["tool"].lower().startswith("tool")):
                    continue
            if m["tool"].lower() in ("platform", "platforms") and not re.search(r"meeting|survey", m[0]+before, re.I):
                continue
            # A count followed directly by an action describes a subset.
            act = ACTION.search(direct)
            d = None
            if act and re.fullmatch(
                r"\s*(?:(?:that|which|who|still|also|currently|now|mostly|only|do|not)\s*)*",
                direct[:act.start()], re.I):
                d = direction(direct[act.start():])
            if d:
                check(m.start(), m.end(), [(d, n)])
            else:
                total_context = re.search(
                    r"check\w*|survey\w*|across|covers?|cover|comparison|promise|reviewed|audit|among|all",
                    local, re.I)
                bracketed = before.rstrip().endswith("(")
                if total_context or bracketed or n in (14, c["tools_surveyed"]):
                    check(m.start(), m.end(), [("tools_surveyed", n)])

        for pat in (KA_RATIO, KA_REVERSE):
            for m in pat.finditer(line):
                g = m.groupdict()
                bs = g.get("b") or g.get("b1") or g.get("b2")
                if not bs:
                    continue
                local = line[max(0, m.start()-70):m.end()+100]
                if re.search(KT + r"|ქართულს|note[- ]?taker|notepad", local, re.I):
                    if re.search(r"მოდელ", m[0]):
                        continue
                    ratio(m.start(), m.end(), num(m["a"]), num(bs))

        for m in KA_TOTAL.finditer(line):
            n = num(m["n"])
            before = line[max(0, m.start()-80):m.start()]
            direct = re.split(r",|ხოლო", after_clause(line, m.end()), maxsplit=1)[0][:70]
            if not re.search(r"ქართ|შემოწმ|შევამოწმ|ამოწმ|გამოკითხ|AI|ჩანაწერ|შეხვედ", before+m[0]+direct):
                continue
            d = direction(direct)
            if d:
                check(m.start(), m.end(), [(d, n)])
            elif n in (14, c["tools_surveyed"]) or re.search(r"შევამოწმ|შემოწმ|მოიცავს|სულ", before+m[0]+direct):
                check(m.start(), m.end(), [("tools_surveyed", n)])

    return failures, checked

def field_checks(obj, c, path=""):
    errors = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            where = f"{path}.{k}" if path else k
            if k in ("tools_surveyed", "list_georgian", "skip_georgian"):
                if isinstance(v, bool) or not isinstance(v, int) or v != c[k]:
                    errors.append(f"{where} is {v!r}, expected {c[k]}")
            elif isinstance(v, (dict, list)):
                errors.extend(field_checks(v, c, where))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            errors.extend(field_checks(v, c, f"{path}[{i}]"))
    return errors

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--defer-deck", action="store_true",
                    help="report deck mismatches as pending without failing")
    ap.add_argument("--exclude-deck", action="store_true",
                    help="skip deck files; the deck builder should use its own check")
    ap.add_argument("files", nargs="*", type=Path)
    args = ap.parse_args()
    root = args.root.resolve()
    try:
        c = load(root)
    except (OSError, ValueError, KeyError) as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1

    files = [p.resolve() for p in args.files] if args.files else discover(root)
    failed = pending = checks = scanned = 0

    def report(rel, message):
        nonlocal failed, pending
        if args.defer_deck and is_deck(rel):
            pending += 1
            print(f"PENDING (deck): {rel}{message}")
        else:
            failed += 1
            print(f"FAIL: {rel}{message}")

    for p in files:
        try:
            rel = p.relative_to(root).as_posix()
        except ValueError:
            rel = str(p)
        if args.exclude_deck and is_deck(rel):
            continue
        scanned += 1
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as e:
            report(rel, f": cannot read file: {e}")
            continue

        if p.suffix == ".json":
            try:
                d = json.loads(text)
            except ValueError as e:
                report(rel, f": invalid JSON: {e}")
                continue
            for err in field_checks(d, c):
                report(rel, ": " + err)
            if rel == "research_page_data.json":
                for k in ("tools_surveyed", "list_georgian", "skip_georgian"):
                    if k not in d:
                        report(rel, f": missing field {k}")
                if d.get("claims_count") != c:
                    report(rel, ": embedded claims_count differs from claims_count.json")
                if d.get("claims_count_file") != "claims_count.json":
                    report(rel, ": claims_count_file must point to claims_count.json")
            # Decode JSON escapes while preserving line numbers for prose.
            text = re.sub(r"\\u([0-9a-fA-F]{4})",
                          lambda m: chr(int(m.group(1), 16)) if not 0xD800 <= int(m.group(1), 16) <= 0xDFFF else m.group(0), text)

        issues, count = scan_text(text, c)
        checks += count
        for line, phrase, reason, snippet in issues:
            report(rel, f':{line}: "{phrase}": {reason} | {snippet}')

    if not scanned:
        print("FAIL: no files to scan", file=sys.stderr)
        return 1
    summary = (f"{c['skip_georgian']} of {c['tools_surveyed']} skip Georgian; "
               f"{c['list_georgian']} list Georgian. Scanned {scanned} files, checked {checks} survey phrases.")
    if failed:
        print(f"FAIL: {failed} mismatch(es); {pending} deferred deck mismatch(es). {summary}")
        return 1
    print(f"PASS: 0 mismatches; {pending} deferred deck mismatch(es). {summary}")
    return 0

if __name__ == "__main__":
    sys.exit(main())

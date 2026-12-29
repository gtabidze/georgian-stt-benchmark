# What an Error Actually Costs: Critical-Token & Error-Propagation Analysis

**Dataset:** FLEURS `ka_ge` test (979 clips, 350 sentence clusters, 17,085 normalized reference tokens). Common Voice Spontaneous Georgian was not yet available when this analysis ran; all results below are on FLEURS `ka_ge` only.
**Disclosure:** Brano uses ElevenLabs Scribe in its transcription pipeline. This is an open, reproducible Georgian STT benchmark; every script, cache, annotation table, and bootstrap CI is stored in the repository.

---

## Executive Summary

Word Error Rate (WER) treats every mistake equally: dropping a filler particle counts the same as turning `800,000` into `8,000` or deleting the year `2011`. A meeting note-taker does not care equally about every word; it lives or dies on **critical tokens** — numbers, dates, proper names, and English/Latin-script terms — which make up just **7.51%** of the corpus (1,283 of 17,085 tokens).

When we separate critical tokens from ordinary Georgian words, the apparent tie at the top of the WER leaderboard breaks apart:

1. **Overall WER hides a 2.2× gap on critical tokens between tied leaders.** GigaAM Multilingual v2 (8.46% WER [7.5–9.4%]) and ElevenLabs Scribe v3 (7.21% WER [6.5–7.9%]) have overlapping WER confidence intervals and GigaAM is slightly lower on ordinary Georgian words (5.25% vs 5.96%). Yet on **strict critical tokens**, GigaAM's error rate is **33.2% [28.4–37.9%]** — more than double Scribe v3's **15.4% [12.1–18.9%]** (non-overlapping CIs).
2. **The gap survives even when number formatting is forgiven.** In **semantic mode** (crediting Georgian number words like `ასი` as equivalent to `100`), Scribe v3 (13.6% [10.4–17.0%]) and Scribe v2 (14.8% [11.6–18.3%]) tie for Tier 1, while GigaAM sits at **22.5% [18.4–26.7%]** — still non-overlapping. GigaAM still has **27.5%** semantic number error (deleted/garbled years) vs Scribe v3's **15.5%**, and **75.2%** Latin-term error vs **41.9%**.
3. **Every open-weights model misses more than 2 in 5 critical tokens (strict).** TinyASR-ka (40.9%), lukab FastConformer (41.9%), NVIDIA FastConformer (42.4%), lukab OmniASR 1B (42.6%), and MMS-1B-all (42.2%) all tie in the 41–43% critical-token error band despite spanning 13.7% to 25.3% overall WER. Georgian-only CTC/Conformer models (lukab FastConformer, NVIDIA FastConformer, XLSR-53) score **100.0% error** on Latin-script terms because they have no Latin output vocabulary.
4. **Errors survive directly into meeting notes (exploratory, n=20).** Across 20 number- and name-rich FLEURS sentences (73 spoken critical facts), a general-purpose LLM summarizer following a fixed Brano-style prompt produced wrong or missing facts in **2/20 notes (2.7% of facts)** from Scribe v3, **8/20 notes (16.4% of facts)** from GigaAM v2, and **13/20 notes (34.2% of facts)** from TinyASR-ka.

---

## 1. Method: Deterministic Critical-Token Annotation

Every reference in `data/fleurs_ka_ge/manifest.jsonl` is normalized using the canonical `score.py` normalizer (NFC, lowercase, dash/slash to space, strip Unicode P/S/C). Each token is assigned deterministically to one of four mutually exclusive classes (script: `analysis/run_error_cost.py`):

1. **`latin_term` (129 tokens, 0.76%, 46 unique types):** Any token containing ASCII Latin letters `[a-z]` (e.g., `asus`, `eee`, `pc`, `80211n`, `gbp`, `tb`, `sie`, `aerosmith`).
2. **`number` (579 tokens, 3.39%, 121 unique types):** Any token containing ASCII digits `[0-9]` (excluding Latin-alphanumeric tokens already in `latin_term`), OR matching a deterministic Georgian cardinal/ordinal/multiplier grammar (0 to trillion, vigesimal compounds, inflected case forms, e.g. `ჩვიდმეტი`, `ოცდაათამდე`, `მეთერთმეტე`), OR Georgian calendar month names (`იანვარი`..`დეკემბერი` and case forms).
3. **`proper_name` (575 tokens, 3.37%, 163 unique types):** Because Georgian Mkhedruli script is unicameral (no uppercase letters), proper names cannot be detected by capitalization. Instead, each Georgian token (≥3 chars, excluding 39 closed-class Georgian function words) is morphologically lemmatized by stripping standard Georgian case/postposition suffixes and matched against a frozen lookup of `ka.wikipedia.org` article titles → Wikidata QIDs (`analysis/ka_wiki_wikidata_cache.json`, 743 QIDs). A token is labeled `proper_name` iff (a) no morphological candidate matches a lowercase common-noun English Wikidata label, and (b) its highest-priority candidate matches an uppercase English Wikidata label whose description belongs to a named-entity category (person, place, country, organization, language/nationality, celestial body, historical event/work) and not a common-noun/taxon/chemical/unit exclusion list.
4. **`other` (15,802 tokens, 92.49%, 3,382 unique types):** All remaining Georgian words.

### Manual 40-Token Spot-Check Precision Audit

A deterministic stratified sample of 40 unique-sentence token occurrences (seed=42: 15 `proper_name`, 12 `number`, 6 `latin_term`, 7 `other`) was manually inspected in full sentence context:

| Class | Audited | Correct | Precision | Notes |
|---|---:|---:|---:|---|
| `number` | 12 | 12 | **100.0%** | Digits, cardinals, ordinals, standard codes (`80211ა`) |
| `latin_term` | 6 | 6 | **100.0%** | Includes English & other Latin-script terms (`élevé`, `Pa`) |
| `proper_name` | 15 | 13 | **86.7%** | 2 Georgian homograph FPs: `მზის` (matched Lake Mzi; actually "solar") and `სამოქალაქოს` (matched Samokalako region; actually "civil") |
| `other` | 7 | 7 | **100.0%** | 1 multi-word recall note: `კონფედერაციის` ("Articles of Confederation") |
| **All Critical (n=33)** | **33** | **31** | **93.9%** | |
| **All Audited (n=40)** | **40** | **38** | **95.0%** | |

### Scoring & Confidence Intervals

For each model, normalized hypotheses are aligned to normalized references with exact Levenshtein word DP (matching `jiwer.process_words`).
- **Strict mode:** A reference token is preserved iff aligned as `equal`; substitutions and deletions count as errors (`error_rate = (S + D) / N_class`).
- **Semantic mode (numbers):** Forgives digit↔Georgian-word formatting differences (e.g., `100` ↔ `ასი`, `1966` ↔ `ათას ცხრაას სამოცდაექვსი`, `ჩვიდმეტი` ↔ `17`) using `ka_numwords.py` while keeping the exact same token denominator.
- **Uncertainty:** 95% percentile CIs from **350-cluster sentence bootstrap** (1,000 resamples, seed=42), resampling FLEURS `fleurs_id` clusters with replacement. Models with overlapping 95% CIs are **tied** and never ranked against each other.

---

## 2. Per-Model Critical-Token Results (All 10 Usable Models)

| Model | Overall WER | Critical (Strict) | Critical (Semantic) | Numbers (Strict) | Numbers (Semantic) | Proper Names | Latin Terms | Other Words |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ElevenLabs Scribe v3 | 7.2% [6.5–7.9%] | 15.4% [12.1–18.9%] | 13.6% [10.4–17.0%] | 19.7% [14.2–25.4%] | 15.5% [10.7–21.1%] | 5.2% [3.0–7.6%] | 41.9% [25.0–59.4%] | 6.0% |
| ElevenLabs Scribe v2 | 8.9% [8.2–9.6%] | 21.4% [17.7–25.3%] | 14.8% [11.6–18.3%] | 32.3% [25.6–39.3%] | 17.8% [12.5–23.6%] | 6.3% [3.9–9.0%] | 39.5% [22.0–57.6%] | 7.0% |
| GigaAM Multilingual v2 | 8.5% [7.5–9.4%] | 33.2% [28.4–37.9%] | 22.5% [18.4–26.7%] | 51.1% [42.1–58.9%] | 27.5% [20.5–34.5%] | 5.7% [3.2–8.5%] | 75.2% [61.2–88.7%] | 5.2% |
| TinyASR-ka | 13.7% [12.7–14.7%] | 40.9% [36.4–45.5%] | 34.7% [30.2–39.1%] | 53.2% [46.6–60.1%] | 39.4% [32.6–46.3%] | 18.6% [14.5–23.6%] | 85.3% [71.8–96.9%] | 10.6% |
| lukab FastConformer-ka | 14.8% [13.6–16.0%] | 41.9% [36.8–46.9%] | 26.3% [21.4–31.0%] | 53.9% [45.5–61.6%] | 19.2% [13.2–25.2%] | 16.9% [12.7–21.7%] | 100.0% [100.0–100.0%] | 10.4% |
| NVIDIA FastConformer-ka | 15.5% [14.3–16.7%] | 42.4% [37.3–47.1%] | 32.5% [27.9–37.5%] | 53.9% [45.4–61.4%] | 32.0% [25.1–38.7%] | 17.9% [13.8–22.9%] | 100.0% [100.0–100.0%] | 11.6% |
| lukab OmniASR CTC 1B | 18.6% [17.5–19.7%] | 42.6% [38.0–47.1%] | 30.4% [26.2–34.9%] | 56.0% [47.5–63.9%] | 28.8% [22.3–36.0%] | 18.1% [13.7–22.5%] | 92.2% [86.1–97.9%] | 15.0% |
| Meta MMS-1B-all | 25.3% [24.1–26.5%] | 42.2% [38.0–47.4%] | 40.7% [36.3–45.6%] | 48.7% [42.3–55.3%] | 45.3% [39.0–52.0%] | 24.5% [20.5–29.0%] | 92.2% [85.2–98.6%] | 22.5% |
| OmniASR CTC 300M | 34.7% [33.5–35.9%] | 56.0% [51.7–60.6%] | 54.1% [50.0–58.5%] | 67.0% [60.6–73.9%] | 62.7% [56.5–69.1%] | 36.2% [31.6–41.8%] | 95.3% [90.4–100.0%] | 31.2% |
| XLSR-53 Georgian | 52.0% [50.6–53.4%] | 69.9% [66.4–73.6%] | 64.1% [60.3–68.0%] | 81.2% [76.1–86.0%] | 68.2% [62.6–74.2%] | 51.8% [46.7–56.9%] | 100.0% [100.0–100.0%] | 48.2% |

### Tie Tiers (95% 350-Cluster CI Overlap)

- **Overall WER Tier 1 (tied):** ElevenLabs Scribe v3 (7.21% [6.5–7.9%]) and GigaAM Multilingual v2 (8.46% [7.5–9.4%]) overlap; GigaAM also overlaps Scribe v2 (8.88% [8.2–9.6%]).
- **Strict Critical-Token Tier 1 (tied):** ElevenLabs Scribe v3 (15.4% [12.1–18.9%]) and Scribe v2 (21.4% [17.7–25.3%]).
- **Strict Critical-Token Tier 2 (tied):** GigaAM Multilingual v2 (33.2% [28.4–37.9%]) is **non-overlapping with Scribe v3** (+17.8 pp gap) and overlaps TinyASR-ka (40.9% [36.4–45.5%]), lukab FastConformer (41.9% [36.8–46.9%]), and NVIDIA FastConformer (42.4% [37.3–47.1%]); those three in turn overlap MMS-1B-all (42.2%) and lukab OmniASR 1B (42.6%).
- **Semantic Critical-Token Tier 1 (tied):** Scribe v3 (13.6% [10.4–17.0%]) and Scribe v2 (14.8% [11.6–18.3%]).
- **Semantic Critical-Token Tier 2 (tied):** GigaAM v2 (22.5% [18.4–26.7%]) and lukab FastConformer (26.3% [21.4–31.0%]) — both **non-overlapping with Scribe v3**.
- **Proper Names Tier 1 (tied):** Scribe v3 (5.2% [3.0–7.6%]), GigaAM v2 (5.7% [3.2–8.5%]), and Scribe v2 (6.3% [3.9–9.0%]) are statistically indistinguishable on Georgian proper names, and all three cleanly beat every other open model (16.9%–51.8%).

**Which models hide bad critical-token accuracy behind a good WER?**
- **GigaAM Multilingual v2** is the sharpest case: 8.46% WER (lowest ordinary-word error in the entire benchmark at 5.25%), yet **33.2%** strict critical-token error (22.5% semantic) — a **3.9× multiplier** over its overall WER.
- **TinyASR-ka** (13.69% WER → 40.9% strict critical, 34.7% semantic) and **lukab FastConformer-ka** (14.81% WER → 41.9% strict critical, 26.3% semantic) both look acceptable on headline WER while missing ~30–42% of numbers, names, and English terms.

---

## 3. Exploratory Error Propagation to Meeting Notes

> **Label:** *Exploratory, n=20, summarizer is a general-purpose LLM, not Brano's production model.*

We selected the 20 FLEURS sentences richest in numbers, proper names, and Latin terms (73 spoken critical facts; 78 including 5 parenthetical abbreviations that FLEURS speakers did not read aloud). For each of **Reference**, **Scribe v3**, **GigaAM v2**, and **TinyASR-ka**, the summarizer produced a one-line Georgian note under one fixed prompt applied identically to all 80 inputs:

```text
შეაჯამე ქვემოთ მოცემული ჩანაწერი ერთ ლაკონიურ ქართულ წინადადებაში ბრანოს შეხვედრის ჩანაწერის სტილში. ზუსტად შეინარჩუნე ყველა რიცხვი, თარიღი, სახელი, ადგილი და ინგლისური/ტექნიკური ტერმინი ისე, როგორც ტექსტში წერია; არ გამოიგონო და არ შეასწორო ფაქტები გარე ცოდნით.
```

### Propagation Results (n=20 notes, 73 spoken critical facts)

| Model | Spoken Facts Wrong/Missing | Fact Error Rate | Notes with ≥1 Wrong Fact | Number Errors (of 30) | Name Errors (of 38) | Latin Errors (of 5) | Incl. 5 Unspoken Parentheticals (of 78) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ElevenLabs Scribe v3** | **2 / 73** | **2.7%** | **2 / 20 (10%)** | 1 | 1 | 0 | 7 / 78 (9.0%) |
| **GigaAM Multilingual v2** | **12 / 73** | **16.4%** | **8 / 20 (40%)** | 6 | 2 | 4 | 17 / 78 (21.8%) |
| **TinyASR-ka** | **25 / 73** | **34.2%** | **13 / 20 (65%)** | 12 | 8 | 5 | 30 / 78 (38.5%) |

**Key takeaway for Brano:** An LLM summarizer easily repairs *formatting* (converting GigaAM's clean Georgian number words like `რვაასი ათასზე` into `800 000`), which is why GigaAM's note-level fact error rate (16.4%) is lower than its strict critical-token error rate (33.2%). **What the summarizer cannot repair** is deleted years, garbled numerals, dropped magnitudes, or mangled names/acronyms — those pass straight into the final meeting notes as silent factual errors.

---

## 4. Eight Concrete Examples (Transcript → Note Failure Modes)

1. **Deleted years in project timelines (FLEURS `1883`):**
   - **Ref:** `მშენებლობა 2011 წლის აგვისტოში დასრულდა ... 2017 წლის მარტამდე არ გახსნილა.`
   - **Scribe v3:** Exact (`2011`, `2017`).
   - **GigaAM v2:** `მშენებლობა და წლის აგვისტოში დასრულდა ... და წლის მარტამდე` — **both years completely erased**; the note loses both dates.
2. **100× magnitude collapse (FLEURS `1937`):**
   - **Ref:** `800 000-ზე მეტი ჯარისკაცი`
   - **Scribe v3 / GigaAM v2:** Exact (`800 000` / `რვაასი ათასზე`).
   - **TinyASR-ka:** `8000-ზე მეტი ჯარისკაცი` — **off by 100×**, written verbatim into the note.
3. **Century and date-range corruption (FLEURS `1732`):**
   - **Ref:** `მე-11, მე-12 და მე-13 საუკუნეებში (ჩვენი წელთაღრიცხვით 1000-1300 წლები)`
   - **Scribe v3:** Exact.
   - **GigaAM v2:** `... ჩვენი წლის სამასი წლები` (**1000–1300 → 300**).
   - **TinyASR-ka:** `მე-17 საუკუნეებში, ჩვენი წელთაღრიცხვით 1300 წლები` (**11th–13th → 17th**, `1000` dropped).
4. **Triple numeric failure in one sentence (FLEURS `1712`):**
   - **Ref:** `1966 წლიდან ... 400 სამეფო ბენგალური ვეფხვი ... 30,000 ხალიანი ირემია`
   - **Scribe v3:** Exact.
   - **GigaAM v2:** `ათას ცხრაას სამოცდავსი` (garbled `1966`), `ოთხასი`, `ოცდაათი ათასი`.
   - **TinyASR-ka:** `1976` (**wrong decade**), **dropped `400`**, `3000` (**off by 10×**).
5. **Complete deletion of both metrics + mangled medical acronym (FLEURS `1997`):**
   - **Ref:** `XDR-TB ... 330,000-იდან 6000 ადამიანი`
   - **Scribe v3:** Exact (`XDR-TB`, `330,000`, `6,000`).
   - **TinyASR-ka:** `XD არტბ ... სამხრეთ აფრიკას ჯამში, ადამიანი` — **both numbers vanished**, acronym broken.
6. **Wrong casualty count & city spelling (FLEURS `1848`):**
   - **Ref:** `გაზიანთეფში ... ოცზე მეტი ადამიანი დაშავდა` (20+ injured in Gaziantep)
   - **Scribe v3 / GigaAM v2:** Exact.
   - **TinyASR-ka:** `გაზიანთებში ... 0-ზე მეტი ადამიანი დაშავდა` (**20+ → 0+**).
7. **Product name transliteration & garbled year (FLEURS `1725`):**
   - **Ref:** `ASUS Eee PC ... 2007 წლის ტაიბეის`
   - **Scribe v3:** Exact.
   - **GigaAM v2:** `asus iee pc ... ორთას შვიდი წლის` (garbled model + garbled `2007`).
   - **TinyASR-ka:** `ასუს იფისი` (phonetic Georgian garble of `ASUS Eee PC`).
8. **Scribe v3's own failure mode — world-knowledge prior override (FLEURS `1705`):**
   - **Ref:** `1940 წლის 15 აგვისტოს ... ოპერაცია დრაგუნი` (FLEURS reference & speaker say `1940`; historically Operation Dragoon was 1944).
   - **GigaAM v2 / TinyASR-ka:** Faithful to audio (`ათას ცხრაას ორმოცი` / `1940`).
   - **Scribe v3:** Output **`1944`** — silently "correcting" what the speaker actually said using historical prior knowledge. In a business meeting where a speaker states a non-standard date or target, silent prior overrides are a real risk to monitor.

---

## 5. Limitations

1. **Read Wikipedia speech, not real Georgian meetings.** FLEURS `ka_ge` is clean, single-speaker read text. Real Georgian meetings have overlapping speakers, code-switched English business jargon (far higher than FLEURS's 0.76% Latin share), and Georgian personal/company names not in Wikipedia. Common Voice Spontaneous Georgian was not yet available for this run; Phase 2 will re-run this exact pipeline on real Georgian conversation.
2. **Georgian unicameral NER limits.** Because Georgian has no capital letters, our deterministic Wikipedia/Wikidata matcher achieves **86.7% precision** on proper names (13/15 audited) due to occasional common-word homographs (`მზის`, `სამოქალაქოს`) and misses proper names absent from single-word `ka.wikipedia` titles (multi-word titles, rare surnames).
3. **Exploratory propagation scope.** The n=20 propagation check used a general-purpose LLM under a fixed prompt rather than Brano's production summarization pipeline, and 5 of 78 reference facts were unspoken parentheticals skipped by the FLEURS readers (reported separately).
4. **No statistical test on n=20.** The n=20 propagation counts are illustrative of mechanism; the statistically powered claims are the 979-clip, 350-cluster bootstrap CIs in Section 2.

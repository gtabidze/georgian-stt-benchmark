# The first open, reproducible Georgian speech-to-text benchmark

By [Brano](https://brano.ge), a Georgian-language AI meeting note-taker. Full report: **<https://brano.ge/research>** (a copy is in [`report/index.html`](report/index.html)).

This repository contains the harness, the cached model outputs (transcripts), the reference text, the scoring code and the results of a Georgian speech-to-text benchmark on the public FLEURS `ka_ge` test split. Anyone can re-score every cached output and reproduce every number below without running a model or paying for an API, and anyone can rerun the models from scratch.

**Disclosure: Brano uses ElevenLabs Scribe.** Brano builds a Georgian meeting note-taker and uses ElevenLabs Scribe in production. That is why this work is published as *the first open, reproducible Georgian speech-to-text benchmark*: the data, the outputs, the scoring code and the method are all here so that anyone can check them.

## Results

Full FLEURS `ka_ge` test split: 979 clips, 3.07 hours. Corpus-level word error rate (WER) and character error rate (CER) after the normalization below, with 95% sentence-cluster bootstrap confidence intervals. Rows are sorted by WER only for reading; **the row order is not a ranking**. All numbers come from [`results/results.json`](results/results.json).

| Model | License | WER | 95% CI (sentence-cluster) | CER | Tied with (overlapping CI) |
|---|---|---:|---:|---:|---|
| ElevenLabs Scribe v3 (`scribe_v3`) | Commercial API | 7.21% | [6.55%, 7.88%] | 1.81% | GigaAM Multilingual v2 |
| GigaAM Multilingual v2 (776M, RNN-T) | MIT | 8.46% | [7.50%, 9.44%] | 3.24% | ElevenLabs Scribe v3, ElevenLabs Scribe v2 |
| ElevenLabs Scribe v2 (`scribe_v2`) | Commercial API | 8.88% | [8.18%, 9.62%] | 2.70% | GigaAM Multilingual v2 |
| Telegram TinyASR (ka-hy INT4) | Apache-2.0 | 13.69% | [12.65%, 14.71%] | 3.36% | lukab/ka-fastconformer, NVIDIA FastConformer Hybrid Large (ka) |
| lukab/ka-fastconformer (115M) | CC-BY-4.0 | 14.81% | [13.62%, 16.02%] | 5.17% | Telegram TinyASR, NVIDIA FastConformer Hybrid Large (ka) |
| NVIDIA FastConformer Hybrid Large (ka) | CC-BY-4.0 | 15.53% | [14.30%, 16.72%] | 5.37% | Telegram TinyASR, lukab/ka-fastconformer |
| lukab/ka-omniasr-ctc-1b (975M) | Apache-2.0 | 18.58% | [17.47%, 19.71%] | 5.01% | none |
| Meta MMS-1b-all (kat adapter) | CC-BY-NC-4.0 | 25.30% | [24.08%, 26.53%] | 4.76% | none |
| Meta Omnilingual ASR CTC 300M v2 | Apache-2.0 | 34.70% | [33.50%, 35.87%] | 6.72% | none |
| Wav2Vec2-Large-XLSR-53 Georgian (m3hrdadfi) | Apache-2.0 | 51.98% | [50.65%, 53.44%] | 11.99% | none |
| OpenAI Whisper large-v3-turbo (faster-whisper int8): **not usable** | MIT | 107.95% | [105.84%, 110.36%] | 94.35% | not ranked |

**Whisper large-v3-turbo is listed as not usable.** Its cached outputs are degenerate: 805 of 979 clips contain Unicode replacement characters (U+FFFD), 22 are empty, and 59% of output letters are Latin. Treat that row as a failed run of our setup, not as a measurement of Whisper large-v3-turbo quality. The diagnostic script is [`scripts/repro_whisper_turbo_ka.py`](scripts/repro_whisper_turbo_ka.py).

No-digits slice (782 clips, 2.37 hours; clips whose reference contains an ASCII digit are removed):

| Model | WER | 95% CI (sentence-cluster) | CER | Tied with (overlapping CI) |
|---|---:|---:|---:|---|
| GigaAM Multilingual v2 (776M, RNN-T) | 5.84% | [5.16%, 6.56%] | 1.29% | ElevenLabs Scribe v3 |
| ElevenLabs Scribe v3 (`scribe_v3`) | 7.13% | [6.38%, 7.89%] | 1.75% | GigaAM Multilingual v2, ElevenLabs Scribe v2 |
| ElevenLabs Scribe v2 (`scribe_v2`) | 7.90% | [7.21%, 8.65%] | 1.85% | ElevenLabs Scribe v3 |
| lukab/ka-fastconformer (115M) | 11.72% | [10.67%, 12.81%] | 2.84% | Telegram TinyASR, NVIDIA FastConformer Hybrid Large (ka) |
| Telegram TinyASR (ka-hy INT4) | 12.38% | [11.24%, 13.52%] | 2.78% | lukab/ka-fastconformer, NVIDIA FastConformer Hybrid Large (ka) |
| NVIDIA FastConformer Hybrid Large (ka) | 12.49% | [11.36%, 13.62%] | 3.16% | lukab/ka-fastconformer, Telegram TinyASR |
| lukab/ka-omniasr-ctc-1b (975M) | 16.20% | [15.06%, 17.25%] | 2.97% | none |
| Meta MMS-1b-all (kat adapter) | 24.32% | [23.07%, 25.61%] | 4.41% | none |
| Meta Omnilingual ASR CTC 300M v2 | 33.34% | [32.02%, 34.76%] | 6.03% | none |
| Wav2Vec2-Large-XLSR-53 Georgian (m3hrdadfi) | 50.42% | [49.07%, 51.87%] | 9.94% | none |
| OpenAI Whisper large-v3-turbo: **not usable** | 106.75% | [104.75%, 108.95%] | 94.03% | not ranked |

Not run: Whisper large-v3 (a 3-clip pilot ran slower than real time on the CPU-only benchmark machine, beyond the time budget) and five commercial APIs (Google Chirp, Azure AI Speech, OpenAI gpt-4o-transcribe, Deepgram Nova-3, AWS Transcribe), whose adapters are included but were skipped because no credentials were set. See `stubs_and_failures` in `results/results.json`.

Paired comparisons (sentence-cluster paired bootstrap, 10,000 resamples, seed 42) are in `results/paired_*_cluster.json`; the earlier clip-level paired result is `results/paired_scribe_v3_vs_v2.json`. The full results write-up is [`results/README.md`](results/README.md).

## Method

- **Data.** Google FLEURS, config `ka_ge`, split `test`, pinned at Hugging Face commit `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. 979 clips, 11,053.50 s (3.0704 h), 16 kHz mono. `test.tsv` SHA-256 `3794232660b992556ba41662131ca24733a3bdb660ac23491ff3ab1498b98b02`. The reference is the raw transcription (column 2 of `test.tsv`).
- **Slices.** `full` = all 979 clips. `no_digits` = the 782 clips whose raw reference contains no ASCII digit 0-9 (8,547.54 s, 2.3743 h).
- **Normalization**, applied identically to references and hypotheses by `normalize_text()` in [`score.py`](score.py): Unicode NFC; lowercase; hyphens, dashes, minus signs and slashes become spaces; all Unicode punctuation (category P*) and symbols (S*) are removed; whitespace is collapsed. Georgian Mkhedruli letters, Latin words and digits 0-9 are left as written. Numbers are **not** converted between digits and words, which is why the no-digits slice is reported separately.
- **Metrics.** Corpus-level WER and CER with `jiwer`: total edits divided by total reference words (or characters), not the average of per-clip rates.
- **Confidence intervals.** FLEURS records each sentence several times with different speakers: the 979 clips contain 350 distinct sentences (280 in the no-digits slice). Clips of the same sentence are not independent samples, so the primary 95% CIs come from a **sentence-cluster bootstrap**: sentence clusters (FLEURS sentence id) are resampled with replacement, every clip of a drawn cluster is kept, and corpus WER/CER are recomputed for each of 1,000 resamples (seed 42). The earlier clip-level bootstrap CIs are kept as `*_clip` fields.
- **Tie rule.** Two models are **tied** when their primary (sentence-cluster) 95% WER intervals overlap. Models with overlapping intervals are never ranked against each other. Ties are not transitive: on the full set Scribe v3 and Scribe v2 are each tied with GigaAM, but not with each other.

## Reproduce

Re-scoring the cached outputs needs only Python, `jiwer`, `numpy` and the text files in this repository. No audio, model weights or API keys are needed.

```bash
git clone https://github.com/gtabidze/georgian-stt-benchmark.git
cd georgian-stt-benchmark
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Re-score the cached outputs (writes results/results.json and results/README.md)
python score.py

# 2. Paired sentence-cluster bootstrap between two models (prints JSON)
python paired_bootstrap_cluster.py elevenlabs_scribe_v3 elevenlabs_scribe_v2
python paired_bootstrap_cluster.py gigaam_multilingual_v2 elevenlabs_scribe_v3
```

To rerun models from audio:

```bash
# 3. Download FLEURS ka_ge test from the Hugging Face Hub at the pinned commit and build the manifest
python prepare_data.py

# 4. Run one model (outputs go to cache/<model_id>.jsonl and are resumed if partly done)
pip install -r requirements-models.txt
python run.py --list
python run.py --model nvidia_fastconformer_ka
python score.py
```

Notes for rerunning models:

- Commercial API adapters read credentials only from environment variables, for example `ELEVENLABS_API_KEY` for `elevenlabs_scribe_v3` and `elevenlabs_scribe_v2`. If a required variable is missing, the adapter is skipped and recorded as such. No key is stored in this repository.
- `gigaam_multilingual_v2` needs `transformers<5`; it was run in a separate virtualenv with transformers 4.57.6 (see `requirements-models.txt`).
- `tinyasr_ka` needs the TinyASR native library at `bin/libtinyasr.so` and the model files `tools/tinyasr_models/ka-hy.tzf` and `tools/tinyasr_models/silero_vad.onnx` (from <https://huggingface.co/TelegramMessenger/TinyASR> and <https://github.com/dkaraush/tinyasr>). These are not included.
- Model weights are downloaded from the Hugging Face Hub by the adapters. `score.py` reads them only to count parameters; if they are absent it keeps the size fields recorded in `results/results.json`.
- Speed numbers (RTF, latency) depend on the machine and are indicative only.

## Repository layout

| Path | Contents |
|---|---|
| `run.py`, `adapters/` | Model runner with JSONL caching and resume; one adapter per model or API |
| `prepare_data.py` | Downloads FLEURS `ka_ge` test at the pinned commit and builds `data/fleurs_ka_ge/manifest.jsonl` |
| `score.py` | Normalization, corpus WER/CER, sentence-cluster bootstrap CIs |
| `paired_bootstrap_cluster.py`, `paired_bootstrap.py` | Paired bootstrap of the WER difference between two models (cluster-level and clip-level) |
| `cache/` | Cached raw hypotheses for every scored model (`<model>.jsonl`) and run metadata (`<model>.meta.json`) |
| `data/fleurs_ka_ge/` | `test.tsv`, `manifest.jsonl` (references, durations, sentence ids) and `dataset_info.json`. **No audio.** |
| `results/` | `results.json`, `results/README.md`, paired bootstrap outputs |
| `scripts/` | `repro_whisper_turbo_ka.py`, `gen_claims_count.py`, `check_claim_counts.py` |
| `analysis/` | Critical-token ("error cost") analysis and cost/privacy map, with their scripts |
| `models.json`, `datasets.json`, `findings.md`, `sources.md` | Survey of Georgian STT models, datasets, field findings and sources |
| `enterprise_claims.csv`, `claims_count.json`, `analysis/claims_sources.md` | Survey of meeting note-takers' Georgian language support, with vendor sources and check dates |
| `research_page_data.json` | Data behind the /research page |
| `report/index.html` | Self-contained HTML report |

## Vendor-run numbers

Some numbers quoted in the survey files and the report were published by vendors about their own or competitors' systems, for example the Tembra evaluation and the TinyASR model card and benchmark page. Those numbers are marked **vendor-run, unreproduced**: we did not rerun them, and they use different subsets or normalization, so they are not comparable with the table above. Only numbers produced by this harness are benchmark results.

## Limits

- **Read speech, not meetings.** FLEURS is clean, read-aloud sentences. It does not measure conversational or meeting speech, Georgian-English code-switching, noise, or speaker labeling (diarization).
- **Phase 2** will add a real Georgian meeting and code-switching test set.
- Commercial APIs can change over time; API results are for the run date recorded in `cache/*.meta.json` (2026-12-29).
- Some open models were trained on data that includes FLEURS train; see the notes in `results/results.json` and `models.json`.

## Licenses and attribution

- **Code** (harness, adapters, scoring and analysis scripts): [MIT](LICENSE).
- **Data and outputs.** The FLEURS reference text (`data/fleurs_ka_ge/`) and the model transcripts derived from FLEURS audio (`cache/*.jsonl`) follow the source license, [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/). FLEURS audio is not redistributed here; `prepare_data.py` downloads it from the Hugging Face Hub.
  > FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech. A. Conneau, M. Ma, S. Khanuja, Y. Zhang, V. Axelrod, S. Dalmia, J. Riesa, C. Rivera, A. Bapna. 2022. <https://huggingface.co/datasets/google/fleurs>, commit `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. License: CC-BY-4.0.
- **Model licenses vary** and are listed as recorded in `results/results.json`:

| Model | License |
|---|---|
| ElevenLabs Scribe v3, ElevenLabs Scribe v2 | Commercial API |
| GigaAM Multilingual v2 | MIT |
| Telegram TinyASR (ka-hy INT4) | Apache-2.0 |
| lukab/ka-fastconformer | CC-BY-4.0 |
| NVIDIA FastConformer Hybrid Large (ka) | CC-BY-4.0 |
| lukab/ka-omniasr-ctc-1b | Apache-2.0 |
| Meta MMS-1b-all | CC-BY-NC-4.0 (non-commercial) |
| Meta Omnilingual ASR CTC 300M v2 | Apache-2.0 |
| Wav2Vec2-Large-XLSR-53 Georgian (m3hrdadfi) | Apache-2.0 |
| OpenAI Whisper large-v3-turbo | MIT |
| OpenAI Whisper large-v3 (not run) | Apache-2.0 |

Check each model's own license before using it. No model weights are included in this repository.

## Contact

Issues and pull requests are welcome, especially reproductions that disagree with our numbers.

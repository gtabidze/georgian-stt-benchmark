# Georgian (ka) Speech-to-Text Benchmark — FLEURS `ka_ge` Test

Reproducible, corpus-level Georgian ASR benchmark built on the public Google FLEURS Georgian test split.

## Dataset

- **Dataset**: `google/fleurs` (config `ka_ge`, split `test`)
- **Hugging Face commit**: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`
- **`test.tsv` SHA-256**: `3794232660b992556ba41662131ca24733a3bdb660ac23491ff3ab1498b98b02`
- **Full test split (`full`)**: 979 utterances, 3.0704 hours (11053.50 s), 16 kHz mono WAV
- **No-digits slice (`no_digits`)**: 782 utterances, 2.3743 hours (8547.54 s) — excludes every utterance whose raw reference contains any ASCII digit 0-9.

## Normalization & Scoring Methodology

Both reference (`raw_transcription`, column 2 of `test.tsv`) and model hypothesis are normalized identically by `score.py`:
1. Unicode NFC normalization.
2. Lowercase Latin letters (and Georgian Mtavruli to Mkhedruli; Mkhedruli is unicameral and unchanged).
3. Hyphens, en/em dashes, minus signs, and slashes are replaced with spaces.
4. All Unicode punctuation (category P*, including Georgian quotes „“ and guillemets «») and symbols (S*) are stripped.
5. Whitespace runs are collapsed to a single space.
6. **Numbers are left as written** (no digit/word conversion). Both full and no_digits slices are reported.

Metrics are **corpus-level** WER and CER via `jiwer` (sum of edits divided by sum of reference units, not mean of per-utterance rates), with **95% bootstrap confidence intervals**.

### Confidence intervals: sentence-cluster bootstrap (primary)

FLEURS records each sentence several times with different speakers. The `full` test split has 979 clips but only **350 distinct sentences** (FLEURS sentence id, column 1 of `test.tsv`; the distinct raw-reference count is identical, and each id maps to exactly one reference). The `no_digits` slice has 782 clips and **280 distinct sentences**. Clips of the same sentence are not independent, so resampling clips understates uncertainty.

- **Primary CI** (`ci_low`/`ci_high`, `wer_ci_low`/`wer_ci_high`, `cer_ci_low`/`cer_ci_high`): sentence-cluster bootstrap. Sentence clusters are resampled with replacement (draw as many clusters as the slice has), every clip of a drawn cluster is included, and corpus WER/CER are recomputed for each of 1,000 resamples (seed 42); the 2.5th and 97.5th percentiles are reported.
- **Clip-level CI** (`wer_ci_low_clip`/`wer_ci_high_clip`, `cer_ci_low_clip`/`cer_ci_high_clip`): the earlier method, kept for comparison (1,000 clip-level resamples, seed 42).
- Two models are **tied** when their primary (cluster) 95% WER intervals overlap. Overlapping intervals are not ranked.
- The paired Scribe v3 vs v2 comparison is redone as a cluster-paired bootstrap (10,000 resamples, seed 42) in `results/paired_scribe_v3_vs_v2_cluster.json` (`paired_bootstrap_cluster.py`); the earlier clip-paired result stays in `results/paired_scribe_v3_vs_v2.json`.

### Other per-model fields

- `rtf`: processing seconds / audio seconds (as before). `rtfx`: audio seconds / processing seconds (corpus-level, inverse of RTF).
- `latency_median_sec`, `latency_p95_sec`: median and 95th percentile of per-clip `elapsed_sec` from the cache, for the clips in that slice.
- `latency_kind`: `local_cpu` (wall time of local inference on the recorded hardware) or `end_to_end_api` (wall time of the HTTP request, including upload, network and server time). Model loading time is excluded for all models. Local runs used up to 8 CPU threads. Speed depends on machine load, so treat it as indicative.
- `script_mkhedruli_share`, `script_latin_share`, `script_other_share`: share of alphabetic characters (Unicode category L*) in the raw hypotheses that are Georgian Mkhedruli (U+10D0–U+10FF), Latin (Unicode name starts with LATIN), or any other letter. `script_other_breakdown` lists the other scripts.
- `param_count`, `weights_size_mib`, `weights_format`: parameters counted from the exact weight files run (local HF cache / local model files) and their on-disk size in MiB (1 MiB = 2^20 bytes), with stored precision/format. APIs: `n/a (API)`.
- `gigaam_multilingual_v2`: needs transformers<5 (model card). The harness venv has transformers 5.27.1, where loading fails with a meta-device error, so it was run in a separate virtualenv with transformers 4.57.6 (`python run.py --model gigaam_multilingual_v2`). Settings: rnnt revision c21483b5, CPU fp32, language='ka', raw (unformatted) head. The raw head writes numbers as words and outputs no digits, so references that contain digits count as errors on the full slice.
- `whisper_large_v3_turbo`: scored as run, but its cached outputs are degenerate (805 of 979 clips contain Unicode replacement characters U+FFFD, 22 are empty, and 59% of letters are Latin). Treat this row as a failed or broken run, not as a measurement of Whisper large-v3-turbo quality, until it is diagnosed and rerun.
- Script fidelity, `other`: for `tinyasr_ka` the 'other' letters are Georgian Mtavruli capitals (U+1C90 block), which normalization lowercases to Mkhedruli before scoring.

## Results — Full Test Set (979 utterances, 3.07 h)

| Model | License | Commercial | WER | 95% CI (WER), cluster | 95% CI (WER), clip | CER | 95% CI (CER), cluster | RTF | Outputs Latin/Digits | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `elevenlabs_scribe_v3` | Commercial API | Yes | 7.21% | [6.55%, 7.88%] | [6.75%, 7.71%] | 1.81% | [1.59%, 2.04%] | 0.117 | Yes (53L/218D) | POST /v1/speech-to-text with model_id=scribe_v3, language_code=ka. Hard 7h cumulative cap. |
| `gigaam_multilingual_v2` | MIT | Yes | 8.46% | [7.50%, 9.44%] | [7.91%, 9.10%] | 3.24% | [2.68%, 3.82%] | 0.074 | Yes (32L/0D) | CPU fp32, full-context transcribe, language='ka', raw (unformatted) RNN-T head. Clips over 30 s use transcribe_longform (VAD). Telegram TinyASR benchmark page reports 6.16 WER on 400 FLEURS Georgian clips (vendor-run, unreproduced). |
| `elevenlabs_scribe_v2` | Commercial API | Yes | 8.88% | [8.18%, 9.62%] | [8.37%, 9.44%] | 2.70% | [2.32%, 3.10%] | 0.149 | Yes (53L/117D) | POST /v1/speech-to-text with model_id=scribe_v2, language_code=ka. Hard 7h cumulative cap. |
| `tinyasr_ka` | Apache-2.0 | Yes | 13.69% | [12.65%, 14.71%] | [13.04%, 14.42%] | 3.36% | [2.97%, 3.74%] | 0.023 | Yes (14L/211D) | Relicensed GPL-3.0 -> Apache-2.0 on 2026-12-29 (HF commit 044d057f3a); weights identical to benchmarked revision fd84d0d9. Full-context file mode, beam=4, lang=ka. |
| `lukab_fastconformer_ka` | CC-BY-4.0 | Yes | 14.81% | [13.62%, 16.02%] | [14.09%, 15.68%] | 5.17% | [4.50%, 5.86%] | 0.022 | Yes (1L/0D) | fp32 ONNX transducer export via sherpa-onnx. Fine-tuned on 501h Georgian incl. FLEURS train. |
| `nvidia_fastconformer_ka` | CC-BY-4.0 | Yes | 15.53% | [14.30%, 16.72%] | [14.78%, 16.44%] | 5.37% | [4.69%, 6.02%] | 0.022 | No | fp32 ONNX transducer export via sherpa-onnx. Base model trained on Common Voice + FLEURS train. |
| `lukab_omniasr_ctc_1b` | Apache-2.0 | Yes | 18.58% | [17.47%, 19.71%] | [17.84%, 19.35%] | 5.01% | [4.44%, 5.63%] | 0.172 | Yes (30L/0D) | Fine-tuned from Meta Omnilingual ASR CTC 1B v2 on 501h Georgian incl. FLEURS train. |
| `mms_1b_all` | CC-BY-NC-4.0 | No | 25.30% | [24.08%, 26.53%] | [24.45%, 26.19%] | 4.76% | [4.43%, 5.12%] | 0.147 | Yes (50L/210D) | Non-commercial (CC-BY-NC-4.0). Uses kat CTC adapter. |
| `omniasr_ctc_300m` | Apache-2.0 | Yes | 34.70% | [33.50%, 35.87%] | [33.73%, 35.75%] | 6.72% | [6.31%, 7.14%] | 0.056 | Yes (33L/189D) | Smallest Meta Omnilingual ASR CTC variant supporting kat (1600+ langs, Apache-2.0). |
| `xlsr_georgian_m3hrdadfi` | Apache-2.0 | Yes | 51.98% | [50.65%, 53.44%] | [50.94%, 53.11%] | 11.99% | [11.34%, 12.66%] | 0.062 | No | Fine-tuned on Common Voice ka (zero FLEURS train overlap). |
| `whisper_large_v3_turbo` | MIT | Yes | 107.95% | [105.84%, 110.36%] | [105.96%, 110.22%] | 94.35% | [93.47%, 95.38%] | 0.443 | Yes (848L/69D) | faster-whisper CPU int8, language='ka', beam_size=1 (greedy, CPU budget), vad_filter=False. |

## Results — No-Digits Slice (782 utterances, 2.37 h)

| Model | License | Commercial | WER | 95% CI (WER), cluster | 95% CI (WER), clip | CER | 95% CI (CER), cluster | RTF | Outputs Latin/Digits | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `gigaam_multilingual_v2` | MIT | Yes | 5.84% | [5.16%, 6.56%] | [5.35%, 6.32%] | 1.29% | [1.04%, 1.59%] | 0.075 | Yes (32L/0D) | CPU fp32, full-context transcribe, language='ka', raw (unformatted) RNN-T head. Clips over 30 s use transcribe_longform (VAD). Telegram TinyASR benchmark page reports 6.16 WER on 400 FLEURS Georgian clips (vendor-run, unreproduced). |
| `elevenlabs_scribe_v3` | Commercial API | Yes | 7.13% | [6.38%, 7.89%] | [6.57%, 7.69%] | 1.75% | [1.49%, 2.04%] | 0.119 | Yes (53L/218D) | POST /v1/speech-to-text with model_id=scribe_v3, language_code=ka. Hard 7h cumulative cap. |
| `elevenlabs_scribe_v2` | Commercial API | Yes | 7.90% | [7.21%, 8.65%] | [7.32%, 8.46%] | 1.85% | [1.59%, 2.15%] | 0.151 | Yes (53L/117D) | POST /v1/speech-to-text with model_id=scribe_v2, language_code=ka. Hard 7h cumulative cap. |
| `lukab_fastconformer_ka` | CC-BY-4.0 | Yes | 11.72% | [10.67%, 12.81%] | [10.96%, 12.45%] | 2.84% | [2.48%, 3.24%] | 0.022 | Yes (1L/0D) | fp32 ONNX transducer export via sherpa-onnx. Fine-tuned on 501h Georgian incl. FLEURS train. |
| `tinyasr_ka` | Apache-2.0 | Yes | 12.38% | [11.24%, 13.52%] | [11.60%, 13.09%] | 2.78% | [2.42%, 3.17%] | 0.023 | Yes (14L/211D) | Relicensed GPL-3.0 -> Apache-2.0 on 2026-12-29 (HF commit 044d057f3a); weights identical to benchmarked revision fd84d0d9. Full-context file mode, beam=4, lang=ka. |
| `nvidia_fastconformer_ka` | CC-BY-4.0 | Yes | 12.49% | [11.36%, 13.62%] | [11.70%, 13.26%] | 3.16% | [2.77%, 3.56%] | 0.022 | No | fp32 ONNX transducer export via sherpa-onnx. Base model trained on Common Voice + FLEURS train. |
| `lukab_omniasr_ctc_1b` | Apache-2.0 | Yes | 16.20% | [15.06%, 17.25%] | [15.38%, 16.97%] | 2.97% | [2.65%, 3.28%] | 0.179 | Yes (30L/0D) | Fine-tuned from Meta Omnilingual ASR CTC 1B v2 on 501h Georgian incl. FLEURS train. |
| `mms_1b_all` | CC-BY-NC-4.0 | No | 24.32% | [23.07%, 25.61%] | [23.32%, 25.27%] | 4.41% | [4.06%, 4.78%] | 0.146 | Yes (50L/210D) | Non-commercial (CC-BY-NC-4.0). Uses kat CTC adapter. |
| `omniasr_ctc_300m` | Apache-2.0 | Yes | 33.34% | [32.02%, 34.76%] | [32.25%, 34.39%] | 6.03% | [5.66%, 6.43%] | 0.056 | Yes (33L/189D) | Smallest Meta Omnilingual ASR CTC variant supporting kat (1600+ langs, Apache-2.0). |
| `xlsr_georgian_m3hrdadfi` | Apache-2.0 | Yes | 50.42% | [49.07%, 51.87%] | [49.20%, 51.82%] | 9.94% | [9.52%, 10.39%] | 0.062 | No | Fine-tuned on Common Voice ka (zero FLEURS train overlap). |
| `whisper_large_v3_turbo` | MIT | Yes | 106.75% | [104.75%, 108.95%] | [104.83%, 109.07%] | 94.03% | [93.06%, 95.14%] | 0.464 | Yes (848L/69D) | faster-whisper CPU int8, language='ka', beam_size=1 (greedy, CPU budget), vad_filter=False. |

## Speed, Script Fidelity and Size — Full Test Set

| Model | RTFx | Median latency (s) | p95 latency (s) | Latency kind | Mkhedruli | Latin | Other | Params | Weights (MiB) | Format |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `elevenlabs_scribe_v3` | 8.54 | 1.236 | 2.2126 | end_to_end_api | 99.68% | 0.32% | 0.00% | n/a (API) | n/a (API) | n/a (API) |
| `gigaam_multilingual_v2` | 13.53 | 0.7556 | 1.3623 | local_cpu | 99.82% | 0.17% | 0.00% | 776,477,607 | 1501.8 | safetensors, mixed fp16 weights + fp32 tensors (encoder stored fp16, run fp32 on CPU) |
| `elevenlabs_scribe_v2` | 6.71 | 1.5904 | 2.6489 | end_to_end_api | 99.68% | 0.31% | 0.00% | n/a (API) | n/a (API) | n/a (API) |
| `tinyasr_ka` | 43.93 | 0.2372 | 0.4115 | local_cpu | 99.10% | 0.10% | 0.80% | 64,396,833 | 35.1 | tinyasr TZF7, INT4 group-64 weights (+ some INT8/fp32 tensors), fp16 scales |
| `lukab_fastconformer_ka` | 45.28 | 0.2346 | 0.3906 | local_cpu | 100.00% | 0.00% | 0.00% | 114,078,209 | 455.3 | ONNX fp32 (sherpa-onnx transducer export: encoder+decoder+joiner) |
| `nvidia_fastconformer_ka` | 46.15 | 0.2368 | 0.3534 | local_cpu | 100.00% | 0.00% | 0.00% | 114,078,209 | 455.3 | ONNX fp32 (sherpa-onnx transducer export: encoder+decoder+joiner) |
| `lukab_omniasr_ctc_1b` | 5.82 | 1.5056 | 2.9262 | local_cpu | 99.90% | 0.10% | 0.00% | 975,674,928 | 3722.0 | safetensors fp32 |
| `mms_1b_all` | 6.82 | 1.5286 | 2.7603 | local_cpu | 99.83% | 0.17% | 0.00% | 967,116,151 | 3689.4 | safetensors fp32 (base + kat language adapter) |
| `omniasr_ctc_300m` | 17.74 | 0.6011 | 1.017 | local_cpu | 99.89% | 0.11% | 0.00% | 325,982,768 | 1243.6 | safetensors fp32 |
| `xlsr_georgian_m3hrdadfi` | 16.09 | 0.6506 | 1.1781 | local_cpu | 100.00% | 0.00% | 0.00% | 315,477,670 | 1203.6 | PyTorch pickle checkpoint (pytorch_model.bin) fp32 |
| `whisper_large_v3_turbo` | 2.26 | 3.9595 | 9.8606 | local_cpu | 37.36% | 59.46% | 3.18% | 808,929,280 | 1542.9 | CTranslate2 model.bin stored as float16; run with compute_type=int8 (quantized at load) |

Hardware: Intel(R) Xeon(R) Processor (8 vCPU, CPU-only). API latency is end-to-end from this machine, including network.

## Commercial API Stubs & Skipped/Failed Models

| Model | Status | Required Env Vars | Docs / Reason |
|---|---|---|---|
| `aws_transcribe` | skipped_missing_env | `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION` | Skipped (missing env vars: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION) (https://docs.aws.amazon.com/transcribe/latest/dg/supported-languages.html) |
| `azure_speech` | skipped_missing_env | `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION` | Skipped (missing env vars: AZURE_SPEECH_KEY, AZURE_SPEECH_REGION) (https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support?tabs=stt) |
| `deepgram_nova3` | skipped_missing_env | `DEEPGRAM_API_KEY` | Skipped (missing env vars: DEEPGRAM_API_KEY) (https://developers.deepgram.com/docs/models-languages-overview) |
| `google_chirp` | skipped_missing_env | `GOOGLE_APPLICATION_CREDENTIALS` | Skipped (missing env vars: GOOGLE_APPLICATION_CREDENTIALS) (https://cloud.google.com/speech-to-text/v2/docs/speech-to-text-supported-languages) |
| `openai_gpt4o_transcribe` | skipped_missing_env | `OPENAI_API_KEY` | Skipped (missing env vars: OPENAI_API_KEY) (https://platform.openai.com/docs/guides/speech-to-text) |
| `whisper_large_v3` | skipped_cpu_budget | — | Measured pilot RTF=1.776 (~5.45h ETA on 8-vCPU CPU-only box, >3h budget) (https://huggingface.co/openai/whisper-large-v3) |

## Exact Reproduction Commands

```bash
python prepare_data.py   # downloads FLEURS ka_ge test at the pinned commit
python run.py --model <model_id>
python score.py
```

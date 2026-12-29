# Accuracy vs cost vs privacy: Georgian speech-to-text dataset

Generated 2026-12-29 (Asia/Tbilisi). Brano uses ElevenLabs Scribe. Nothing here is published.

WER is from our harness on FLEURS ka_ge test (979 clips), slice full, with sentence-cluster bootstrap 95% CIs. Two models are tied when their primary (sentence-cluster) 95% WER intervals overlap; overlapping intervals are not ranked.

## Compute-only cost for open models

Formula: compute USD per audio hour = instance USD per hour / RTFx. RTFx = audio seconds / processing seconds, measured by brano-harness on our 8-vCPU CPU-only Intel Xeon box.
Instance: Amazon EC2 c7i.2xlarge, 8 vCPU, 16 GiB, Intel Xeon Scalable (Sapphire Rapids), Linux, shared tenancy, on-demand, US East (N. Virginia): $0.357/h. AWS public EC2 price list, publicationDate 2026-12-28T23:56:59Z (Dec 29 03:56 Asia/Tbilisi); SKU D23DFG4YVGYMSX7G, $0.357 per On Demand Linux c7i.2xlarge Instance Hour. Source: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>, checked 2026-12-29.
Label: compute only, excludes engineering. API RTFx is not used for cost; APIs use list price.

## Dataset

| System | Type | USD per audio hour | Basis | FLEURS WER [95% CI] | RTFx | Where audio goes | Training on audio by default | License / commercial | Frontier (tie-aware) |
|---|---|---|---|---|---|---|---|---|---|
| ElevenLabs Scribe v3 (Brano's current choice) | cloud API | $0.20 | list price, batch (Scribe v3 / v2), pay as you go | 7.21% [6.55, 7.88] | 8.545 | Cloud, US / global default | Terms allow use of content to improve models unless opted out; Zero Retention Mode is Enterprise-only. | Commercial API; Conditional (paid plan required) | no |
| GigaAM Multilingual v2 | open weights | $0.026 | compute only, excludes engineering | 8.46% [7.50, 9.44] | 13.533 | On-device / local | Not applicable (local inference). | MIT; Yes | yes |
| ElevenLabs Scribe v2 | cloud API | $0.20 | list price, batch (Scribe v3 / v2), pay as you go | 8.88% [8.18, 9.62] | 6.714 | Cloud, US / global default | Terms allow use of content to improve models unless opted out; Zero Retention Mode is Enterprise-only. | Commercial API; Conditional (paid plan required) | no |
| Telegram TinyASR (ka-hy INT4) | open weights | $0.008 | compute only, excludes engineering | 13.69% [12.65, 14.71] | 43.933 | On-device / local | Not applicable (local inference). | Apache-2.0; Yes | no |
| lukab/ka-fastconformer | open weights | $0.008 | compute only, excludes engineering | 14.81% [13.62, 16.02] | 45.284 | On-device / local | Not applicable (local inference). | CC-BY-4.0; commercial OK with attribution | no |
| NVIDIA FastConformer Hybrid Large (ka) | open weights | $0.008 | compute only, excludes engineering | 15.53% [14.30, 16.72] | 46.147 | On-device / local | Not applicable (local inference). | CC-BY-4.0; commercial OK with attribution | yes |
| lukab/ka-omniasr-ctc-1b | open weights | $0.061 | compute only, excludes engineering | 18.58% [17.47, 19.71] | 5.816 | On-device / local | Not applicable (local inference). | Apache-2.0; Yes | no |
| Meta MMS-1b-all (kat adapter) | open weights | $0.052 | compute only, excludes engineering | 25.30% [24.08, 26.53] | 6.819 | On-device / local | Not applicable (local inference). | CC-BY-NC-4.0; No (non-commercial) | no |
| Meta Omnilingual ASR CTC 300M v2 | open weights | $0.02 | compute only, excludes engineering | 34.70% [33.50, 35.87] | 17.741 | On-device / local | Not applicable (local inference). | Apache-2.0; Yes | no |
| Wav2Vec2-XLSR-53 Georgian (m3hrdadfi) | open weights | $0.022 | compute only, excludes engineering | 51.98% [50.65, 53.44] | 16.088 | On-device / local | Not applicable (local inference). | Apache-2.0; Yes | no |
| OpenAI Whisper large-v3-turbo | open weights | $0.158 | compute only, excludes engineering | 107.95% [105.84, 110.36] (not usable) | 2.256 | On-device / local | Not applicable (local inference). | MIT; Yes | no |
| AssemblyAI Universal-2 (Georgian) | cloud API | $0.15 (range $0.15 to $0.17) | pre-recorded, pay as you go | not run | n/a | Cloud, EU or regional endpoint documented | Zero data retention on eligible plans; standard-tier training use [VERIFY]. | Commercial API; Conditional [VERIFY] embedding rights; terms prohibit benchmarking |  |
| Microsoft Azure AI Speech (ka-GE) | cloud API | $0.18 (range $0.18 to $1.00) | batch transcription, East US and West Europe | not run | n/a | Cloud, EU or regional endpoint documented | Standard tier does not use customer audio to train Microsoft models (per earlier docs check in feature_comparison.md). | Commercial API; Yes; terms prohibit building a competing product |  |
| Google Gemini Transcribe 1 | cloud API | $0.19 | Google's blended estimate, paid tier, token-billed | not run | n/a | Cloud, US / global default | Paid tier: not used to improve Google products. Free tier: used to improve products. | Commercial API; Yes, professional or business purposes |  |
| ElevenLabs Scribe v3 Live | cloud API | $0.22 | realtime list price | not run | n/a | Cloud, US / global default | Terms allow model improvement unless opted out; ZRM Enterprise-only. | Commercial API; Conditional (paid plan required) |  |
| Deepgram Nova-3 (ka, monolingual) | cloud API | $0.258 (range $0.26 to $0.29) | pre-recorded, pay as you go | not run | n/a | Cloud, EU or regional endpoint documented | Terms allow use of content to improve services (Model Improvement Program); opt-out needs an eligible plan [VERIFY]. | Commercial API; Yes; terms prohibit benchmarking and competitive analysis |  |
| OpenAI gpt-transcribe | cloud API | $0.27 | per minute of audio | not run | n/a | Cloud, US / global default | API data not used to train OpenAI models unless opted in; /v1/audio/transcriptions abuse-monitoring retention: none. | Commercial API; Yes, under OpenAI Services Agreement |  |
| Amazon Transcribe (ka-GE) | cloud API | $0.36 (range $0.36 to $0.60) | standard batch, US East (N. Virginia), first tier | not run | n/a | Cloud, EU or regional endpoint documented | AWS may use and store content for service improvement unless an AWS Organizations AI services opt-out policy is set. | Commercial API; Yes, under AWS terms |  |
| OpenAI whisper-1 (API) | cloud API | $0.36 | per minute of audio | not run | n/a | Cloud, US / global default | API data not used to train OpenAI models unless opted in. | Commercial API; Yes; deprecated |  |
| Google Cloud Speech-to-Text Chirp 3 (ka-GE) | cloud API | $0.96 (range $0.18 to $0.96) | V2 standard recognition, first 500,000 min/month | not run | n/a | Cloud, EU or regional endpoint documented | Not used to train Google models unless the customer opts into data logging (per earlier docs check in feature_comparison.md). | Commercial API; Yes, under Google Cloud terms |  |
| Tembra Georgian ASR (competing vendor) | cloud API | $1.89 (range $0.80 to $1.89) | top-up, minimum 1 h; API access requires Pro ($19.99/month) or higher | not run | n/a | Cloud, location not documented [VERIFY] | Terms license Tembra to process content to provide the service and say stored content is kept in the account; training use not stated [VERIFY]. | Proprietary; [VERIFY] embedding rights |  |
| ASR.GE | cloud API | $2.32 (range $2.32 to $9.67) | 6 GEL/h with correction=none, converted at NBG official rate | not run | n/a | Cloud, location not documented [VERIFY] | [VERIFY] no public retention or training terms found. | Proprietary; no public license terms found; [VERIFY] |  |
| OpenAI gpt-4o-transcribe | cloud API | [VERIFY] | token-billed; no hourly price published on the model page | not run | n/a | Cloud, US / global default | API data not used to train OpenAI models unless opted in. | Commercial API; Yes; deprecated |  |
| OpenAI Whisper large-v3 (open weights) | open weights | not computed | compute only, excludes engineering; not computed because RTFx was not measured | not run | n/a | On-device / local | Not applicable (local inference). | Apache-2.0 (HF card) / MIT (repo); Yes |  |
| Meta Omnilingual ASR CTC 1B v2 | open weights | not computed | compute only, excludes engineering; not computed because RTFx was not measured | not run | n/a | On-device / local | Not applicable (local inference). | Apache-2.0; Yes |  |
| Meta Omnilingual ASR 7B LLM | open weights | not computed | compute only, excludes engineering; not computed because RTFx was not measured | not run | n/a | On-device / local | Not applicable (local inference). | Apache-2.0; Yes |  |
| BuzzASR Georgian (Whisper large-v3 fine-tune) | open weights | not computed | compute only, excludes engineering; not computed because RTFx was not measured | not run | n/a | On-device / local | Not applicable (local inference). | MIT; Yes |  |
| Georgian Whisper Medium MEI | open weights | not computed | compute only, excludes engineering; not computed because RTFx was not measured | not run | n/a | On-device / local | Not applicable (local inference). | Apache-2.0; Yes |  |
| Moonshine Base Georgian v1 | open weights | not computed | compute only, excludes engineering; not computed because RTFx was not measured | not run | n/a | On-device / local | Not applicable (local inference). | MIT; Yes |  |
| SeamlessM4T v2 large | open weights | not computed | compute only, excludes engineering; not computed because RTFx was not measured | not run | n/a | On-device / local | Not applicable (local inference). | CC-BY-NC-4.0; No (non-commercial) |  |
| EchoesML Georgian-NeMo | open weights | not computed | compute only, excludes engineering; not computed because RTFx was not measured | not run | n/a | On-device / local | Not applicable (local inference). | research and educational use only; No |  |

## Price notes and sources

- **ElevenLabs Scribe v3**: $0.20/h batch; realtime Scribe v3 Live / v2 Realtime $0.22/h. Keyterm prompting add-on $0.050/h. Price source: <https://elevenlabs.io/pricing/api>, checked 2026-12-29. Location: Standard: customer data hosted/stored in the U.S. EU, India, Singapore residency are Enterprise isolated environments; EU processing-only restriction needs Zero Retention Mode.
- **GigaAM Multilingual v2**: $0.357/h instance / RTFx 13.533 = $0.0264 per audio hour. Compute only, excludes engineering. Price source: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>, checked 2026-12-29. Location: Runs on hardware you control; audio does not leave it.
- **ElevenLabs Scribe v2**: $0.20/h batch; realtime Scribe v3 Live / v2 Realtime $0.22/h. Keyterm prompting add-on $0.050/h. Price source: <https://elevenlabs.io/pricing/api>, checked 2026-12-29. Location: Standard: customer data hosted/stored in the U.S. EU, India, Singapore residency are Enterprise isolated environments; EU processing-only restriction needs Zero Retention Mode.
- **Telegram TinyASR (ka-hy INT4)**: $0.357/h instance / RTFx 43.933 = $0.0081 per audio hour. Compute only, excludes engineering. Price source: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>, checked 2026-12-29. Location: Runs on hardware you control; audio does not leave it.
- **lukab/ka-fastconformer**: $0.357/h instance / RTFx 45.284 = $0.0079 per audio hour. Compute only, excludes engineering. Price source: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>, checked 2026-12-29. Location: Runs on hardware you control; audio does not leave it.
- **NVIDIA FastConformer Hybrid Large (ka)**: $0.357/h instance / RTFx 46.147 = $0.0077 per audio hour. Compute only, excludes engineering. Price source: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>, checked 2026-12-29. Location: Runs on hardware you control; audio does not leave it.
- **lukab/ka-omniasr-ctc-1b**: $0.357/h instance / RTFx 5.816 = $0.0614 per audio hour. Compute only, excludes engineering. Price source: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>, checked 2026-12-29. Location: Runs on hardware you control; audio does not leave it.
- **Meta MMS-1b-all (kat adapter)**: $0.357/h instance / RTFx 6.819 = $0.0524 per audio hour. Compute only, excludes engineering. Price source: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>, checked 2026-12-29. Location: Runs on hardware you control; audio does not leave it.
- **Meta Omnilingual ASR CTC 300M v2**: $0.357/h instance / RTFx 17.741 = $0.0201 per audio hour. Compute only, excludes engineering. Price source: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>, checked 2026-12-29. Location: Runs on hardware you control; audio does not leave it.
- **Wav2Vec2-XLSR-53 Georgian (m3hrdadfi)**: $0.357/h instance / RTFx 16.088 = $0.0222 per audio hour. Compute only, excludes engineering. Price source: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>, checked 2026-12-29. Location: Runs on hardware you control; audio does not leave it.
- **OpenAI Whisper large-v3-turbo**: $0.357/h instance / RTFx 2.256 = $0.1582 per audio hour. Compute only, excludes engineering. Price source: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>, checked 2026-12-29. Location: Runs on hardware you control; audio does not leave it.
- **AssemblyAI Universal-2 (Georgian)**: $0.15/h pre-recorded; speaker diarization +$0.02/h. Price source: <https://www.assemblyai.com/pricing>, checked 2026-12-29. Location: Default US endpoint; EU endpoint api.eu.assemblyai.com processes audio and transcripts in the EU. Not run: No key; terms restrict benchmarking. Benchmark note: Terms prohibit competitive analysis or benchmarking. List price only.
- **Microsoft Azure AI Speech (ka-GE)**: Batch $0.18/h; fast transcription $0.36/h; real-time $1.00/h. Same prices in East US and West Europe. Price source: <https://azure.microsoft.com/en-us/pricing/details/speech/>, checked 2026-12-29. Location: Regional Azure Speech resources, e.g. East US or West Europe. Not run: No Azure key configured.
- **Google Gemini Transcribe 1**: Paid tier $1.25/1M audio input tokens ($0.0019/min) + $7.50/1M text output tokens ($0.0013/min); Google's blended estimate ~$0.0032/min ($0.19/h). Price source: <https://ai.google.dev/gemini-api/docs/pricing>, checked 2026-12-29. Location: Gemini API global endpoint; paid services required for users in the EEA, UK, Switzerland. Not run: No key configured.
- **ElevenLabs Scribe v3 Live**: $0.22/h realtime. Georgian support for Live specifically [VERIFY]. Price source: <https://elevenlabs.io/pricing/api>, checked 2026-12-29. Location: Standard: customer data hosted/stored in the U.S.; residency Enterprise. Not run: Not benchmarked (realtime variant).
- **Deepgram Nova-3 (ka, monolingual)**: Pre-recorded $0.0043/min = $0.258/h; streaming promo $0.0048/min = $0.288/h (pay as you go). Growth plan lower. Price source: <https://deepgram.com/pricing>, checked 2026-12-29. Location: EU endpoint api.eu.deepgram.com; requests are never routed outside the EU. Global endpoint has no residency guarantee. Not run: No key; terms restrict benchmarking. Benchmark note: Terms prohibit competitive purposes, including benchmarking and competitive analysis. List price only.
- **OpenAI gpt-transcribe**: $0.0045/min = $0.27/h. Georgian support not explicitly listed by OpenAI [VERIFY]. Price source: <https://developers.openai.com/api/docs/models/gpt-transcribe>, checked 2026-12-29. Location: Global API; data residency for eligible customers [VERIFY for transcription]. Not run: No OpenAI key configured.
- **Amazon Transcribe (ka-GE)**: Batch $0.0001/s = $0.36/h; streaming $0.0001667/s = $0.60/h. Tiered discounts above 250,000 min/month. Price source: <https://aws.amazon.com/transcribe/pricing/>, <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/transcribe/current/us-east-1/index.json>, checked 2026-12-29. Location: Regional AWS endpoints; ka-GE streaming not available in 5 regions. Not run: No AWS credentials configured.
- **OpenAI whisper-1 (API)**: $0.006/min = $0.36/h. Deprecated; shuts down 2027-02-26. Price source: <https://developers.openai.com/api/docs/models/whisper-1>, <https://developers.openai.com/api/docs/deprecations>, checked 2026-12-29. Location: Global API. Not run: No OpenAI key configured.
- **Google Cloud Speech-to-Text Chirp 3 (ka-GE)**: $0.016/min = $0.96/h standard; dynamic batch $0.003/min = $0.18/h. The pricing footnote names 'chirp' among standard models, not chirp_2 or chirp_3 [VERIFY for Chirp 3]. Volume tiers lower the standard rate above 500,000 min/month. Price source: <https://cloud.google.com/speech-to-text/pricing>, checked 2026-12-29. Location: ka-GE on chirp_3 is offered in the eu and us multi-regions; regional endpoint required. Not run: Speech-to-Text API not enabled in Google Cloud (owner action needed).
- **Tembra Georgian ASR (competing vendor)**: Top-up $1.89/h. Subscription credits (1 credit = 1 minute): Pro $19.99 / 20 h = $1.00/h; $89.99 / 100 h = $0.90/h; $399.99 / 500 h = $0.80/h. Range $0.80 to $1.89/h. Price source: <https://tembra.ai/api/pricing>, checked 2026-12-29. Location: Processing location not documented [VERIFY]. Not run: Competing vendor; not run by our harness. Its own FLEURS figures are vendor-run, unreproduced, and not used here..
- **ASR.GE**: Vendor lists GEL only: 6 GEL/h (correction=none), 25 GEL/h (grammar or spoken correction). Converted at NBG rate 1 USD = 2.5859 GEL (valid from 2026-12-30): $2.32 to $9.67/h. Price source: <https://asr.ge/georgian-speech-to-text-api>, <https://nbg.gov.ge/gw/api/ct/monetarypolicy/currencies/en/json/?currencies=USD>, checked 2026-12-29. Location: Single vendor endpoint asr.ge; processing location not documented [VERIFY]. Not run: Not run by our harness.
- **OpenAI gpt-4o-transcribe**: Audio input $6.00/1M tokens, text output $10.00/1M tokens. Earlier internal note of ~$0.36/h estimated is not shown on the live model page [VERIFY]. Deprecated; shuts down 2027-02-26. Georgian support [VERIFY]. Price source: <https://developers.openai.com/api/docs/models/gpt-4o-transcribe>, <https://developers.openai.com/api/docs/deprecations>, checked 2026-12-29. Location: Global API. Not run: No OpenAI key configured.
- **OpenAI Whisper large-v3 (open weights)**: Free weights. Compute cost not computed: no measured RTFx on our box. Price source: n/a, checked 2026-12-29. Location: Runs on hardware you control. Not run: Skipped: pilot RTF 1.776 exceeded the CPU budget.
- **Meta Omnilingual ASR CTC 1B v2**: Free weights. Compute cost not computed: no measured RTFx on our box. Price source: n/a, checked 2026-12-29. Location: Runs on hardware you control. Not run: Not run by our harness.
- **Meta Omnilingual ASR 7B LLM**: Free weights. Compute cost not computed: no measured RTFx on our box. Price source: n/a, checked 2026-12-29. Location: Runs on hardware you control. Not run: Not run by our harness.
- **BuzzASR Georgian (Whisper large-v3 fine-tune)**: Free weights. Compute cost not computed: no measured RTFx on our box. Price source: n/a, checked 2026-12-29. Location: Runs on hardware you control. Not run: Not run by our harness.
- **Georgian Whisper Medium MEI**: Free weights. Compute cost not computed: no measured RTFx on our box. Price source: n/a, checked 2026-12-29. Location: Runs on hardware you control. Not run: Not run by our harness.
- **Moonshine Base Georgian v1**: Free weights. Compute cost not computed: no measured RTFx on our box. Price source: n/a, checked 2026-12-29. Location: Runs on hardware you control. Not run: Not run by our harness.
- **SeamlessM4T v2 large**: Free weights. Compute cost not computed: no measured RTFx on our box. Price source: n/a, checked 2026-12-29. Location: Runs on hardware you control. Not run: Not run by our harness.
- **EchoesML Georgian-NeMo**: Free weights. Compute cost not computed: no measured RTFx on our box. Price source: n/a, checked 2026-12-29. Location: Runs on hardware you control. Not run: Not run by our harness.

## Frontiers

- Point-estimate frontier, all measured: nvidia_fastconformer_ka, lukab_fastconformer_ka, tinyasr_ka, gigaam_multilingual_v2, elevenlabs_scribe_v3
- Tie-aware frontier, all measured: nvidia_fastconformer_ka, gigaam_multilingual_v2
- Point-estimate frontier, commercial-use OK only: nvidia_fastconformer_ka, lukab_fastconformer_ka, tinyasr_ka, gigaam_multilingual_v2, elevenlabs_scribe_v3
- Tie-aware frontier, commercial-use OK only: nvidia_fastconformer_ka, gigaam_multilingual_v2
- Tie-aware rule: A dominates B if A is cheaper and A is either tied with B (overlapping 95% CIs) or has lower WER. Ties stay ties, so a costlier model gets no credit for a lower point WER inside a tie.

## Not included

- Speechmatics: Georgian not in supported-languages list (commercial_use.md, checked 2026-12-29)
- Soniox STT: Georgian not in supported-languages list (commercial_use.md, checked 2026-12-29)
- Qwen-Audio-3.1-ASR: Georgian not among the 30 listed languages (commercial_use.md, checked 2026-12-29)
- NVIDIA Canary-1b-v2 / Parakeet-tdt-0.6b-v3: Do not support Georgian (models.json)
- ElevenLabs Scribe v1: Deprecated; not on current pricing page

No new paid API runs were made. Deepgram and AssemblyAI appear with list price only; their terms restrict benchmarking.

## All source URLs (checked 2026-12-29)

- elevenlabs: <https://elevenlabs.io/pricing/api>
- elevenlabs_residency: <https://elevenlabs.io/docs/overview/administration/data-residency>
- elevenlabs_zrm: <https://elevenlabs.io/docs/eleven-api/resources/zero-retention-mode>
- google: <https://cloud.google.com/speech-to-text/pricing>
- google_langs: <https://docs.cloud.google.com/speech-to-text/docs/speech-to-text-supported-languages>
- google_chirp3: <https://cloud.google.com/speech-to-text/v2/docs/chirp_3-model>
- azure: <https://azure.microsoft.com/en-us/pricing/details/speech/>
- aws: <https://aws.amazon.com/transcribe/pricing/>
- aws_pricelist: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/transcribe/current/us-east-1/index.json>
- aws_optout: <https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_ai-opt-out.html>
- deepgram: <https://deepgram.com/pricing>
- deepgram_regions: <https://developers.deepgram.com/reference/regional-endpoints>
- deepgram_terms: <https://deepgram.com/terms>
- assemblyai: <https://www.assemblyai.com/pricing>
- assemblyai_regions: <https://www.assemblyai.com/docs/pre-recorded-audio/select-the-region>
- assemblyai_terms: <https://www.assemblyai.com/legal/terms-of-service>
- openai_pricing: <https://developers.openai.com/api/docs/pricing>
- openai_gpt_transcribe: <https://developers.openai.com/api/docs/models/gpt-transcribe>
- openai_gpt4o_transcribe: <https://developers.openai.com/api/docs/models/gpt-4o-transcribe>
- openai_whisper1: <https://developers.openai.com/api/docs/models/whisper-1>
- openai_data: <https://developers.openai.com/api/docs/guides/your-data>
- openai_deprecations: <https://developers.openai.com/api/docs/deprecations>
- gemini_pricing: <https://ai.google.dev/gemini-api/docs/pricing>
- gemini_terms: <https://ai.google.dev/gemini-api/terms>
- tembra: <https://tembra.ai/api/pricing>
- tembra_terms: <https://tembra.ai/legal/2026-12-13.1/terms>
- asrge: <https://asr.ge/georgian-speech-to-text-api>
- nbg: <https://nbg.gov.ge/gw/api/ct/monetarypolicy/currencies/en/json/?currencies=USD>
- ec2_instance: <https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json>

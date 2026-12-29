#!/usr/bin/env python3
"""Build analysis/cost_map.json and analysis/cost_map.md.
WER/CI/ties/RTFx come from research_page_data.json (brano-harness). Prices are list prices
re-checked on live vendor pages on 2026-12-29 (captures in analysis/cost_map_live/)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "research_page_data.json").read_text())
FULL = {m["model"]: m for m in DATA["slices"]["full"]}
CHECKED = "2026-12-29"

INSTANCE_USD_PER_HOUR = 0.357  # AWS EC2 c7i.2xlarge, 8 vCPU, Linux on-demand, US East (N. Virginia)
INSTANCE = {
    "name": "Amazon EC2 c7i.2xlarge",
    "vcpu": 8,
    "memory": "16 GiB",
    "processor": "Intel Xeon Scalable (Sapphire Rapids)",
    "os": "Linux, shared tenancy, on-demand",
    "region": "US East (N. Virginia)",
    "usd_per_hour": INSTANCE_USD_PER_HOUR,
    "source_url": "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json",
    "source_note": "AWS public EC2 price list, publicationDate 2026-12-28T23:56:59Z (Dec 29 03:56 Asia/Tbilisi); SKU D23DFG4YVGYMSX7G, $0.357 per On Demand Linux c7i.2xlarge Instance Hour",
    "checked": CHECKED,
    "why": "8 vCPU Intel Xeon, matching our 8-vCPU CPU-only Intel Xeon benchmark box. On-demand list price, no savings plan.",
}
NBG_USD_GEL = 2.5859

SRC = {
    "elevenlabs": "https://elevenlabs.io/pricing/api",
    "elevenlabs_residency": "https://elevenlabs.io/docs/overview/administration/data-residency",
    "elevenlabs_zrm": "https://elevenlabs.io/docs/eleven-api/resources/zero-retention-mode",
    "google": "https://cloud.google.com/speech-to-text/pricing",
    "google_langs": "https://docs.cloud.google.com/speech-to-text/docs/speech-to-text-supported-languages",
    "google_chirp3": "https://cloud.google.com/speech-to-text/v2/docs/chirp_3-model",
    "azure": "https://azure.microsoft.com/en-us/pricing/details/speech/",
    "aws": "https://aws.amazon.com/transcribe/pricing/",
    "aws_pricelist": "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/transcribe/current/us-east-1/index.json",
    "aws_optout": "https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_ai-opt-out.html",
    "deepgram": "https://deepgram.com/pricing",
    "deepgram_regions": "https://developers.deepgram.com/reference/regional-endpoints",
    "deepgram_terms": "https://deepgram.com/terms",
    "assemblyai": "https://www.assemblyai.com/pricing",
    "assemblyai_regions": "https://www.assemblyai.com/docs/pre-recorded-audio/select-the-region",
    "assemblyai_terms": "https://www.assemblyai.com/legal/terms-of-service",
    "openai_pricing": "https://developers.openai.com/api/docs/pricing",
    "openai_gpt_transcribe": "https://developers.openai.com/api/docs/models/gpt-transcribe",
    "openai_gpt4o_transcribe": "https://developers.openai.com/api/docs/models/gpt-4o-transcribe",
    "openai_whisper1": "https://developers.openai.com/api/docs/models/whisper-1",
    "openai_data": "https://developers.openai.com/api/docs/guides/your-data",
    "openai_deprecations": "https://developers.openai.com/api/docs/deprecations",
    "gemini_pricing": "https://ai.google.dev/gemini-api/docs/pricing",
    "gemini_terms": "https://ai.google.dev/gemini-api/terms",
    "tembra": "https://tembra.ai/api/pricing",
    "tembra_terms": "https://tembra.ai/legal/2026-12-13.1/terms",
    "asrge": "https://asr.ge/georgian-speech-to-text-api",
    "nbg": "https://nbg.gov.ge/gw/api/ct/monetarypolicy/currencies/en/json/?currencies=USD",
}

LOC_LABEL = {
    "local": "On-device / local",
    "eu_regional": "Cloud, EU or regional endpoint documented",
    "us_global": "Cloud, US / global default",
    "unknown": "Cloud, location not documented [VERIFY]",
}

def measured(bid):
    m = FULL[bid]
    return {
        "wer_pct": m["wer_pct"], "wer_ci_low_pct": m["wer_ci_low_pct"], "wer_ci_high_pct": m["wer_ci_high_pct"],
        "tied_with": m["tied_with"], "rtfx": m["rtfx"], "result_status": m.get("result_status"),
        "license": m["license"], "commercial_use": m["commercial_use_label"],
    }

def open_cost(rtfx):
    return round(INSTANCE_USD_PER_HOUR / rtfx, 4)

rows = []
def add(**kw):
    rows.append(kw)

# ---------------- measured ----------------
for bid, name, short in [
    ("elevenlabs_scribe_v3", "ElevenLabs Scribe v3", "Scribe v3"),
    ("elevenlabs_scribe_v2", "ElevenLabs Scribe v2", "Scribe v2"),
]:
    mm = measured(bid)
    add(id=bid, name=name, short=short, kind="cloud API", measured=True, **mm,
        price_usd_per_audio_hour=0.20, price_low=0.20, price_high=0.20, price_basis="list price, batch (Scribe v3 / v2), pay as you go",
        price_note="$0.20/h batch; realtime Scribe v3 Live / v2 Realtime $0.22/h. Keyterm prompting add-on $0.050/h.",
        price_sources=[SRC["elevenlabs"]], price_checked=CHECKED,
        location="us_global", location_note="Standard: customer data hosted/stored in the U.S. EU, India, Singapore residency are Enterprise isolated environments; EU processing-only restriction needs Zero Retention Mode.",
        location_sources=[SRC["elevenlabs_residency"]],
        training_default="Terms allow use of content to improve models unless opted out; Zero Retention Mode is Enterprise-only.",
        training_sources=[SRC["elevenlabs_zrm"]],
        brano_choice=(bid == "elevenlabs_scribe_v3"))

OPEN = [
    ("gigaam_multilingual_v2", "GigaAM Multilingual v2", "GigaAM v2"),
    ("tinyasr_ka", "Telegram TinyASR (ka-hy INT4)", "TinyASR"),
    ("lukab_fastconformer_ka", "lukab/ka-fastconformer", "lukab FastConformer"),
    ("nvidia_fastconformer_ka", "NVIDIA FastConformer Hybrid Large (ka)", "NVIDIA FastConformer"),
    ("lukab_omniasr_ctc_1b", "lukab/ka-omniasr-ctc-1b", "lukab OmniASR 1B"),
    ("mms_1b_all", "Meta MMS-1b-all (kat adapter)", "MMS-1b-all"),
    ("omniasr_ctc_300m", "Meta Omnilingual ASR CTC 300M v2", "OmniASR 300M"),
    ("xlsr_georgian_m3hrdadfi", "Wav2Vec2-XLSR-53 Georgian (m3hrdadfi)", "XLSR-53 ka"),
    ("whisper_large_v3_turbo", "OpenAI Whisper large-v3-turbo", "Whisper turbo"),
]
for bid, name, short in OPEN:
    mm = measured(bid)
    c = open_cost(mm["rtfx"])
    add(id=bid, name=name, short=short, kind="open weights", measured=True, **mm,
        price_usd_per_audio_hour=c, price_low=c, price_high=c,
        price_basis="compute only, excludes engineering",
        price_note=f"${INSTANCE_USD_PER_HOUR}/h instance / RTFx {mm['rtfx']} = ${c:.4f} per audio hour. Compute only, excludes engineering.",
        price_sources=[INSTANCE["source_url"]], price_checked=CHECKED,
        location="local", location_note="Runs on hardware you control; audio does not leave it.",
        location_sources=[],
        training_default="Not applicable (local inference).",
        training_sources=[], brano_choice=False)

# ---------------- not run: cloud APIs ----------------
def notrun(**kw):
    base = dict(measured=False, wer_pct=None, wer_ci_low_pct=None, wer_ci_high_pct=None, tied_with=[], rtfx=None,
                brano_choice=False, price_checked=CHECKED)
    base.update(kw)
    rows.append(base)

notrun(id="google_chirp_3", name="Google Cloud Speech-to-Text Chirp 3 (ka-GE)", short="Chirp 3", kind="cloud API",
       price_usd_per_audio_hour=0.96, price_low=0.18, price_high=0.96,
       price_basis="V2 standard recognition, first 500,000 min/month",
       price_note="$0.016/min = $0.96/h standard; dynamic batch $0.003/min = $0.18/h. The pricing footnote names 'chirp' among standard models, not chirp_2 or chirp_3 [VERIFY for Chirp 3]. Volume tiers lower the standard rate above 500,000 min/month.",
       price_sources=[SRC["google"]],
       location="eu_regional", location_note="ka-GE on chirp_3 is offered in the eu and us multi-regions; regional endpoint required.",
       location_sources=[SRC["google_langs"], SRC["google_chirp3"]],
       training_default="Not used to train Google models unless the customer opts into data logging (per earlier docs check in feature_comparison.md).",
       training_sources=[], license="Commercial API", commercial_use="Yes, under Google Cloud terms",
       not_run_reason="Speech-to-Text API not enabled in Google Cloud (owner action needed)", benchmark_restriction=None)
notrun(id="azure_speech", name="Microsoft Azure AI Speech (ka-GE)", short="Azure Speech", kind="cloud API",
       price_usd_per_audio_hour=0.18, price_low=0.18, price_high=1.00,
       price_basis="batch transcription, East US and West Europe",
       price_note="Batch $0.18/h; fast transcription $0.36/h; real-time $1.00/h. Same prices in East US and West Europe.",
       price_sources=[SRC["azure"]],
       location="eu_regional", location_note="Regional Azure Speech resources, e.g. East US or West Europe.",
       location_sources=[SRC["azure"]],
       training_default="Standard tier does not use customer audio to train Microsoft models (per earlier docs check in feature_comparison.md).",
       training_sources=[], license="Commercial API", commercial_use="Yes; terms prohibit building a competing product",
       not_run_reason="No Azure key configured", benchmark_restriction=None)
notrun(id="aws_transcribe", name="Amazon Transcribe (ka-GE)", short="AWS Transcribe", kind="cloud API",
       price_usd_per_audio_hour=0.36, price_low=0.36, price_high=0.60,
       price_basis="standard batch, US East (N. Virginia), first tier",
       price_note="Batch $0.0001/s = $0.36/h; streaming $0.0001667/s = $0.60/h. Tiered discounts above 250,000 min/month.",
       price_sources=[SRC["aws"], SRC["aws_pricelist"]],
       location="eu_regional", location_note="Regional AWS endpoints; ka-GE streaming not available in 5 regions.",
       location_sources=["https://docs.aws.amazon.com/transcribe/latest/dg/supported-languages.html"],
       training_default="AWS may use and store content for service improvement unless an AWS Organizations AI services opt-out policy is set.",
       training_sources=[SRC["aws_optout"]], license="Commercial API", commercial_use="Yes, under AWS terms",
       not_run_reason="No AWS credentials configured", benchmark_restriction=None)
notrun(id="deepgram_nova3", name="Deepgram Nova-3 (ka, monolingual)", short="Deepgram Nova-3", kind="cloud API",
       price_usd_per_audio_hour=0.258, price_low=0.258, price_high=0.288,
       price_basis="pre-recorded, pay as you go",
       price_note="Pre-recorded $0.0043/min = $0.258/h; streaming promo $0.0048/min = $0.288/h (pay as you go). Growth plan lower.",
       price_sources=[SRC["deepgram"]],
       location="eu_regional", location_note="EU endpoint api.eu.deepgram.com; requests are never routed outside the EU. Global endpoint has no residency guarantee.",
       location_sources=[SRC["deepgram_regions"]],
       training_default="Terms allow use of content to improve services (Model Improvement Program); opt-out needs an eligible plan [VERIFY].",
       training_sources=[SRC["deepgram_terms"]], license="Commercial API", commercial_use="Yes; terms prohibit benchmarking and competitive analysis",
       not_run_reason="No key; terms restrict benchmarking", benchmark_restriction="Terms prohibit competitive purposes, including benchmarking and competitive analysis. List price only.")
notrun(id="assemblyai_universal2", name="AssemblyAI Universal-2 (Georgian)", short="AssemblyAI U-2", kind="cloud API",
       price_usd_per_audio_hour=0.15, price_low=0.15, price_high=0.17,
       price_basis="pre-recorded, pay as you go",
       price_note="$0.15/h pre-recorded; speaker diarization +$0.02/h.",
       price_sources=[SRC["assemblyai"]],
       location="eu_regional", location_note="Default US endpoint; EU endpoint api.eu.assemblyai.com processes audio and transcripts in the EU.",
       location_sources=[SRC["assemblyai_regions"]],
       training_default="Zero data retention on eligible plans; standard-tier training use [VERIFY].",
       training_sources=[SRC["assemblyai_terms"]], license="Commercial API", commercial_use="Conditional [VERIFY] embedding rights; terms prohibit benchmarking",
       not_run_reason="No key; terms restrict benchmarking", benchmark_restriction="Terms prohibit competitive analysis or benchmarking. List price only.")
notrun(id="gemini_transcribe_1", name="Google Gemini Transcribe 1", short="Gemini Transcribe 1", kind="cloud API",
       price_usd_per_audio_hour=0.19, price_low=0.19, price_high=0.19,
       price_basis="Google's blended estimate, paid tier, token-billed",
       price_note="Paid tier $1.25/1M audio input tokens ($0.0019/min) + $7.50/1M text output tokens ($0.0013/min); Google's blended estimate ~$0.0032/min ($0.19/h).",
       price_sources=[SRC["gemini_pricing"]],
       location="us_global", location_note="Gemini API global endpoint; paid services required for users in the EEA, UK, Switzerland.",
       location_sources=[SRC["gemini_terms"]],
       training_default="Paid tier: not used to improve Google products. Free tier: used to improve products.",
       training_sources=[SRC["gemini_terms"], SRC["gemini_pricing"]], license="Commercial API", commercial_use="Yes, professional or business purposes",
       not_run_reason="No key configured", benchmark_restriction=None)
notrun(id="openai_gpt_transcribe", name="OpenAI gpt-transcribe", short="gpt-transcribe", kind="cloud API",
       price_usd_per_audio_hour=0.27, price_low=0.27, price_high=0.27,
       price_basis="per minute of audio",
       price_note="$0.0045/min = $0.27/h. Georgian support not explicitly listed by OpenAI [VERIFY].",
       price_sources=[SRC["openai_gpt_transcribe"]],
       location="us_global", location_note="Global API; data residency for eligible customers [VERIFY for transcription].",
       location_sources=[SRC["openai_data"]],
       training_default="API data not used to train OpenAI models unless opted in; /v1/audio/transcriptions abuse-monitoring retention: none.",
       training_sources=[SRC["openai_data"]], license="Commercial API", commercial_use="Yes, under OpenAI Services Agreement",
       not_run_reason="No OpenAI key configured", benchmark_restriction=None, georgian_support="[VERIFY]")
notrun(id="openai_whisper1", name="OpenAI whisper-1 (API)", short="whisper-1 API", kind="cloud API",
       price_usd_per_audio_hour=0.36, price_low=0.36, price_high=0.36,
       price_basis="per minute of audio",
       price_note="$0.006/min = $0.36/h. Deprecated; shuts down 2027-02-26.",
       price_sources=[SRC["openai_whisper1"], SRC["openai_deprecations"]],
       location="us_global", location_note="Global API.", location_sources=[SRC["openai_data"]],
       training_default="API data not used to train OpenAI models unless opted in.", training_sources=[SRC["openai_data"]],
       license="Commercial API", commercial_use="Yes; deprecated",
       not_run_reason="No OpenAI key configured", benchmark_restriction=None)
notrun(id="openai_gpt4o_transcribe", name="OpenAI gpt-4o-transcribe", short="gpt-4o-transcribe", kind="cloud API",
       price_usd_per_audio_hour=None, price_low=None, price_high=None,
       price_basis="token-billed; no hourly price published on the model page",
       price_note="Audio input $6.00/1M tokens, text output $10.00/1M tokens. Earlier internal note of ~$0.36/h estimated is not shown on the live model page [VERIFY]. Deprecated; shuts down 2027-02-26. Georgian support [VERIFY].",
       price_sources=[SRC["openai_gpt4o_transcribe"], SRC["openai_deprecations"]],
       location="us_global", location_note="Global API.", location_sources=[SRC["openai_data"]],
       training_default="API data not used to train OpenAI models unless opted in.", training_sources=[SRC["openai_data"]],
       license="Commercial API", commercial_use="Yes; deprecated",
       not_run_reason="No OpenAI key configured", benchmark_restriction=None, georgian_support="[VERIFY]")
notrun(id="elevenlabs_scribe_v3_live", name="ElevenLabs Scribe v3 Live", short="Scribe v3 Live", kind="cloud API",
       price_usd_per_audio_hour=0.22, price_low=0.22, price_high=0.22, price_basis="realtime list price",
       price_note="$0.22/h realtime. Georgian support for Live specifically [VERIFY].",
       price_sources=[SRC["elevenlabs"]],
       location="us_global", location_note="Standard: customer data hosted/stored in the U.S.; residency Enterprise.",
       location_sources=[SRC["elevenlabs_residency"]],
       training_default="Terms allow model improvement unless opted out; ZRM Enterprise-only.", training_sources=[SRC["elevenlabs_zrm"]],
       license="Commercial API", commercial_use="Conditional (paid plan required)",
       not_run_reason="Not benchmarked (realtime variant)", benchmark_restriction=None, georgian_support="[VERIFY]")
tembra_plans = {"topup": 1.89, "pro_19.99_for_20h": round(19.99/20, 4), "b100": round(89.99/100, 4), "b500": round(399.99/500, 4)}
notrun(id="tembra", name="Tembra Georgian ASR (competing vendor)", short="Tembra", kind="cloud API",
       price_usd_per_audio_hour=1.89, price_low=tembra_plans["b500"], price_high=1.89,
       price_basis="top-up, minimum 1 h; API access requires Pro ($19.99/month) or higher",
       price_note=f"Top-up $1.89/h. Subscription credits (1 credit = 1 minute): Pro $19.99 / 20 h = ${tembra_plans['pro_19.99_for_20h']:.2f}/h; $89.99 / 100 h = ${tembra_plans['b100']:.2f}/h; $399.99 / 500 h = ${tembra_plans['b500']:.2f}/h. Range ${tembra_plans['b500']:.2f} to $1.89/h.",
       price_sources=[SRC["tembra"]],
       location="unknown", location_note="Processing location not documented [VERIFY].",
       location_sources=[SRC["tembra_terms"]],
       training_default="Terms license Tembra to process content to provide the service and say stored content is kept in the account; training use not stated [VERIFY].",
       training_sources=[SRC["tembra_terms"]], license="Proprietary", commercial_use="[VERIFY] embedding rights",
       not_run_reason="Competing vendor; not run by our harness. Its own FLEURS figures are vendor-run, unreproduced, and not used here.", benchmark_restriction=None)
asr_lo = round(6 / NBG_USD_GEL, 4); asr_hi = round(25 / NBG_USD_GEL, 4)
notrun(id="asr_ge", name="ASR.GE", short="ASR.GE", kind="cloud API",
       price_usd_per_audio_hour=asr_lo, price_low=asr_lo, price_high=asr_hi,
       price_basis="6 GEL/h with correction=none, converted at NBG official rate",
       price_note=f"Vendor lists GEL only: 6 GEL/h (correction=none), 25 GEL/h (grammar or spoken correction). Converted at NBG rate 1 USD = {NBG_USD_GEL} GEL (valid from 2026-12-30): ${asr_lo:.2f} to ${asr_hi:.2f}/h.",
       price_sources=[SRC["asrge"], SRC["nbg"]],
       location="unknown", location_note="Single vendor endpoint asr.ge; processing location not documented [VERIFY].",
       location_sources=[SRC["asrge"]],
       training_default="[VERIFY] no public retention or training terms found.", training_sources=[SRC["asrge"]],
       license="Proprietary; no public license terms found", commercial_use="[VERIFY]",
       not_run_reason="Not run by our harness", benchmark_restriction=None)

# open models not run: no measured RTFx, so no compute cost
for oid, name, short, lic, com, why in [
    ("whisper_large_v3", "OpenAI Whisper large-v3 (open weights)", "Whisper large-v3", "Apache-2.0 (HF card) / MIT (repo)", "Yes", "Skipped: pilot RTF 1.776 exceeded the CPU budget"),
    ("omniasr_ctc_1b_v2", "Meta Omnilingual ASR CTC 1B v2", "OmniASR 1B v2", "Apache-2.0", "Yes", "Not run by our harness"),
    ("omniasr_llm_7b", "Meta Omnilingual ASR 7B LLM", "OmniASR 7B", "Apache-2.0", "Yes", "Not run by our harness"),
    ("buzzasr_ka", "BuzzASR Georgian (Whisper large-v3 fine-tune)", "BuzzASR ka", "MIT", "Yes", "Not run by our harness"),
    ("whisper_medium_mei", "Georgian Whisper Medium MEI", "Whisper Medium MEI", "Apache-2.0", "Yes", "Not run by our harness"),
    ("moonshine_base_ka", "Moonshine Base Georgian v1", "Moonshine ka", "MIT", "Yes", "Not run by our harness"),
    ("seamlessm4t_v2", "SeamlessM4T v2 large", "SeamlessM4T v2", "CC-BY-NC-4.0", "No (non-commercial)", "Not run by our harness"),
    ("echoesml_nemo", "EchoesML Georgian-NeMo", "EchoesML NeMo", "research and educational use only", "No", "Not run by our harness"),
]:
    notrun(id=oid, name=name, short=short, kind="open weights",
           price_usd_per_audio_hour=None, price_low=None, price_high=None,
           price_basis="compute only, excludes engineering; not computed because RTFx was not measured",
           price_note="Free weights. Compute cost not computed: no measured RTFx on our box.",
           price_sources=[], location="local", location_note="Runs on hardware you control.", location_sources=[],
           training_default="Not applicable (local inference).", training_sources=[],
           license=lic, commercial_use=com, not_run_reason=why, benchmark_restriction=None)

# ---------------- frontiers ----------------
meas = [r for r in rows if r["measured"]]
byid = {r["id"]: r for r in rows}
def tied(a, b):
    return b["id"] in a["tied_with"] or a["id"] in b["tied_with"]

def point_frontier(rs):
    out = []
    for a in rs:
        dom = any(b is not a and b["price_usd_per_audio_hour"] <= a["price_usd_per_audio_hour"] and b["wer_pct"] <= a["wer_pct"]
                  and (b["price_usd_per_audio_hour"] < a["price_usd_per_audio_hour"] or b["wer_pct"] < a["wer_pct"]) for b in rs)
        if not dom: out.append(a["id"])
    return sorted(out, key=lambda i: byid[i]["price_usd_per_audio_hour"])

def tie_frontier(rs):
    # a dominates b if a is cheaper and a is either tied with b or has lower WER and is not tied with b
    out = []
    for b in rs:
        dom = any(a is not b and a["price_usd_per_audio_hour"] < b["price_usd_per_audio_hour"]
                  and (tied(a, b) or a["wer_pct"] < b["wer_pct"]) for a in rs)
        if not dom: out.append(b["id"])
    return sorted(out, key=lambda i: byid[i]["price_usd_per_audio_hour"])

commercial_ok = lambda r: not str(r["commercial_use"]).lower().startswith("no")
pf_all = point_frontier(meas)
tf_all = tie_frontier(meas)
meas_com = [r for r in meas if commercial_ok(r)]
pf_com = point_frontier(meas_com)
tf_com = tie_frontier(meas_com)
for r in rows:
    r["location_label"] = LOC_LABEL[r["location"]]
    r["frontier_point_estimate"] = r["id"] in pf_all
    r["frontier_tie_aware"] = r["id"] in tf_all

excluded = [
    {"name": "Speechmatics", "reason": "Georgian not in supported-languages list (commercial_use.md, checked 2026-12-29)"},
    {"name": "Soniox STT", "reason": "Georgian not in supported-languages list (commercial_use.md, checked 2026-12-29)"},
    {"name": "Qwen-Audio-3.1-ASR", "reason": "Georgian not among the 30 listed languages (commercial_use.md, checked 2026-12-29)"},
    {"name": "NVIDIA Canary-1b-v2 / Parakeet-tdt-0.6b-v3", "reason": "Do not support Georgian (models.json)"},
    {"name": "ElevenLabs Scribe v1", "reason": "Deprecated; not on current pricing page"},
]

out = {
    "title": "Accuracy vs cost vs privacy map, Georgian speech-to-text",
    "generated": "2026-12-29 Asia/Tbilisi",
    "disclosure": "Brano uses ElevenLabs Scribe.",
    "wer_source": "research_page_data.json, slice full, FLEURS ka_ge test, 979 clips, sentence-cluster bootstrap 95% CI",
    "tie_rule": DATA["meta"]["tie_rule"],
    "compute_cost": {
        "formula": "compute USD per audio hour = instance USD per hour / RTFx, where RTFx = audio seconds / processing seconds measured by brano-harness on the 8-vCPU CPU-only box",
        "label": "compute only, excludes engineering",
        "instance": INSTANCE,
    },
    "api_price_rule": "Plotted API price = pay-as-you-go list price for pre-recorded/batch transcription. Ranges (batch to streaming/real-time, or plan tiers) are recorded in price_low/price_high.",
    "fx": {"usd_gel": NBG_USD_GEL, "source": SRC["nbg"], "note": "NBG official rate valid from 2026-12-30", "checked": CHECKED},
    "frontier": {
        "definition_point_estimate": "Not dominated on (price, point WER).",
        "definition_tie_aware": "A dominates B if A is cheaper and A is either tied with B (overlapping 95% CIs) or has lower WER. Ties stay ties, so a costlier model gets no credit for a lower point WER inside a tie.",
        "point_estimate_all_measured": pf_all,
        "tie_aware_all_measured": tf_all,
        "point_estimate_commercial_ok": pf_com,
        "tie_aware_commercial_ok": tf_com,
    },
    "paid_api_runs": "None. No new paid API calls were made for this slide.",
    "sources_checked": CHECKED,
    "sources": SRC,
    "systems": rows,
    "excluded_not_georgian_or_deprecated": excluded,
}
(ROOT / "analysis/cost_map.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))

# ---------------- markdown ----------------
def fprice(r):
    if r["price_usd_per_audio_hour"] is None:
        return "[VERIFY]" if r["kind"] == "cloud API" else "not computed"
    lo, hi = r["price_low"], r["price_high"]
    s = f"${r['price_usd_per_audio_hour']:.3f}".rstrip("0").rstrip(".")
    if lo is not None and hi is not None and abs(hi - lo) > 1e-9:
        s += f" (range ${lo:.2f} to ${hi:.2f})"
    return s
def fwer(r):
    if not r["measured"]:
        return "not run"
    s = f"{r['wer_pct']:.2f}% [{r['wer_ci_low_pct']:.2f}, {r['wer_ci_high_pct']:.2f}]"
    if r.get("result_status") == "not_usable_for_georgian":
        s += " (not usable)"
    return s

L = []
L.append("# Accuracy vs cost vs privacy: Georgian speech-to-text dataset")
L.append("")
L.append("Generated 2026-12-29 (Asia/Tbilisi). Brano uses ElevenLabs Scribe. Nothing here is published.")
L.append("")
L.append("WER is from our harness on FLEURS ka_ge test (979 clips), slice full, with sentence-cluster bootstrap 95% CIs. " + DATA["meta"]["tie_rule"])
L.append("")
L.append("## Compute-only cost for open models")
L.append("")
L.append(f"Formula: compute USD per audio hour = instance USD per hour / RTFx. RTFx = audio seconds / processing seconds, measured by brano-harness on our 8-vCPU CPU-only Intel Xeon box.")
L.append(f"Instance: {INSTANCE['name']}, {INSTANCE['vcpu']} vCPU, {INSTANCE['memory']}, {INSTANCE['processor']}, {INSTANCE['os']}, {INSTANCE['region']}: ${INSTANCE['usd_per_hour']}/h. {INSTANCE['source_note']}. Source: <{INSTANCE['source_url']}>, checked {CHECKED}.")
L.append("Label: compute only, excludes engineering. API RTFx is not used for cost; APIs use list price.")
L.append("")
L.append("## Dataset")
L.append("")
L.append("| System | Type | USD per audio hour | Basis | FLEURS WER [95% CI] | RTFx | Where audio goes | Training on audio by default | License / commercial | Frontier (tie-aware) |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
order = sorted(rows, key=lambda r: (not r["measured"], r["wer_pct"] if r["measured"] else 0, r["price_usd_per_audio_hour"] or 99))
for r in order:
    L.append("| " + " | ".join([
        r["name"] + (" (Brano's current choice)" if r["brano_choice"] else ""),
        r["kind"], fprice(r), r["price_basis"], fwer(r),
        f"{r['rtfx']:.3f}" if r["rtfx"] else "n/a",
        r["location_label"], r["training_default"], f"{r['license']}; {r['commercial_use']}",
        "yes" if r["frontier_tie_aware"] else ("" if not r["measured"] else "no"),
    ]).replace("\n", " ") + " |")
L.append("")
L.append("## Price notes and sources")
L.append("")
for r in order:
    srcs = ", ".join(f"<{u}>" for u in r["price_sources"]) or "n/a"
    extra = f" Benchmark note: {r['benchmark_restriction']}" if r.get("benchmark_restriction") else ""
    nr = f" Not run: {r['not_run_reason']}." if not r["measured"] else ""
    L.append(f"- **{r['name']}**: {r['price_note']} Price source: {srcs}, checked {CHECKED}. Location: {r['location_note']}{nr}{extra}")
L.append("")
L.append("## Frontiers")
L.append("")
fr = out["frontier"]
L.append(f"- Point-estimate frontier, all measured: {', '.join(pf_all)}")
L.append(f"- Tie-aware frontier, all measured: {', '.join(tf_all)}")
L.append(f"- Point-estimate frontier, commercial-use OK only: {', '.join(pf_com)}")
L.append(f"- Tie-aware frontier, commercial-use OK only: {', '.join(tf_com)}")
L.append(f"- Tie-aware rule: {fr['definition_tie_aware']}")
L.append("")
L.append("## Not included")
L.append("")
for e in excluded:
    L.append(f"- {e['name']}: {e['reason']}")
L.append("")
L.append("No new paid API runs were made. Deepgram and AssemblyAI appear with list price only; their terms restrict benchmarking.")
L.append("")
L.append("## All source URLs (checked 2026-12-29)")
L.append("")
for k, u in SRC.items():
    L.append(f"- {k}: <{u}>")
L.append(f"- ec2_instance: <{INSTANCE['source_url']}>")
(ROOT / "analysis/cost_map.md").write_text("\n".join(L) + "\n")
print(json.dumps(out["frontier"], indent=1))
for r in order:
    print(f"{r['short']:22s} {fprice(r):28s} {fwer(r):40s} {r['location']:12s} tiefront={r['frontier_tie_aware']} ptfront={r['frontier_point_estimate']}")

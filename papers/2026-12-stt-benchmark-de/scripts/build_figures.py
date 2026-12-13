"""Figures and derived tables for Paper 4 (German STT benchmark).

Inputs: the CSV/JSON files next to this script (exported from pg-eval with the
statements in ../queries.sql, plus the offline error analysis in err.py /
err_api.py). Outputs: ../build/charts/*.png and tables.md (markdown snippets).
"""
import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import textwrap

import matplotlib.pyplot as plt


def wrap(t, w=165):
    return "\n".join(textwrap.wrap(t, w))

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")  # inputs and outputs live in ../tables
OUT = os.path.join(HERE, "..", "figures")
os.makedirs(OUT, exist_ok=True)

INK, INK_SOFT, FAINT, LINE = "#1e242e", "#4d535c", "#5e646d", "#dee1e7"
BLUE, BLUE_DARK, TEAL = "#285b9a", "#0f4481", "#008f90"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": LINE,
    "axes.labelcolor": INK_SOFT, "xtick.color": INK_SOFT, "ytick.color": INK_SOFT,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
    "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 10,
    "axes.titlelocation": "left",
})

NAMES = {
    "box-cohere-transcribe-2.0": "Cohere Transcribe 2.0",
    "box-cohere-transcribe-03-2026": "Cohere Transcribe 03-2026",
    "box-voxtral-small-24b-2507-fp8": "Voxtral Small 24B 2507 (FP8)",
    "box-ibm-granite-speech-5.0-470m-turboctc": "Granite Speech 5.0 470M TurboCTC",
    "box-nemotron-3.5-transcribe-30b-a4b-w8a16": "Nemotron 3.5 Transcribe 30B-A4B (W8A16)",
    "box-nvidia-canary-1b-v2": "Canary 1B v2",
    "box-ibm-granite-speech-5.0-2b": "Granite Speech 5.0 2B",
    "box-primeline-whisper-large-v3-german": "primeline Whisper large-v3 German",
    "box-primeline-parakeet": "primeline Parakeet (German)",
    "box-primeline-whisper-large-v3-turbo-german": "primeline Whisper large-v3-turbo German",
    "box-nvidia-nemotron-labs-unified-asr-0.6b": "Nemotron Labs Unified ASR 0.6B",
    "box-nvidia-parakeet-tdt-0.6b-v3": "Parakeet TDT 0.6B v3",
    "box-voxtral-mini-3b-2507": "Voxtral Mini 3B 2507",
    "box-ibm-granite-speech-4.1-2b-plus": "Granite Speech 4.1 2B Plus",
    "box-openai-whisper-large-v3": "Whisper large-v3",
    "box-moonshine-streaming-small-de": "Moonshine Streaming Small (de)",
    "box-qwen3-asr-1.7b": "Qwen3-ASR 1.7B",
    "box-voxtral-mini-4b-realtime-2602": "Voxtral Mini 4B Realtime 2602",
    "box-microsoft-phi-4-multimodal": "Phi-4 Multimodal",
    "box-openai-whisper-large-v3-turbo": "Whisper large-v3-turbo",
    "box-openmoss-transcribe-diarize": "MOSS Transcribe-Diarize",
    "box-microsoft-vibevoice-asr": "VibeVoice-ASR",
    "box-nvidia-nemotron-3.5-asr-streaming-0.6b": "Nemotron 3.5 ASR Streaming 0.6B",
    "modal-crisperwhisper": "CrisperWhisper",
    "modal-primeline-whisper-large-v3-german": "primeline Whisper large-v3 German",
    "modal-primeline-whisper-large-v3-turbo-german": "primeline Whisper large-v3-turbo German",
    "modal-primeline-parakeet": "primeline Parakeet (German)",
    "modal-qwen3-asr-1.7b": "Qwen3-ASR 1.7B",
    "modal-openai-whisper-large-v3": "Whisper large-v3",
    "modal-voxtral-mini-3b-2507": "Voxtral Mini 3B 2507",
    "dashscope-qwen3-asr-flash": "Alibaba Qwen3-ASR-Flash",
    "dashscope-qwen3-asr-flash-filetrans": "Alibaba Qwen3-ASR-Flash (file)",
    "azure-mai-transcribe-2-5": "Azure MAI-Transcribe 2.5",
    "elevenlabs-scribe-v2": "ElevenLabs Scribe v2",
    "reson8-prerecorded": "Reson8 (prerecorded)",
    "azure-mai-transcribe-1-5": "Azure MAI-Transcribe 1.5",
    "dashscope-qwen3-omni-flash": "Alibaba Qwen3-Omni-Flash",
    "aws-transcribe-de": "AWS Transcribe (de-DE)",
    "gemini-3-5-transcribe": "Google Gemini 3.5 Transcribe",
    "speechmatics-melia-1": "Speechmatics Melia-1",
    "openrouter-chirp-3": "Google Chirp 3 (via OpenRouter)",
    "dashscope-qwen-audio-3-asr-diarize": "Alibaba Qwen-Audio-3 ASR (diarize)",
    "mistral-voxtral-mini-2602": "Mistral Voxtral Mini Transcribe 2602",
    "dashscope-qwen-audio-3-asr-filetrans": "Alibaba Qwen-Audio-3 ASR (file)",
    "google-chirp-3": "Google Chirp 3",
    "gladia-solaria-1": "Gladia Solaria-1",
    "speechmatics-enhanced": "Speechmatics Enhanced",
    "mistral-voxtral-mini-2507": "Mistral Voxtral Mini Transcribe 2507",
    "openai-gpt-4o-mini-transcribe": "OpenAI gpt-4o-mini-transcribe",
    "openai-whisper-1": "OpenAI whisper-1",
    "gemini-2.5-flash": "Google Gemini 2.5 Flash",
    "groq-whisper-large-v3-turbo": "Groq Whisper large-v3-turbo",
    "dashscope-qwen3-omni-turbo": "Alibaba Qwen3-Omni-Turbo",
    "openai-gpt-4o-transcribe-diarize": "OpenAI gpt-4o-transcribe-diarize",
    "mistral-voxtral-small-2507": "Mistral Voxtral Small 2507 (chat API)",
    "openai-gpt-4o-audio-preview": "OpenAI gpt-4o-audio-preview",
}
CAMPAIGN = {  # raven.eval campaign label -> pg-eval model id
    "cohere-transcribe-2.0": "box-cohere-transcribe-2.0",
    "cohere-transcribe-03-2026": "box-cohere-transcribe-03-2026",
    "granite-speech-4.1-2b-plus": "box-ibm-granite-speech-4.1-2b-plus",
    "granite-speech-5.0-2b": "box-ibm-granite-speech-5.0-2b",
    "granite-speech-5.0-470m-turboctc": "box-ibm-granite-speech-5.0-470m-turboctc",
    "moonshine-streaming-small-de": "box-moonshine-streaming-small-de",
    "moss-transcribe-diarize": "box-openmoss-transcribe-diarize",
    "nemotron-3.5-transcribe-30b-a4b-w8a16": "box-nemotron-3.5-transcribe-30b-a4b-w8a16",
    "nvidia-canary-1b-v2": "box-nvidia-canary-1b-v2",
    "nvidia-nemotron-3.5-asr-streaming-0.6b": "box-nvidia-nemotron-3.5-asr-streaming-0.6b",
    "nvidia-nemotron-labs-unified-asr-0.6b": "box-nvidia-nemotron-labs-unified-asr-0.6b",
    "nvidia-parakeet-tdt-0.6b-v3": "box-nvidia-parakeet-tdt-0.6b-v3",
    "openai-whisper-large-v3-turbo": "box-openai-whisper-large-v3-turbo",
    "openai-whisper-large-v3": "box-openai-whisper-large-v3",
    "phi-4-multimodal": "box-microsoft-phi-4-multimodal",
    "primeline-parakeet": "box-primeline-parakeet",
    "primeline-whisper-large-v3-german": "box-primeline-whisper-large-v3-german",
    "primeline-whisper-large-v3-turbo-german": "box-primeline-whisper-large-v3-turbo-german",
    "qwen3-asr-1.7b": "box-qwen3-asr-1.7b",
    "vibevoice-asr": "box-microsoft-vibevoice-asr",
    "voxtral-mini-3b-2507": "box-voxtral-mini-3b-2507",
    "voxtral-mini-4b-realtime-2602": "box-voxtral-mini-4b-realtime-2602",
    "voxtral-small-24b-2507-fp8": "box-voxtral-small-24b-2507-fp8",
}


def rd(name):
    with open(os.path.join(HERE, name)) as f:
        return list(csv.DictReader(f))


sub = {r["model_id"]: r for r in rd("subset_wer.csv")}
boot = {r["model_id"]: r for r in rd("subset_bootstrap.csv")}
full = {r["model_id"]: r for r in rd("full_wer_box.csv")}
thr = {r["model_id"]: r for r in rd("throughput_box.csv")}
price = {r["model_id"]: r for r in rd("api_price.csv")}
err_box = json.load(open(os.path.join(HERE, "err_box.json")))
err_sub = json.load(open(os.path.join(HERE, "err_subset.json")))
summ = json.load(open(os.path.join(HERE, "summ.json")))

f = float
BEST = min(sub, key=lambda m: f(sub[m]["macro_wer"]))
BEST_OPEN = min((m for m in sub if sub[m]["hosting"] != "api"), key=lambda m: f(sub[m]["macro_wer"]))
# Top group: not distinguishable from the best in the paired permutation test with Holm
# correction (permutation.py -> permutation_tests.csv); the bootstrap gives intervals and ranks.
PERM = [r for r in rd("permutation_tests.csv") if r["family"] == "subset_vs_best"]
assert PERM and all(r["ref"] == BEST for r in PERM), "permutation_tests.csv uses another reference"
TOP = {BEST} | {r["model_id"] for r in PERM if f(r["p_perm_holm"]) >= 0.05}
N_BOX = sum(1 for m in sub if sub[m]["hosting"] == "box")
SRC = "Source: Raven STT benchmark (raven_eval), runs 2026-06-07 to 2026-12-12; strict German normalisation."

# ---------------------------------------------------------------- Figure 1
rows = sorted(sub.values(), key=lambda r: f(r["macro_wer"]))
rows = [r for r in rows if f(r["macro_wer"]) < 15]  # 3 outliers listed in the caption
fig, ax = plt.subplots(figsize=(7.2, 9.6))
ntop = sum(1 for r in rows if r["model_id"] in TOP)
ax.axhspan(len(rows) - ntop + 0.5, len(rows) + 0.5, color="#ebf4ff", zorder=0)
ax.text(13.8, len(rows) - ntop + 0.8, f"top group: {ntop} systems not distinguishable\nfrom the best (paired permutation test, Holm)", ha="right", va="bottom", fontsize=6.8, color=BLUE_DARK)
for i, r in enumerate(rows):
    m = r["model_id"]; b = boot[m]; y = len(rows) - i
    lo, hi, w = f(b["boot_lo"]), f(b["boot_hi"]), f(r["macro_wer"])
    if r["hosting"] == "box":
        c, mk, fc = BLUE, "o", BLUE
    elif r["hosting"] == "modal":
        c, mk, fc = BLUE, "o", "white"
    else:
        c, mk, fc = FAINT, "^", FAINT
    ax.plot([lo, hi], [y, y], color=c, lw=1.1, alpha=.8)
    ax.plot(w, y, marker=mk, ms=4.5, color=c, mfc=fc, mew=1.1)
    lab = NAMES.get(m, m) + ("  [rented GPU]" if r["hosting"] == "modal" else "")
    ax.text(-0.3, y, lab, ha="right", va="center", fontsize=7, color=INK_SOFT,
            fontweight="bold" if m in (BEST_OPEN, BEST) else "normal")
ax.set_yticks([]); ax.set_xlim(0, 14); ax.set_ylim(0, len(rows) + 1)
ax.set_xlabel("WER, % (mean of four corpora; bar = 95 % CI)")
ax.plot([], [], "o", color=BLUE, label="self-hosted, one RTX 3090 (or two)")
ax.plot([], [], "o", color=BLUE, mfc="white", label="self-hosted, rented cloud GPU")
ax.plot([], [], "^", color=FAINT, label="paid API")
ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.62), frameon=False, fontsize=7)
fig.suptitle(f"{len(TOP)} systems cannot be told apart from the best; {sum(1 for m in TOP if sub[m]['hosting'] != 'api')} of them are self-hosted", x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
fig.text(0.01, 0.005, wrap(SRC + " 198 utterances, 4,512 reference words, identical for every system. Not shown (WER > 15 %): Mistral Voxtral Small chat API 16.45, VibeVoice-ASR 21.81, gpt-4o-audio-preview 25.50."), fontsize=6.3, color=FAINT)
fig.subplots_adjust(left=0.42, right=0.98, top=0.95, bottom=0.08)
fig.savefig(os.path.join(OUT, "fig1_subset_wer.png")); plt.close(fig)

# ---------------------------------------------------------------- Figure 2
fig, ax = plt.subplots(figsize=(7.2, 4.6))
coh = boot[BEST_OPEN]
ax.axhspan(f(coh["boot_lo"]), f(coh["boot_hi"]), color="#ebf4ff", zorder=0)
ax.axhline(f(sub[BEST_OPEN]["macro_wer"]), color=BLUE, lw=1, zorder=1)
ax.text(36, f(sub[BEST_OPEN]["macro_wer"]) - 0.18,
        "best self-hosted model on one RTX 3090\n(Cohere Transcribe 2.0, 95 % interval shaded)",
        color=BLUE_DARK, fontsize=7, ha="right", va="top")
pts = []
for m, p in price.items():
    if not p["eur_per_1000min"] or m not in sub:
        continue
    x, y = f(p["eur_per_1000min"]), f(sub[m]["macro_wer"])
    pts.append((m, x, y))
    unver = "UNVERIFIED" in p["price_note"] or p["billing"] == "per_token" or "promotional" in p["price_note"]
    ax.plot(x, y, "^", color=FAINT, mfc="white" if unver else FAINT, ms=5.5, mew=1.1, zorder=3)
labelled = {"dashscope-qwen3-asr-flash", "azure-mai-transcribe-2-5", "elevenlabs-scribe-v2",
            "groq-whisper-large-v3-turbo", "aws-transcribe-de", "google-chirp-3", "speechmatics-enhanced",
            "mistral-voxtral-mini-2602", "openai-gpt-4o-mini-transcribe", "gemini-2.5-flash", "reson8-prerecorded"}
offs = {"groq-whisper-large-v3-turbo": (6, -3), "gemini-2.5-flash": (6, -2),
        "dashscope-qwen3-asr-flash": (6, -6), "azure-mai-transcribe-2-5": (-6, 4), "elevenlabs-scribe-v2": (6, -5),
        "reson8-prerecorded": (6, 1), "mistral-voxtral-mini-2602": (5, 3),
        "openai-gpt-4o-mini-transcribe": (5, 2), "aws-transcribe-de": (-6, -11), "google-chirp-3": (-5, 7),
        "speechmatics-enhanced": (6, 5), "gladia-solaria-1": (-5, 6)}
for m, x, y in pts:
    if m in labelled:
        dx, dy = offs.get(m, (5, 2))
        ax.annotate(NAMES[m], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.4, color=INK_SOFT,
                    ha="right" if dx < 0 else "left")
ax.set_xscale("log"); ax.set_xlim(0.45, 40); ax.set_ylim(3, 9.5)
ax.set_xticks([0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.50", "1", "2", "5", "10", "20"])
ax.set_xlabel("List price, EUR per 1,000 audio minutes (log scale; hollow = derived, promotional or unverified price)")
ax.set_ylabel("WER on the common subset, %")
fig.suptitle("Price does not buy accuracy: the most expensive APIs sit mid-field", x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
fig.text(0.01, 0.01, wrap(SRC + " Prices: provider list prices, snapshot 2026-05-13 with entries re-checked up to 2026-12-04 (URL and date per row in api_price.csv); USD at 0.92 EUR. Speechmatics not shown: no verified list price.", 150),
         fontsize=6.0, color=FAINT)
fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.18)
fig.savefig(os.path.join(OUT, "fig2_api_price_vs_wer.png")); plt.close(fig)

# ---------------------------------------------------------------- Figure 3
fig, ax = plt.subplots(figsize=(7.2, 4.8))
P = []
for m, t in thr.items():
    x = f(t["rtfx_pooled"]); y = f(full[m]["macro_wer"]); g = int(t["gpus"])
    P.append((m, x, y, g))
    ax.plot(x, y, "o" if g == 1 else "s", color=BLUE, mfc=BLUE if g == 1 else "white", ms=5.5, mew=1.2, zorder=3)
# Pareto frontier: higher throughput and lower WER is better
front = []
for m, x, y, g in sorted(P, key=lambda p: -p[1]):
    if not front or y < front[-1][2]:
        front.append((m, x, y, g))
ax.plot([p[1] for p in front], [p[2] for p in front], color=TEAL, lw=1, ls="--", zorder=2)
offs3 = {"box-ibm-granite-speech-5.0-470m-turboctc": (-2, 8), "box-cohere-transcribe-03-2026": (5, 3), "box-cohere-transcribe-2.0": (5, -9),
         "box-voxtral-small-24b-2507-fp8": (-2, -13), "box-nemotron-3.5-transcribe-30b-a4b-w8a16": (4, -12),
         "box-nvidia-canary-1b-v2": (-5, 5), "box-nvidia-parakeet-tdt-0.6b-v3": (4, 5),
         "box-openai-whisper-large-v3": (5, 2), "box-openai-whisper-large-v3-turbo": (5, -4),
         "box-nvidia-nemotron-3.5-asr-streaming-0.6b": (5, -3), "box-microsoft-vibevoice-asr": (5, 2),
         "box-qwen3-asr-1.7b": (5, 2), "box-moonshine-streaming-small-de": (5, -11)}
for m, x, y, g in P:
    if m in offs3:
        dx, dy = offs3[m]
        lab3 = NAMES[m] + ("" if thr[m]["concurrency"] == "8" else " (4 parallel)")
        if m == "box-ibm-granite-speech-5.0-470m-turboctc":
            lab3 = "Granite Speech 5.0 470M\nTurboCTC (4 parallel)"
        ax.annotate(lab3, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color=INK_SOFT,
                    ha="right" if dx < 0 else "left")
ax.set_xscale("log"); ax.set_xlim(18, 1200)
ax.set_xticks([20, 50, 100, 200, 500, 1000]); ax.set_xticklabels(["20", "50", "100", "200", "500", "1,000"])
ax.set_ylim(3.5, 12)
ax.set_xlabel("Throughput, seconds of audio per wall-clock second (RTFx), 8 parallel requests (4 where labelled)")
ax.set_ylabel("WER, full test sets, % (mean of four corpora)")
ax.plot([], [], "o", color=BLUE, label="one RTX 3090"); ax.plot([], [], "s", color=BLUE, mfc="white", label="two RTX 3090 (tensor parallel)")
ax.plot([], [], color=TEAL, ls="--", label="accuracy/throughput frontier")
ax.legend(loc="upper right", frameon=False, fontsize=7.5)
fig.suptitle("Frontier of the measured runs on one RTX 3090 (at 8 vs 4 parallel requests)", x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
fig.text(0.01, 0.01, wrap("Source: raven.eval campaigns 2026-11-02 to 2026-12-12, 16,023 utterances (48.9 h of audio) per model, vLLM 0.33 (Cohere 2.0: vLLM 0.35) / NeMo 3.1 / Transformers 5.20, greedy decoding. RTFx at different concurrency is not directly comparable.", 150),
         fontsize=6.0, color=FAINT)
fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.15)
fig.savefig(os.path.join(OUT, "fig3_open_throughput_vs_wer.png")); plt.close(fig)

# ---------------------------------------------------------------- Figure 4
agg = {}
for lab, per in err_box.items():
    t = {}
    for v in per.values():
        for k, x in v.items():
            t[k] = t.get(k, 0) + x
    agg[CAMPAIGN[lab]] = t
order = sorted(agg, key=lambda m: f(full[m]["macro_wer"]))
fig, ax = plt.subplots(figsize=(7.2, 5.4))
for i, m in enumerate(order):
    t = agg[m]; y = len(order) - i
    r_ = 100 * t["rare_err"] / t["rare_ref"]; q_ = 100 * t["freq_err"] / t["freq_ref"]
    ax.plot([q_, r_], [y, y], color=LINE, lw=2, zorder=1)
    ax.plot(q_, y, "o", color=FAINT, ms=4.5, zorder=2)
    ax.plot(r_, y, "o", color=BLUE, ms=4.5, zorder=2)
    ax.text(-0.6, y, NAMES[m], ha="right", va="center", fontsize=6.8, color=INK_SOFT)
ax.set_yticks([]); ax.set_xlim(0, 27); ax.set_ylim(0, len(order) + 1)
ax.plot([], [], "o", color=FAINT, label="frequent words (100+ occurrences in the references)")
ax.plot([], [], "o", color=BLUE, label="words that occur once (25,512 tokens)")
ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=6.8)
ax.set_xlabel("Share of reference words not matched in the alignment, %")
fig.suptitle("Rare words fail four to nine times as often as common ones", x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
fig.text(0.01, 0.01, "Source: raven.eval predictions, full test sets of the four corpora (357,677 reference words per model); strict normalisation; models sorted by WER.",
         fontsize=6.0, color=FAINT)
fig.subplots_adjust(left=0.36, right=0.98, top=0.89, bottom=0.12)
fig.savefig(os.path.join(OUT, "fig4_rare_words.png")); plt.close(fig)

# ---------------------------------------------------------------- tables.md
L = []
def fmt(x, d=2):
    return f"{x:.{d}f}"

L.append("## T2 common subset\n")
L.append("| # | System | Hosting | Last run | WER % [95 % CI] | CV+MLS mix | FLEURS | MLS | VoxPopuli | EUR / 1,000 min |")
L.append("|---:|---|---|---|---|---:|---:|---:|---:|---:|")
for i, r in enumerate(sorted(sub.values(), key=lambda r: f(r["macro_wer"])), 1):
    m = r["model_id"]; b = boot[m]
    host = {"box": "self-hosted (3090)", "modal": "self-hosted (rented GPU)", "api": "API"}[r["hosting"]]
    pr = price.get(m, {}).get("eur_per_1000min", "")
    if m in price and not pr:
        pr = "n/r"
    elif m in price:
        note = price[m]["price_note"]
        mark = "‡" if "UNVERIFIED" in note else ("†" if price[m]["billing"] == "per_token" else ("§" if "promotional" in note else ""))
        pr = pr + mark
    else:
        pr = "see T4"
    L.append(f"| {i} | {NAMES[m]} | {host} | {r['last_run']} | {fmt(f(r['macro_wer']))} [{b['boot_lo']}–{b['boot_hi']}] | {r['cv_mls']} | {r['fleurs']} | {r['mls']} | {r['voxpopuli']} | {pr} |")

L.append("\n## T3 full sets + T4 throughput\n")
L.append("| System | Last run | WER % ±95 % | CV+MLS mix | FLEURS | MLS | VoxPopuli | RTFx | GPUs | Weights | GPU-min / 1,000 audio min | Numbers hit % |")
L.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
ent = {}
for s in summ:
    if s["subset"] in ("fleurs", "mls-de", "voxpopuli-de", "avemio-german-mixed-test") and s["label"] in CAMPAIGN:
        m = CAMPAIGN[s["label"]]; e = ent.setdefault(m, [0.0, 0])
        e[0] += s["ent"] * s["nent"] / 100; e[1] += s["nent"]
for r in sorted(full.values(), key=lambda r: f(r["macro_wer"])):
    m = r["model_id"]; t = thr[m]; g = int(t["gpus"])
    gm = 1000 / f(t["rtfx_pooled"]) * g
    conc = "" if t["concurrency"] == "8" else f" (c={t['concurrency']})"
    w = t["weights"] + ("" if t["scheme"] == "none" else f" {t['scheme']}")
    L.append(f"| {NAMES[m]} | {r['last_run']} | {r['macro_wer']} ±{r['lin_hw95']} | {r['cv_mls']} | {r['fleurs']} | {r['mls']} | {r['voxpopuli']} | {t['rtfx_pooled']}{conc} | {g} | {w} | {gm:.1f} | {100*ent[m][0]/ent[m][1]:.1f} |")

L.append("\n## T5 error profile, full sets\n")
L.append("| System | WER (pooled) % | Sub % | Ins % | Del % | Compound split/merge % of errors | Near-miss % of substitutions | Rare-word miss % | Frequent-word miss % | Runaway utt. | Empty outputs |")
L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
tot = {}
for m in order:
    t = agg[m]; E = t["S"] + t["I"] + t["D"]
    for k, x in t.items():
        tot[k] = tot.get(k, 0) + x
    L.append(f"| {NAMES[m]} | {100*E/t['N']:.2f} | {100*t['S']/E:.0f} | {100*t['I']/E:.0f} | {100*t['D']/E:.0f} | {100*t.get('compound',0)/E:.1f} | {100*t.get('near',0)/t['S']:.0f} | {100*t['rare_err']/t['rare_ref']:.1f} | {100*t['freq_err']/t['freq_ref']:.2f} | {t.get('runaway',0)} | {t.get('empty',0)} |")
E = tot["S"] + tot["I"] + tot["D"]
L.append(f"| **All {len(order)}** | {100*E/tot['N']:.2f} | {100*tot['S']/E:.0f} | {100*tot['I']/E:.0f} | {100*tot['D']/E:.0f} | {100*tot['compound']/E:.1f} | {100*tot['near']/tot['S']:.0f} | {100*tot['rare_err']/tot['rare_ref']:.1f} | {100*tot['freq_err']/tot['freq_ref']:.2f} | {tot.get('runaway',0)} | {tot.get('empty',0)} |")
ratios = sorted((100*agg[m]["rare_err"]/agg[m]["rare_ref"]) / (100*agg[m]["freq_err"]/agg[m]["freq_ref"]) for m in order)
L.append(f"\nrare/frequent ratio range: {ratios[0]:.1f} to {ratios[-1]:.1f}; median {ratios[len(ratios)//2]:.1f}")
cs = sorted(100*agg[m].get('compound',0)/(agg[m]['S']+agg[m]['I']+agg[m]['D']) for m in order)
L.append(f"compound share range: {cs[0]:.1f} to {cs[-1]:.1f}")

L.append("\n## T6 error profile, API on subset\n")
L.append("| System | WER pooled % | Sub % | Ins % | Del % | Compound % of errors | Near-miss % of subs |")
L.append("|---|---:|---:|---:|---:|---:|---:|")
for m, t in sorted(err_sub.items(), key=lambda kv: (kv[1]['S']+kv[1]['I']+kv[1]['D'])/kv[1]['N']):
    E = t["S"] + t["I"] + t["D"]
    nm = NAMES.get(m, NAMES.get(CAMPAIGN.get(m[4:], ""), m))
    L.append(f"| {nm}{' (3090)' if m.startswith('box:') else ''} | {100*E/t['N']:.2f} | {100*t['S']/E:.0f} | {100*t['I']/E:.0f} | {100*t['D']/E:.0f} | {100*t.get('compound',0)/E:.1f} | {100*t.get('near',0)/max(t['S'],1):.0f} |")
api_cmp = [100*t.get('compound',0)/(t['S']+t['I']+t['D']) for m, t in err_sub.items() if not m.startswith('box:')]
L.append(f"\nAPI compound share range on subset: {min(api_cmp):.1f}-{max(api_cmp):.1f}, n={len(api_cmp)}")

open(os.path.join(HERE, "tables.md"), "w").write("\n".join(L) + "\n")
print("ok")

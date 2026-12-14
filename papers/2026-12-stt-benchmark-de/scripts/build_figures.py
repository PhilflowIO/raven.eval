"""Figures and derived tables for Paper 4 (German STT benchmark).

Inputs: the CSV/JSON files next to this script (exported from pg-eval with the
statements in ../queries.sql, plus the offline error analysis in err.py /
err_api.py), all in ../tables. Outputs: ../figures/fig1..fig5 *.png as in the paper
(with --de also German `*_de.png` variants) and ../tables/tables.md (markdown snippets).
"""
import csv, json, math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import textwrap


def wrap(t, w=165):
    return "\n".join(textwrap.wrap(t, w))


HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")  # inputs and outputs live in ../tables
OUT = os.path.join(HERE, "..", "figures")
LANGS = ("en", "de") if "--de" in sys.argv else ("en",)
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
SRC_DE = "Quelle: Raven-STT-Benchmark (raven.eval), Läufe 07.06. bis 12.12.2026; deutsche strict-Normalisierung."

agg = {}
for lab, per in err_box.items():
    t = {}
    for v in per.values():
        for k, x in v.items():
            t[k] = t.get(k, 0) + x
    agg[CAMPAIGN[lab]] = t
order = sorted(agg, key=lambda m: f(full[m]["macro_wer"]))


def save_chart(fig, stem, lang):
    sfx = "_de" if lang == "de" else ""
    out_path = os.path.join(OUT, f"{stem}{sfx}.png")
    fig.savefig(out_path)
    plt.close(fig)


def dec(val, d, lang):
    s = f"{val:.{d}f}"
    return s.replace(".", ",") if lang == "de" else s


def render_all(lang="en"):
    de = lang == "de"
    n_self_top = sum(1 for m in TOP if sub[m]["hosting"] != "api")

    # ---------------------------------------------------------------- Figure 1
    rows = sorted(sub.values(), key=lambda r: f(r["macro_wer"]))
    rows = [r for r in rows if f(r["macro_wer"]) < 15]  # 3 outliers listed in the caption
    fig, ax = plt.subplots(figsize=(7.2, 9.6))
    ntop = sum(1 for r in rows if r["model_id"] in TOP)
    ax.axhspan(len(rows) - ntop + 0.5, len(rows) + 0.5, color="#ebf4ff", zorder=0)
    band_txt = (
        f"Spitzengruppe: {ntop} Systeme nicht vom besten\nunterscheidbar (gepaarter Permutationstest, Holm)"
        if de else
        f"top group: {ntop} systems not distinguishable\nfrom the best (paired permutation test, Holm)"
    )
    ax.text(13.8, len(rows) - ntop + 0.8, band_txt, ha="right", va="bottom", fontsize=6.8, color=BLUE_DARK)
    rented_tag = "  [Miet-GPU]" if de else "  [rented GPU]"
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
        lab = NAMES.get(m, m) + (rented_tag if r["hosting"] == "modal" else "")
        ax.text(-0.3, y, lab, ha="right", va="center", fontsize=7, color=INK_SOFT,
                fontweight="bold" if m in (BEST_OPEN, BEST) else "normal")
    ax.set_yticks([]); ax.set_xlim(0, 14); ax.set_ylim(0, len(rows) + 1)
    ax.set_xlabel("WER in % (Mittel der vier Korpora; Balken = 95-%-KI)" if de else "WER, % (mean of four corpora; bar = 95 % CI)")
    ax.plot([], [], "o", color=BLUE, label="selbst betrieben, eine RTX 3090 (oder zwei)" if de else "self-hosted, one RTX 3090 (or two)")
    ax.plot([], [], "o", color=BLUE, mfc="white", label="selbst betrieben, gemietete Cloud-GPU" if de else "self-hosted, rented cloud GPU")
    ax.plot([], [], "^", color=FAINT, label="bezahlte API" if de else "paid API")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.73), frameon=False, fontsize=6.6)
    t1 = (
        f"Stufe 1, Sichtung: {len(TOP)} Systeme nicht vom besten unterscheidbar, davon {n_self_top} selbst betrieben"
        if de else
        f"Stage 1 screening: {len(TOP)} systems cannot be told apart from the best; {n_self_top} of them are self-hosted"
    )
    fig.suptitle(t1, x=0.01, ha="left", fontsize=8.8, fontweight="bold", color=INK)
    fn1 = (
        SRC_DE + " 198 Äußerungen, 4.512 Referenzwörter, identisch für jedes System. Nicht gezeigt (WER > 15 %): Mistral Voxtral Small Chat-API 16,45, VibeVoice-ASR 21,81, gpt-4o-audio-preview 25,50."
        if de else
        SRC + " 198 utterances, 4,512 reference words, identical for every system. Not shown (WER > 15 %): Mistral Voxtral Small chat API 16.45, VibeVoice-ASR 21.81, gpt-4o-audio-preview 25.50."
    )
    fig.text(0.01, 0.005, wrap(fn1), fontsize=6.3, color=FAINT)
    fig.subplots_adjust(left=0.42, right=0.98, top=0.95, bottom=0.08)
    save_chart(fig, "fig1_subset_wer", lang)

    # ---------------------------------------------------------------- Figure 2 (stage 2)
    full_api = {r["model_id"]: r for r in rd("full_wer_api.csv")}
    af = json.load(open(os.path.join(HERE, "api_full_results.json")))["api"]
    s2 = [BEST_OPEN] + sorted(full_api, key=lambda m: f(full_api[m]["macro_wer"]))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    pal = {BEST_OPEN: BLUE}
    for k, m in enumerate(s2):
        c = pal.get(m, FAINT); mk = "o" if m == BEST_OPEN else "^"
        y0 = f(sub[m]["macro_wer"]); lo0, hi0 = f(boot[m]["boot_lo"]), f(boot[m]["boot_hi"])
        fr = full[m] if m == BEST_OPEN else full_api[m]
        y1, lo1, hi1 = f(fr["macro_wer"]), f(fr["boot_lo"]), f(fr["boot_hi"])
        dx = (k - (len(s2) - 1) / 2) * 0.035
        ax.plot([0 + dx, 1 + dx], [y0, y1], color=c, lw=1.0, alpha=.7, zorder=2)
        ax.plot([0 + dx, 0 + dx], [lo0, hi0], color=c, lw=0.8, alpha=.45, zorder=1)
        ax.plot([1 + dx, 1 + dx], [lo1, hi1], color=c, lw=1.4, alpha=.9, zorder=1)
        ax.plot(0 + dx, y0, mk, color=c, ms=5, zorder=3)
        ax.plot(1 + dx, y1, mk, color=c, ms=5, zorder=3)
        if m != BEST_OPEN:
            ax.plot(0 + dx + 0.012, af[m]["subset_macro_new_run"], mk, color=c, mfc="white", ms=4.2, mew=0.9, zorder=4)
    lab_y = {}
    for m in sorted(s2, key=lambda m: f((full[m] if m == BEST_OPEN else full_api[m])["macro_wer"])):
        y = f((full[m] if m == BEST_OPEN else full_api[m])["macro_wer"])
        prev = max(lab_y.values()) if lab_y else -1
        lab_y[m] = max(y, prev + 0.11)
    for m, y in lab_y.items():
        y1 = f((full[m] if m == BEST_OPEN else full_api[m])["macro_wer"])
        ax.text(1.2, y, f"{NAMES[m]}  {dec(y1, 2, lang)}", va="center", fontsize=6.8,
                color=BLUE_DARK if m == BEST_OPEN else INK_SOFT,
                fontweight="bold" if m == BEST_OPEN else "normal")
    ax.set_xlim(-0.35, 2.1); ax.set_ylim(3.1, 6.1)
    if de:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(
        ["Stufe 1: gemeinsame Teilmenge\n198 Äußerungen", "Stufe 2: vollständige Testsätze\n16.023 Äußerungen"]
        if de else
        ["Stage 1: common subset\n198 utterances", "Stage 2: full test sets\n16,023 utterances"]
    )
    ax.set_ylabel("WER in % (Mittel der vier Korpora; Balken = 95-%-KI)" if de else "WER, % (mean of four corpora; bar = 95 % CI)")
    ax.plot([], [], "o", color=BLUE, label="offenes Modell, eine RTX 3090" if de else "open model, one RTX 3090")
    ax.plot([], [], "^", color=FAINT, label="bezahlte API" if de else "paid API")
    ax.plot([], [], "^", color=FAINT, mfc="white",
            label="API-Lauf aus Stufe 2 auf denselben 198 Äußerungen" if de else "stage-2 API run scored on the same 198 utterances")
    ax.legend(loc="upper left", frameon=False, fontsize=6.6)
    t2 = (
        "Stufe 2: Auf den vollständigen Testsätzen liegt das offene Modell vor jeder nachgemessenen API"
        if de else
        "Stage 2: on the full test sets the open model is ahead of every API re-measured"
    )
    fig.suptitle(t2, x=0.01, ha="left", fontsize=8.8 if de else 9.4, fontweight="bold", color=INK)
    fn2 = (
        "Quelle: raven.eval. Stufe 1: Tabelle 2 (API-Läufe 08.06. bis 04.12.2026). Stufe 2: API-Läufe 13./14.12.2026, Cohere Transcribe 2.0 Lauf 12.12.2026 (derselbe Lauf in beiden Stufen). Deutsche strict-Normalisierung; gepaarter, nach Korpus geschichteter Bootstrap."
        if de else
        "Source: raven_eval. Stage 1: Table 2 (API runs 2026-06-08 to 2026-12-04). Stage 2: API runs 2026-12-13/14, Cohere Transcribe 2.0 run 2026-12-12 (the same run in both stages). Strict German normalisation; paired, corpus-stratified bootstrap."
    )
    fig.text(0.01, 0.01, wrap(fn2, 150), fontsize=6.0, color=FAINT)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.91, bottom=0.17)
    save_chart(fig, "fig2_stage2_full", lang)

    # ---------------------------------------------------------------- Figure 4 in text (fig3_api_price_vs_wer)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    coh = boot[BEST_OPEN]
    ax.axhspan(f(coh["boot_lo"]), f(coh["boot_hi"]), color="#ebf4ff", zorder=0)
    ax.axhline(f(sub[BEST_OPEN]["macro_wer"]), color=BLUE, lw=1, zorder=1)
    ax.text(36, f(sub[BEST_OPEN]["macro_wer"]) - 0.18,
            "bestes selbst betriebenes Modell auf einer RTX 3090\n(Cohere Transcribe 2.0, 95-%-Intervall schattiert)"
            if de else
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
                "groq-whisper-large-v3-turbo", "aws-transcribe-de", "google-chirp-3", "gladia-solaria-1",
                "mistral-voxtral-mini-2602", "openai-gpt-4o-mini-transcribe", "gemini-2.5-flash",
                "reson8-prerecorded", "dashscope-qwen3-omni-turbo"}
    offs = {"groq-whisper-large-v3-turbo": (6, -3), "gemini-2.5-flash": (6, -2),
            "dashscope-qwen3-asr-flash": (6, -6), "azure-mai-transcribe-2-5": (-6, 4), "elevenlabs-scribe-v2": (6, -5),
            "reson8-prerecorded": (-6, 1), "mistral-voxtral-mini-2602": (5, 2),
            "openai-gpt-4o-mini-transcribe": (5, 3), "aws-transcribe-de": (-6, -11), "google-chirp-3": (-5, 7),
            "gladia-solaria-1": (-5, -10), "dashscope-qwen3-omni-turbo": (6, -3)}
    for m, x, y in pts:
        if m in labelled:
            dx, dy = offs.get(m, (5, 2))
            ax.annotate(NAMES[m], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.4, color=INK_SOFT,
                        ha="right" if dx < 0 else "left")
    ax.set_xscale("log"); ax.set_xlim(0.45, 40); ax.set_ylim(3, 9.5)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0,50" if de else "0.50", "1", "2", "5", "10", "20"])
    ax.set_xlabel(
        "Listenpreis in EUR je 1.000 Audiominuten (Log-Skala; hohl = abgeleiteter oder Aktionspreis)"
        if de else
        "List price, EUR per 1,000 audio minutes (log scale; hollow = derived, promotional or unverified price)"
    )
    ax.set_ylabel("WER auf der gemeinsamen Teilmenge in %" if de else "WER on the common subset, %")
    t3 = (
        "Sichtungsteilmenge: Preis kauft keine Genauigkeit, die teuersten APIs liegen im Mittelfeld"
        if de else
        "Screening subset: price does not buy accuracy, the most expensive APIs sit mid-field"
    )
    fig.suptitle(t3, x=0.01, ha="left", fontsize=8.9 if de else 9.6, fontweight="bold", color=INK)
    fn3 = (
        SRC_DE + " Preise: öffentliche Listenpreise der Anbieter, Stand 13.05.2026 mit Nachprüfungen bis 04.12.2026 (URL und Datum je Zeile in api_price.csv); USD zu 0,92 EUR. Speechmatics fehlt: kein prüfbarer Listenpreis."
        if de else
        SRC + " Prices: provider list prices, snapshot 2026-05-13 with entries re-checked up to 2026-12-04 (URL and date per row in api_price.csv); USD at 0.92 EUR. Speechmatics not shown: no verified list price."
    )
    fig.text(0.01, 0.01, wrap(fn3, 150), fontsize=6.0, color=FAINT)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.18)
    save_chart(fig, "fig3_api_price_vs_wer", lang)

    # ---------------------------------------------------------------- Figure 5 in text (fig4_open_throughput_vs_wer)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    P = []
    for m, t in thr.items():
        x = f(t["rtfx_pooled"]); y = f(full[m]["macro_wer"]); g = int(t["gpus"])
        P.append((m, x, y, g))
        ax.plot(x, y, "o" if g == 1 else "s", color=BLUE, mfc=BLUE if g == 1 else "white", ms=5.5, mew=1.2, zorder=3)
    front = []
    for m, x, y, g in sorted(P, key=lambda p: -p[1]):
        if not front or y < front[-1][2]:
            front.append((m, x, y, g))
    ax.plot([p[1] for p in front], [p[2] for p in front], color=TEAL, lw=1, ls="--", zorder=2)
    offs3 = {"box-ibm-granite-speech-5.0-470m-turboctc": (-5, 7), "box-cohere-transcribe-03-2026": (-6, -2),
             "box-cohere-transcribe-2.0": (6, -8),
             "box-voxtral-small-24b-2507-fp8": (-2, -13), "box-nemotron-3.5-transcribe-30b-a4b-w8a16": (4, -12),
             "box-nvidia-canary-1b-v2": (-5, 5), "box-nvidia-parakeet-tdt-0.6b-v3": (4, 5),
             "box-openai-whisper-large-v3": (5, 2), "box-openai-whisper-large-v3-turbo": (5, -4),
             "box-nvidia-nemotron-3.5-asr-streaming-0.6b": (5, -3), "box-microsoft-vibevoice-asr": (5, 2),
             "box-qwen3-asr-1.7b": (5, 2), "box-moonshine-streaming-small-de": (5, -11)}
    par4 = " (4 parallel)"
    for m, x, y, g in P:
        if m in offs3:
            dx, dy = offs3[m]
            lab3 = NAMES[m] + ("" if thr[m]["concurrency"] == "8" else par4)
            if m == "box-ibm-granite-speech-5.0-470m-turboctc":
                lab3 = f"Granite Speech 5.0 470M\nTurboCTC{par4}"
            ax.annotate(lab3, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color=INK_SOFT,
                        ha="right" if dx < 0 else "left")
    ax.set_xscale("log"); ax.set_xlim(18, 1200)
    ax.set_xticks([20, 50, 100, 200, 500, 1000])
    ax.set_xticklabels(["20", "50", "100", "200", "500", "1.000" if de else "1,000"])
    ax.set_ylim(3.5, 12)
    ax.set_xlabel(
        "Durchsatz in Audiosekunden je Sekunde Wanduhrzeit (RTFx), 8 parallele Anfragen (4 wo beschriftet)"
        if de else
        "Throughput, seconds of audio per wall-clock second (RTFx), 8 parallel requests (4 where labelled)"
    )
    ax.set_ylabel(
        "WER auf den vollständigen Testsätzen in % (Mittel der vier Korpora)"
        if de else
        "WER, full test sets, % (mean of four corpora)"
    )
    ax.plot([], [], "o", color=BLUE, label="eine RTX 3090" if de else "one RTX 3090")
    ax.plot([], [], "s", color=BLUE, mfc="white", label="zwei RTX 3090 (Tensor-Parallelität)" if de else "two RTX 3090 (tensor parallel)")
    ax.plot([], [], color=TEAL, ls="--", label="Grenze aus Genauigkeit und Durchsatz" if de else "accuracy/throughput frontier")
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)
    t4 = (
        "Grenze der gemessenen Läufe auf einer RTX 3090 (bei 8 bzw. 4 parallelen Anfragen)"
        if de else
        "Frontier of the measured runs on one RTX 3090 (at 8 vs 4 parallel requests)"
    )
    fig.suptitle(t4, x=0.01, ha="left", fontsize=9.4 if de else 9.8, fontweight="bold", color=INK)
    fn4 = (
        "Quelle: raven.eval-Kampagnen 02.11. bis 12.12.2026, 16.023 Äußerungen (48,9 h Audio) je Modell, vLLM 0.33 (Cohere 2.0: vLLM 0.35) / NeMo 3.1 / Transformers 5.20, Greedy-Dekodierung. RTFx bei unterschiedlicher Parallelität ist nicht direkt vergleichbar."
        if de else
        "Source: raven.eval campaigns 2026-11-02 to 2026-12-12, 16,023 utterances (48.9 h of audio) per model, vLLM 0.33 (Cohere 2.0: vLLM 0.35) / NeMo 3.1 / Transformers 5.20, greedy decoding. RTFx at different concurrency is not directly comparable."
    )
    fig.text(0.01, 0.01, wrap(fn4, 150), fontsize=6.0, color=FAINT)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.92, bottom=0.15)
    save_chart(fig, "fig4_open_throughput_vs_wer", lang)

    # ---------------------------------------------------------------- Figure 3 in text (fig5_rare_words)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    for i, m in enumerate(order):
        t = agg[m]; y = len(order) - i
        r_ = 100 * t["rare_err"] / t["rare_ref"]; q_ = 100 * t["freq_err"] / t["freq_ref"]
        ax.plot([q_, r_], [y, y], color=LINE, lw=2, zorder=1)
        ax.plot(q_, y, "o", color=FAINT, ms=4.5, zorder=2)
        ax.plot(r_, y, "o", color=BLUE, ms=4.5, zorder=2)
        ax.text(-0.6, y, NAMES[m], ha="right", va="center", fontsize=6.8, color=INK_SOFT)
    ax.set_yticks([]); ax.set_xlim(0, 27); ax.set_ylim(0, len(order) + 1)
    ax.plot([], [], "o", color=FAINT,
            label="häufige Wörter (100+ Vorkommen in den Referenzen)" if de else "frequent words (100+ occurrences in the references)")
    ax.plot([], [], "o", color=BLUE,
            label="Wörter, die einmal vorkommen (25.512 Token)" if de else "words that occur once (25,512 tokens)")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False, fontsize=6.6 if de else 6.8)
    ax.set_xlabel(
        "Anteil in der Ausrichtung nicht getroffener Referenzwörter in %"
        if de else
        "Share of reference words not matched in the alignment, %"
    )
    t5 = (
        "Seltene Wörter werden vier- bis neunmal so oft verfehlt wie häufige"
        if de else
        "Rare words fail four to nine times as often as common ones"
    )
    fig.suptitle(t5, x=0.01, ha="left", fontsize=9.8, fontweight="bold", color=INK)
    fn5 = (
        "Quelle: raven.eval-Ausgaben, vollständige Testsätze der vier Korpora (357.677 Referenzwörter je Modell); strict-Normalisierung; sortiert nach WER."
        if de else
        "Source: raven.eval predictions, full test sets of the four corpora (357,677 reference words per model); strict normalisation; models sorted by WER."
    )
    fig.text(0.01, 0.01, fn5, fontsize=6.0, color=FAINT)
    fig.subplots_adjust(left=0.36, right=0.98, top=0.89, bottom=0.12)
    save_chart(fig, "fig5_rare_words", lang)


for _lang in LANGS:
    render_all(_lang)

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

L.append("\n## T4 error breakdown, full sets, 23 open models\n")
L.append("| System | Pooled WER % | Sub % | Ins % | Del % | Compound % | Near-miss % of sub | Rare-word miss % | Freq-word miss % | Runaway utts | Empty utts |")
L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
tot = {}
for m in order:
    t = agg[m]; E = t["S"] + t["I"] + t["D"]
    for k, x in t.items():
        tot[k] = tot.get(k, 0) + x
    L.append(f"| {NAMES[m]} | {100*E/t['N']:.2f} | {100*t['S']/E:.0f} | {100*t['I']/E:.0f} | {100*t['D']/E:.0f} | {100*t.get('compound',0)/E:.1f} | {100*t.get('near',0)/t['S']:.0f} | {100*t['rare_err']/t['rare_ref']:.1f} | {100*t['freq_err']/t['freq_ref']:.2f} | {t.get('runaway',0)} | {t.get('empty',0)} |")
t = tot; E = t["S"] + t["I"] + t["D"]
L.append(f"| **All {len(order)} open models** | **{100*E/t['N']:.2f}** | **{100*t['S']/E:.0f}** | **{100*t['I']/E:.0f}** | **{100*t['D']/E:.0f}** | **{100*t['compound']/E:.1f}** | **{100*t['near']/t['S']:.0f}** | **{100*t['rare_err']/t['rare_ref']:.1f}** | **{100*t['freq_err']/t['freq_ref']:.2f}** | **{t.get('runaway',0)}** | **{t.get('empty',0)}** |")

L.append("\n## T5 error breakdown, common subset (APIs + open models with stored hypotheses)\n")
L.append("| System | Subset WER % (pooled) | Sub % | Ins % | Del % | Compound % | Near-miss % of sub |")
L.append("|---|---:|---:|---:|---:|---:|---:|")
for m, t in sorted(err_sub.items(), key=lambda kv: (kv[1]['S']+kv[1]['I']+kv[1]['D'])/kv[1]['N']):
    E = t["S"] + t["I"] + t["D"]
    nm = NAMES[CAMPAIGN[m[4:]]] + " (3090)" if m.startswith("box:") else NAMES.get(m, m)
    L.append(f"| {nm} | {100*E/t['N']:.2f} | {100*t['S']/E:.0f} | {100*t['I']/E:.0f} | {100*t['D']/E:.0f} | {100*t.get('compound',0)/E:.1f} | {100*t.get('near',0)/max(t['S'],1):.0f} |")

open(os.path.join(HERE, "tables.md"), "w").write("\n".join(L) + "\n")
print("figures and tables.md written; top group size:", len(TOP), "models on 3090:", N_BOX)

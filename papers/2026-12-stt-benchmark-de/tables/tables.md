## T2 common subset

| # | System | Hosting | Last run | WER % [95 % CI] | CV+MLS mix | FLEURS | MLS | VoxPopuli | EUR / 1,000 min |
|---:|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | Alibaba Qwen3-ASR-Flash | API | 2026-09-01 | 4.02 [3.21–4.90] | 2.4 | 2.5 | 4.5 | 6.6 | 1.93 |
| 2 | Alibaba Qwen3-ASR-Flash (file) | API | 2026-06-08 | 4.11 [3.36–4.95] | 2.2 | 3.0 | 4.6 | 6.6 | 1.77 |
| 3 | Cohere Transcribe 2.0 | self-hosted (3090) | 2026-12-12 | 4.11 [3.37–4.90] | 2.7 | 2.8 | 3.0 | 7.8 | see T4 |
| 4 | Cohere Transcribe 03-2026 | self-hosted (3090) | 2026-11-02 | 4.21 [3.41–5.08] | 3.2 | 4.0 | 4.4 | 5.3 | see T4 |
| 5 | Azure MAI-Transcribe 2.5 | API | 2026-12-04 | 4.46 [3.66–5.32] | 2.6 | 1.7 | 4.5 | 9.1 | 1.53§ |
| 6 | ElevenLabs Scribe v2 | API | 2026-09-01 | 4.55 [3.83–5.34] | 2.5 | 3.1 | 3.9 | 8.6 | 3.37 |
| 7 | Reson8 (prerecorded) | API | 2026-09-01 | 4.89 [3.79–6.20] | 4.0 | 3.4 | 3.9 | 8.2 | 3.33 |
| 8 | CrisperWhisper | self-hosted (rented GPU) | 2026-06-08 | 4.92 [4.08–5.82] | 2.9 | 3.1 | 6.2 | 7.5 | see T4 |
| 9 | Azure MAI-Transcribe 1.5 | API | 2026-12-04 | 4.93 [4.07–5.85] | 2.7 | 2.3 | 4.7 | 9.9 | 5.52 |
| 10 | Nemotron 3.5 Transcribe 30B-A4B (W8A16) | self-hosted (3090) | 2026-11-08 | 5.09 [4.18–6.02] | 2.5 | 4.1 | 5.3 | 8.4 | see T4 |
| 11 | primeline Whisper large-v3 German | self-hosted (3090) | 2026-11-04 | 5.16 [4.29–6.08] | 2.9 | 3.8 | 7.1 | 6.8 | see T4 |
| 12 | primeline Whisper large-v3 German | self-hosted (rented GPU) | 2026-06-08 | 5.16 [4.29–6.07] | 2.9 | 3.8 | 7.1 | 6.8 | see T4 |
| 13 | Alibaba Qwen3-Omni-Flash | API | 2026-06-08 | 5.17 [4.30–6.11] | 3.7 | 2.9 | 5.9 | 8.2 | 4.45† |
| 14 | Granite Speech 5.0 2B | self-hosted (3090) | 2026-11-04 | 5.23 [4.37–6.15] | 3.2 | 4.8 | 5.2 | 7.8 | see T4 |
| 15 | Voxtral Small 24B 2507 (FP8) | self-hosted (3090) | 2026-11-04 | 5.48 [4.62–6.40] | 3.4 | 2.3 | 5.9 | 10.4 | see T4 |
| 16 | AWS Transcribe (de-DE) | API | 2026-09-01 | 5.52 [4.66–6.40] | 3.9 | 3.3 | 7.9 | 7.0 | 22.08 |
| 17 | Google Gemini 3.5 Transcribe | API | 2026-09-01 | 5.54 [4.66–6.46] | 3.4 | 2.8 | 6.7 | 9.4 | 4.60 |
| 18 | primeline Whisper large-v3-turbo German | self-hosted (rented GPU) | 2026-06-08 | 5.57 [4.68–6.58] | 3.0 | 3.8 | 6.5 | 9.1 | see T4 |
| 19 | Speechmatics Melia-1 | API | 2026-09-01 | 5.67 [4.72–6.70] | 4.0 | 2.9 | 6.2 | 9.6 | n/r |
| 20 | primeline Whisper large-v3-turbo German | self-hosted (3090) | 2026-11-02 | 5.68 [4.77–6.69] | 3.3 | 3.9 | 6.4 | 9.2 | see T4 |
| 21 | primeline Parakeet (German) | self-hosted (rented GPU) | 2026-06-08 | 5.80 [4.91–6.74] | 3.2 | 3.8 | 8.2 | 8.0 | see T4 |
| 22 | Google Chirp 3 (via OpenRouter) | API | 2026-06-09 | 5.82 [4.89–6.83] | 3.7 | 2.8 | 5.3 | 11.5 | 14.72 |
| 23 | Alibaba Qwen-Audio-3 ASR (diarize) | API | 2026-09-10 | 5.87 [4.91–6.93] | 4.0 | 4.0 | 6.2 | 9.3 | 1.93 |
| 24 | Mistral Voxtral Mini Transcribe 2602 | API | 2026-09-02 | 5.87 [4.92–6.90] | 2.9 | 3.1 | 7.0 | 10.6 | 2.76 |
| 25 | primeline Parakeet (German) | self-hosted (3090) | 2026-11-04 | 5.88 [5.01–6.83] | 3.2 | 3.8 | 8.4 | 8.2 | see T4 |
| 26 | Canary 1B v2 | self-hosted (3090) | 2026-11-04 | 5.91 [4.92–7.00] | 4.4 | 4.3 | 6.9 | 8.0 | see T4 |
| 27 | Alibaba Qwen-Audio-3 ASR (file) | API | 2026-09-10 | 5.93 [4.99–6.96] | 3.8 | 3.8 | 6.8 | 9.4 | 1.93 |
| 28 | Gladia Solaria-1 | API | 2026-09-01 | 6.00 [5.04–7.00] | 3.5 | 3.2 | 7.0 | 10.4 | 9.35 |
| 29 | Speechmatics Enhanced | API | 2026-09-01 | 6.00 [5.06–7.05] | 4.5 | 3.8 | 6.3 | 9.4 | n/r |
| 30 | Google Chirp 3 | API | 2026-09-02 | 6.00 [5.07–7.02] | 3.7 | 2.8 | 6.1 | 11.5 | 14.72 |
| 31 | Mistral Voxtral Mini Transcribe 2507 | API | 2026-06-08 | 6.04 [5.09–7.08] | 3.1 | 3.2 | 7.3 | 10.6 | 1.84 |
| 32 | Granite Speech 5.0 470M TurboCTC | self-hosted (3090) | 2026-11-04 | 6.20 [5.16–7.27] | 2.9 | 3.8 | 11.6 | 6.6 | see T4 |
| 33 | OpenAI gpt-4o-mini-transcribe | API | 2026-09-01 | 6.24 [5.14–7.45] | 3.8 | 3.3 | 7.5 | 10.4 | 1.61† |
| 34 | OpenAI whisper-1 | API | 2026-06-08 | 6.28 [5.30–7.37] | 4.4 | 2.9 | 7.6 | 10.3 | 5.52 |
| 35 | Qwen3-ASR 1.7B | self-hosted (rented GPU) | 2026-06-08 | 6.54 [5.60–7.56] | 4.3 | 3.7 | 8.2 | 10.1 | see T4 |
| 36 | Google Gemini 2.5 Flash | API | 2026-06-09 | 6.58 [5.63–7.62] | 4.6 | 4.2 | 7.8 | 9.8 | 0.67† |
| 37 | Parakeet TDT 0.6B v3 | self-hosted (3090) | 2026-11-04 | 6.59 [5.47–7.80] | 3.4 | 5.0 | 10.5 | 7.5 | see T4 |
| 38 | Qwen3-ASR 1.7B | self-hosted (3090) | 2026-11-02 | 6.82 [5.80–7.91] | 4.6 | 4.6 | 7.7 | 10.4 | see T4 |
| 39 | Whisper large-v3 | self-hosted (rented GPU) | 2026-06-08 | 6.84 [5.42–8.56] | 3.1 | 3.2 | 7.2 | 13.9 | see T4 |
| 40 | Granite Speech 4.1 2B Plus | self-hosted (3090) | 2026-11-02 | 6.89 [5.93–7.91] | 3.9 | 7.1 | 8.2 | 8.4 | see T4 |
| 41 | Whisper large-v3 | self-hosted (3090) | 2026-11-02 | 6.92 [5.51–8.65] | 3.1 | 3.3 | 7.3 | 13.9 | see T4 |
| 42 | Nemotron Labs Unified ASR 0.6B | self-hosted (3090) | 2026-11-04 | 6.94 [5.64–8.45] | 4.5 | 4.2 | 12.1 | 7.0 | see T4 |
| 43 | Voxtral Mini 3B 2507 | self-hosted (rented GPU) | 2026-06-08 | 7.31 [6.25–8.48] | 5.3 | 4.9 | 8.5 | 10.5 | see T4 |
| 44 | Whisper large-v3-turbo | self-hosted (3090) | 2026-11-04 | 7.34 [5.95–9.03] | 3.5 | 4.2 | 8.1 | 13.6 | see T4 |
| 45 | Voxtral Mini 3B 2507 | self-hosted (3090) | 2026-11-02 | 7.36 [6.30–8.54] | 5.5 | 4.9 | 8.5 | 10.5 | see T4 |
| 46 | Moonshine Streaming Small (de) | self-hosted (3090) | 2026-11-02 | 7.48 [6.32–8.74] | 4.2 | 5.7 | 11.4 | 8.6 | see T4 |
| 47 | Groq Whisper large-v3-turbo | API | 2026-06-09 | 7.61 [6.12–9.42] | 3.6 | 5.8 | 7.5 | 13.6 | 0.61 |
| 48 | Phi-4 Multimodal | self-hosted (3090) | 2026-11-02 | 7.78 [6.55–9.14] | 5.1 | 5.7 | 8.5 | 11.9 | see T4 |
| 49 | Voxtral Mini 4B Realtime 2602 | self-hosted (3090) | 2026-11-08 | 8.29 [6.78–10.05] | 4.2 | 5.2 | 12.8 | 11.0 | see T4 |
| 50 | Alibaba Qwen3-Omni-Turbo | API | 2026-06-08 | 8.69 [7.53–9.90] | 4.0 | 5.5 | 14.7 | 10.6 | 7.48† |
| 51 | OpenAI gpt-4o-transcribe-diarize | API | 2026-06-08 | 8.97 [7.59–10.53] | 6.5 | 6.5 | 8.9 | 13.9 | n/r |
| 52 | MOSS Transcribe-Diarize | self-hosted (3090) | 2026-11-02 | 9.85 [8.58–11.27] | 7.0 | 9.0 | 10.5 | 12.8 | see T4 |
| 53 | Nemotron 3.5 ASR Streaming 0.6B | self-hosted (3090) | 2026-11-04 | 13.03 [10.93–15.61] | 6.9 | 11.8 | 16.5 | 16.9 | see T4 |
| 54 | Mistral Voxtral Small 2507 (chat API) | API | 2026-09-02 | 16.45 [14.10–19.12] | 14.3 | 20.4 | 12.5 | 18.7 | n/r |
| 55 | VibeVoice-ASR | self-hosted (3090) | 2026-11-09 | 21.81 [7.97–52.07] | 8.4 | 4.9 | 10.4 | 63.6 | see T4 |
| 56 | OpenAI gpt-4o-audio-preview | API | 2026-06-08 | 25.50 [19.75–32.41] | 19.5 | 32.5 | 16.2 | 33.8 | n/r |

## T3 full sets + T4 throughput

| System | Last run | WER % ±95 % | CV+MLS mix | FLEURS | MLS | VoxPopuli | RTFx | GPUs | Weights | GPU-min / 1,000 audio min | Numbers hit % |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Cohere Transcribe 2.0 | 2026-12-12 | 4.05 ±0.19 | 2.32 | 2.55 | 2.63 | 8.69 | 301.1 | 1 | bf16 | 3.3 | 91.0 |
| Cohere Transcribe 03-2026 | 2026-11-02 | 4.56 ±0.22 | 3.04 | 4.17 | 3.53 | 7.49 | 242.4 | 1 | bf16 | 4.1 | 88.5 |
| Voxtral Small 24B 2507 (FP8) | 2026-11-04 | 5.15 ±0.20 | 3.11 | 2.67 | 4.40 | 10.42 | 40.0 | 2 | fp8-e4m3 w8a16-marlin | 50.0 | 93.0 |
| Granite Speech 5.0 470M TurboCTC | 2026-11-04 | 5.19 ±0.21 | 3.20 | 5.16 | 3.99 | 8.42 | 566.5 (c=4) | 1 | bf16 | 1.8 | 84.6 |
| Nemotron 3.5 Transcribe 30B-A4B (W8A16) | 2026-11-08 | 5.33 ±0.23 | 2.72 | 4.37 | 3.77 | 10.46 | 89.7 | 2 | int8 w8a16-marlin | 22.3 | 89.9 |
| Canary 1B v2 | 2026-11-04 | 5.46 ±0.21 | 3.45 | 4.34 | 4.52 | 9.50 | 62.4 | 1 | fp32 | 16.0 | 88.2 |
| Granite Speech 5.0 2B | 2026-11-04 | 5.56 ±0.23 | 3.17 | 5.61 | 4.18 | 9.27 | 154.9 | 1 | bf16 | 6.5 | 83.9 |
| primeline Whisper large-v3 German | 2026-11-04 | 5.64 ±0.29 | 2.89 | 4.93 | 5.46 | 9.28 | 118.4 | 1 | bf16 | 8.4 | 89.4 |
| primeline Parakeet (German) | 2026-11-04 | 5.76 ±0.21 | 3.01 | 4.82 | 5.29 | 9.92 | 216.5 | 1 | fp32 | 4.6 | 90.6 |
| primeline Whisper large-v3-turbo German | 2026-11-02 | 6.02 ±0.63 | 2.68 | 4.53 | 4.64 | 12.23 | 180.9 | 1 | bf16 | 5.5 | 90.9 |
| Nemotron Labs Unified ASR 0.6B | 2026-11-04 | 6.09 ±0.23 | 3.50 | 5.01 | 5.89 | 9.98 | 137.1 | 1 | fp32 | 7.3 | 89.7 |
| Parakeet TDT 0.6B v3 | 2026-11-04 | 6.12 ±0.22 | 3.46 | 5.01 | 6.34 | 9.67 | 233.2 | 1 | fp32 | 4.3 | 89.1 |
| Voxtral Mini 3B 2507 | 2026-11-02 | 6.66 ±0.22 | 4.66 | 4.33 | 6.57 | 11.07 | 72.4 | 1 | bf16 | 13.8 | 90.7 |
| Granite Speech 4.1 2B Plus | 2026-11-02 | 7.23 ±0.82 | 3.94 | 7.23 | 5.71 | 12.04 | 151.7 | 1 | bf16 | 6.6 | 80.2 |
| Whisper large-v3 | 2026-11-02 | 7.29 ±0.35 | 3.33 | 3.97 | 4.47 | 17.39 | 110.2 | 1 | fp16 | 9.1 | 86.4 |
| Moonshine Streaming Small (de) | 2026-11-02 | 7.32 ±0.31 | 4.58 | 6.97 | 6.41 | 11.33 | 33.0 (c=4) | 1 | fp32 | 30.3 | 83.7 |
| Qwen3-ASR 1.7B | 2026-11-02 | 7.38 ±1.51 | 4.09 | 4.32 | 5.78 | 15.32 | 188.5 | 1 | bf16 | 5.3 | 92.9 |
| Voxtral Mini 4B Realtime 2602 | 2026-11-08 | 7.57 ±0.31 | 4.46 | 5.74 | 6.90 | 13.18 | 32.7 | 1 | bf16 | 30.6 | 90.6 |
| Phi-4 Multimodal | 2026-11-02 | 8.12 ±0.49 | 4.97 | 5.86 | 8.93 | 12.71 | 79.2 | 1 | bf16 | 12.6 | 88.9 |
| Whisper large-v3-turbo | 2026-11-04 | 8.52 ±0.42 | 3.68 | 4.63 | 5.48 | 20.29 | 102.4 | 1 | fp16 | 9.8 | 86.2 |
| MOSS Transcribe-Diarize | 2026-11-02 | 9.05 ±0.41 | 6.80 | 7.35 | 7.71 | 14.33 | 160.5 | 1 | bf16 | 6.2 | 92.2 |
| VibeVoice-ASR | 2026-11-09 | 10.38 ±1.30 | 8.42 | 8.86 | 8.50 | 15.76 | 25.2 (c=4) | 1 | bf16 | 39.7 | 90.9 |
| Nemotron 3.5 ASR Streaming 0.6B | 2026-11-04 | 11.36 ±0.33 | 6.18 | 11.49 | 9.78 | 17.99 | 65.2 | 1 | fp32 | 15.3 | 80.7 |

## T5 error profile, full sets

| System | WER (pooled) % | Sub % | Ins % | Del % | Compound split/merge % of errors | Near-miss % of substitutions | Rare-word miss % | Frequent-word miss % | Runaway utt. | Empty outputs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cohere Transcribe 2.0 | 3.16 | 59 | 16 | 25 | 17.0 | 46 | 9.5 | 1.47 | 2 | 1 |
| Cohere Transcribe 03-2026 | 3.77 | 64 | 11 | 24 | 15.8 | 49 | 11.6 | 1.72 | 0 | 0 |
| Voxtral Small 24B 2507 (FP8) | 4.36 | 62 | 15 | 23 | 15.0 | 47 | 13.3 | 1.92 | 2 | 0 |
| Granite Speech 5.0 470M TurboCTC | 4.16 | 67 | 10 | 23 | 13.5 | 49 | 13.1 | 1.94 | 0 | 0 |
| Nemotron 3.5 Transcribe 30B-A4B (W8A16) | 4.04 | 60 | 19 | 21 | 15.7 | 42 | 10.8 | 1.87 | 3 | 0 |
| Canary 1B v2 | 4.55 | 69 | 13 | 18 | 17.5 | 48 | 14.8 | 1.98 | 2 | 1 |
| Granite Speech 5.0 2B | 4.34 | 67 | 13 | 20 | 14.8 | 47 | 12.7 | 2.00 | 0 | 0 |
| primeline Whisper large-v3 German | 4.60 | 67 | 15 | 17 | 12.8 | 40 | 11.7 | 2.35 | 5 | 7 |
| primeline Parakeet (German) | 4.67 | 67 | 13 | 19 | 14.5 | 48 | 14.7 | 1.97 | 2 | 2 |
| primeline Whisper large-v3-turbo German | 4.53 | 62 | 18 | 20 | 13.7 | 46 | 13.3 | 1.89 | 4 | 0 |
| Nemotron Labs Unified ASR 0.6B | 5.13 | 68 | 13 | 20 | 15.1 | 48 | 15.8 | 2.16 | 3 | 12 |
| Parakeet TDT 0.6B v3 | 5.23 | 70 | 14 | 16 | 15.0 | 46 | 15.3 | 2.19 | 3 | 8 |
| Voxtral Mini 3B 2507 | 6.02 | 67 | 14 | 19 | 12.8 | 50 | 19.8 | 2.32 | 3 | 0 |
| Granite Speech 4.1 2B Plus | 5.64 | 65 | 15 | 20 | 13.2 | 44 | 17.6 | 2.50 | 1 | 0 |
| Whisper large-v3 | 5.35 | 53 | 13 | 34 | 12.3 | 46 | 14.6 | 2.77 | 2 | 0 |
| Moonshine Streaming Small (de) | 6.10 | 68 | 14 | 18 | 11.5 | 38 | 18.0 | 2.81 | 1 | 0 |
| Qwen3-ASR 1.7B | 5.96 | 62 | 23 | 15 | 12.5 | 45 | 18.1 | 2.11 | 6 | 0 |
| Voxtral Mini 4B Realtime 2602 | 6.35 | 62 | 15 | 22 | 11.0 | 37 | 14.9 | 3.39 | 4 | 35 |
| Phi-4 Multimodal | 7.24 | 53 | 14 | 33 | 8.7 | 39 | 18.8 | 4.24 | 3 | 0 |
| Whisper large-v3-turbo | 6.24 | 51 | 11 | 38 | 11.5 | 46 | 16.1 | 3.45 | 1 | 0 |
| MOSS Transcribe-Diarize | 8.00 | 70 | 16 | 14 | 12.2 | 42 | 24.8 | 3.08 | 5 | 13 |
| VibeVoice-ASR | 9.31 | 56 | 28 | 16 | 8.4 | 34 | 22.0 | 3.38 | 13 | 190 |
| Nemotron 3.5 ASR Streaming 0.6B | 9.03 | 63 | 11 | 25 | 13.9 | 41 | 23.8 | 4.44 | 0 | 73 |
| **All 23** | 5.56 | 63 | 15 | 22 | 13.0 | 44 | 15.9 | 2.52 | 65 | 342 |

rare/frequent ratio range: 4.4 to 8.6; median 6.7
compound share range: 8.4 to 17.5

## T6 error profile, API on subset

| System | WER pooled % | Sub % | Ins % | Del % | Compound % of errors | Near-miss % of subs |
|---|---:|---:|---:|---:|---:|---:|
| Cohere Transcribe 2.0 (3090) | 3.97 | 59 | 16 | 25 | 14.0 | 46 |
| Alibaba Qwen3-ASR-Flash | 3.99 | 67 | 14 | 19 | 12.8 | 43 |
| Cohere Transcribe 03-2026 (3090) | 4.21 | 67 | 11 | 22 | 11.1 | 43 |
| Azure MAI-Transcribe 2.5 | 4.32 | 58 | 20 | 22 | 12.3 | 51 |
| ElevenLabs Scribe v2 | 4.43 | 60 | 22 | 18 | 15.5 | 45 |
| Reson8 (prerecorded) | 4.74 | 58 | 14 | 28 | 12.6 | 45 |
| Azure MAI-Transcribe 1.5 | 4.79 | 57 | 23 | 20 | 10.6 | 49 |
| Nemotron 3.5 Transcribe 30B-A4B (W8A16) (3090) | 5.05 | 59 | 24 | 17 | 16.2 | 44 |
| Granite Speech 5.0 2B (3090) | 5.21 | 69 | 12 | 19 | 11.5 | 44 |
| primeline Whisper large-v3 German (3090) | 5.25 | 75 | 11 | 14 | 12.2 | 44 |
| Voxtral Small 24B 2507 (FP8) (3090) | 5.36 | 58 | 17 | 25 | 13.6 | 45 |
| Google Gemini 3.5 Transcribe | 5.50 | 54 | 21 | 25 | 14.9 | 39 |
| Speechmatics Melia-1 | 5.59 | 57 | 18 | 25 | 8.7 | 45 |
| AWS Transcribe (de-DE) | 5.61 | 60 | 14 | 26 | 9.1 | 46 |
| Google Chirp 3 (via OpenRouter) | 5.63 | 56 | 22 | 22 | 14.2 | 35 |
| primeline Whisper large-v3-turbo German (3090) | 5.65 | 66 | 11 | 23 | 7.8 | 46 |
| Alibaba Qwen-Audio-3 ASR (diarize) | 5.81 | 68 | 16 | 16 | 14.1 | 34 |
| Mistral Voxtral Mini Transcribe 2602 | 5.83 | 63 | 17 | 20 | 11.4 | 41 |
| Google Chirp 3 | 5.85 | 57 | 23 | 20 | 16.3 | 36 |
| Alibaba Qwen-Audio-3 ASR (file) | 5.90 | 68 | 17 | 15 | 12.4 | 38 |
| Speechmatics Enhanced | 5.92 | 57 | 19 | 24 | 11.6 | 45 |
| Canary 1B v2 (3090) | 5.92 | 70 | 14 | 16 | 15.4 | 45 |
| Gladia Solaria-1 | 5.94 | 58 | 17 | 25 | 13.1 | 43 |
| primeline Parakeet (German) (3090) | 5.98 | 69 | 13 | 18 | 13.7 | 52 |
| OpenAI gpt-4o-mini-transcribe | 6.21 | 65 | 16 | 19 | 10.0 | 37 |
| Granite Speech 5.0 470M TurboCTC (3090) | 6.52 | 71 | 9 | 21 | 7.8 | 49 |
| Google Gemini 2.5 Flash | 6.56 | 62 | 20 | 18 | 17.2 | 39 |
| Whisper large-v3 (3090) | 6.78 | 54 | 16 | 30 | 11.4 | 44 |
| Qwen3-ASR 1.7B (3090) | 6.78 | 65 | 18 | 17 | 13.4 | 43 |
| Parakeet TDT 0.6B v3 (3090) | 6.83 | 69 | 13 | 18 | 10.7 | 51 |
| Granite Speech 4.1 2B Plus (3090) | 7.00 | 67 | 12 | 21 | 14.2 | 38 |
| Nemotron Labs Unified ASR 0.6B (3090) | 7.23 | 65 | 13 | 22 | 12.0 | 45 |
| Whisper large-v3-turbo (3090) | 7.25 | 59 | 15 | 26 | 11.3 | 43 |
| Voxtral Mini 3B 2507 (3090) | 7.34 | 66 | 15 | 19 | 14.2 | 41 |
| Groq Whisper large-v3-turbo | 7.51 | 53 | 19 | 28 | 10.9 | 43 |
| Moonshine Streaming Small (de) (3090) | 7.71 | 76 | 11 | 13 | 9.2 | 41 |
| Phi-4 Multimodal (3090) | 7.73 | 59 | 14 | 27 | 9.5 | 33 |
| Voxtral Mini 4B Realtime 2602 (3090) | 8.51 | 65 | 16 | 19 | 9.6 | 29 |
| MOSS Transcribe-Diarize (3090) | 9.86 | 69 | 15 | 16 | 15.5 | 35 |
| Nemotron 3.5 ASR Streaming 0.6B (3090) | 13.25 | 56 | 12 | 32 | 10.2 | 40 |
| Mistral Voxtral Small 2507 (chat API) | 16.31 | 60 | 15 | 24 | 3.3 | 16 |
| VibeVoice-ASR (3090) | 20.08 | 30 | 63 | 7 | 4.2 | 30 |

API compound share range on subset: 3.3-17.2, n=19

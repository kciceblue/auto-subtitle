# auto-subtitle

English | [中文](README.zh-CN.md)

Fully local, unattended **Japanese video/audio → Simplified-Chinese subtitle** pipeline engineered for a single 32 GB GPU (NVIDIA RTX 5090). Zero cloud APIs and zero human intervention: a multi-model acoustic ensemble gathers ~930 alternative readings per episode, `Gemma 4 31B QAT` drafts the full episode in a single long-context pass, and `Qwen3.8-27B` rewrites every display slot from the combined evidence.

> **Empirical Ceiling (2026-09-25):** Without fine-tuning the local writer, this evidence-first workflow scores **6/6/7** *(overall / expression / fidelity)* across independent [v5 rubric](QUALITY.md) reviews on the benchmark episode—one step below human fansub reference (`7/7/7–8`). Controlled writer-swap ablations establish that acoustic evidence supports `7–8`; the binding limit is the base 27B model's Chinese literary expression. Fine-tuning moved to a separate project; this repository preserves the complete local inference pipeline and empirical evaluation record. See [`design/local-ceiling-20260925.md`](design/local-ceiling-20260925.md).

---

## Architecture & Sequential 32 GB VRAM Lifecycle

```mermaid
flowchart LR
    M["Input Media<br/>(MKV / MP4 / Audio)"] --> S["1. Source ASR<br/>(ffmpeg 16 kHz + Anime Whisper ~20s Windows)"]
    S --> E["2. Multi-Model Evidence<br/>(Zipformer + Qwen3-ASR 6 Views + BandIt + Voxtral<br/>~930 Alt Readings / Ep)"]
    E --> D["3. Episode Draft<br/>(Gemma 4 31B QAT Q4, 160K ctx<br/>Single-Request Draft)"]
    D --> A["4. Alignment & Partition<br/>(Qwen3-ForcedAligner-0.6B + Display Units)"]
    A --> W["5. Evidence-First Rewrite<br/>(Qwen3.8-27B Reasoning, 12 Windows / Req<br/>via Local LLM Gateway)"]
    W --> B["6. Subtitle Build<br/>(Word-Aligned Cues + Reading-Speed Timing<br/>-> .zh.srt & .ja.srt)"]
```

Every GPU stage runs **exclusively on one 32 GB card** with strict process admission: short-lived ASR workers and the temporary Gemma `llama-server` unload the standing local LLM gateway before occupying VRAM and restore it on exit (with `409 Conflict` retry guards). Every stage is resumable on disk (`output/<stem>/work/`) and every LLM response is content-cached so reruns reproduce finished stages byte-for-byte.

---

## Benchmarks & Empirical Evaluation

### Runtime Breakdown (24-Minute Benchmark Episode, Single RTX 5090 32 GB)

| Stage | Model / Runtime | Measured Duration | Output Artifact |
|---|---|---:|---|
| 1. Source ASR | Anime Whisper (greedy + bounded seeded retry) | `13 s` | `work/source/` |
| 2a. Base Evidence | Zipformer + Qwen3-ASR (blind, short, BandIt-separated) | `5.4 min` | `work/acoustic/` |
| 2b. Extra Readings | Qwen3-ASR (auto, forced-JA, masked) + Voxtral Mini 4B | `6.0 min` | `work/extras/` |
| 3–4. Draft & Align | Gemma 4 31B QAT Q4 (`163,840` ctx) + Qwen3-ForcedAligner-0.6B | `~5–8 min` | `work/draft/`, `work/align/`, `work/pieces/` |
| 5. Evidence-First Rewrite | Qwen3.8-27B (reasoning enabled, 12 windows/req) | `12.0 min` | `work/write/` |
| **End-to-End Total** | **Sequential single-GPU execution** | **`~35–45 min`** | `output/<stem>/final/<stem>.zh.srt` |

*3-minute fresh smoke run completed all stages in `5.2 min` (`evidence 143 s`, `draft 21 s`, `write 134 s`, `43/43` slots answered).*

### Controlled Local Ceiling Study ([v5 Rubric](QUALITY.md))

| Experiment / Condition | v5 Score *(Overall / Expression / Fidelity)* | Key Finding |
|---|---|---|
| **Retained Local Recipe (`Q-mirror`, Qwen3.8-27B)** | **6/6/7 × 2** | Ties the complex 10-stage `F-g5` pipeline using one writer call per 12 windows |
| Human Fansub Reference | **7/7/7, 7/7/8** | Blind pairwise puts local recipe one step below human (`−1, −1`) |
| Layout Control (Human text in machine timing layout) | **7/7** | Proves cue timing/layout is not the bottleneck |
| Writer-Swap Control (Same local evidence → Frontier writer) | **7/7/8, 8/8/8** | Proves local ASR evidence is sufficient; writer expression is the binding limit |
| Model-Tier Ladder (Same inputs & instructions) | `Qwen 27B ≈ Haiku 4.5 (6/6)` < `Sonnet 5 (6/7)` < `Opus 5.5 (7–8)` | Larger local models (`122B-A10B`, `IQ3`, `GLM`) did not surpass 27–31B |

All experiment logs and ablations since 2026-09-14 are documented in [`design/README.md`](design/README.md).

---

## Key Engineering Trade-Offs & Lessons Learned

- **Evidence-first single-pass rewrite beat complex multi-stage repair chains:** After testing self-critique, blind back-translation, meaning audits, pair revision, and register rewrites, feeding all ~930 acoustic readings + episode draft directly into `Qwen3.8-27B` matched the 10-stage pipeline's score (`6/6/7`) while cutting architectural complexity and failure surface.
- **Fail-closed stage integrity & deterministic replay:** Completed stages freeze artifact hashes; editing a frozen output or mutating `--title` mid-run raises an explicit integrity error rather than silently mixing stale and fresh stages. Replaying cached episode-10 inputs reproduces all 280 slot texts and both SRTs byte-for-byte.
- **Thinking-budget fallback without dropping cues:** If a reasoning call exhausts its 32K token budget (observed on 1 of 6 writer batches in episode 10), the client retries deterministically with thinking disabled; any slot still unanswered after retry falls back cleanly to its aligned Gemma draft and is logged in `work/write/texts.json`.
- **Evaluator independence:** Because self-model review graded ~1 point more leniently than independent evaluation at the `6/7` boundary, [QUALITY.md](QUALITY.md) enforces strict separation between generation and external rubric / blind pairwise scoring.

---

## Usage & Reproducibility

### Prerequisites

- Linux with an NVIDIA 32 GB GPU, `ffmpeg` / `ffprobe` on `PATH`
- Python virtual environments (CUDA 12.8 wheels):
  - `.venv` from `requirements.txt`
  - `.venv-voxtral` from `requirements-voxtral.txt` (exact pins required by Voxtral)
- Local `llama.cpp` `llama-server` binary (configured in `profiles/long-context-gemma.json`) and local gateway serving `qwen3.8-27b-dflash` at `127.0.0.1:8089`
- Local model directories under `models/` and `~/HF/asr-models/` (overridable via `QWEN3_ASR_MODEL_DIR`; full list in [`WORKFLOW.md`](WORKFLOW.md))

### Commands

```bash
./run.sh --check                 # preflight: models, runtimes, gateway, GPU, disk
./run.sh input/episode.mkv       # full local pipeline -> output/episode/final/episode.zh.srt
./run.sh                         # batch process all media in input/

# Stop after an intermediate stage for inspection
.venv/bin/python -m src.evidence_first input/episode.mkv --until draft
```

### Offline Test Suite (No GPU, Models, or Network Required)

```bash
.venv/bin/python -m unittest $(git ls-files 'tests/test_*.py' | grep -v voxtral | sed 's#/#.#; s#\.py$##')
.venv-voxtral/bin/python -m unittest tests.test_voxtral_source_native
```

Stage contracts, recovery procedures, and exact model requirements are documented in [`WORKFLOW.md`](WORKFLOW.md).

## License

MIT — see [`LICENSE`](LICENSE).

# Repository Guide & File Inventory (`instruction.md`)

**Project:** *Visual Truth Survives to the Final Layer, Yet the Readout Obeys the Cue: Representation–Output Dissociation Across Multilingual VLMs* (`Qwen2.5-VL-3B-Instruct`, `Gemma-3-4B-IT`, `Aya-Vision-8B`; `XM3600` `en/hi/bn/te` + external parallel `COCO-2017`).  
**GitHub Remote:** `https://github.com/Drazr/Research.git` (latest complete code, paper, docs, and Phase 5 scripts live on branch **`phase5`**; earlier milestone branches are `phase1`, `phase2`, `phase3`, and `main`).

---

## 1. Where to Start (By Reader Goal)

| Goal | Open First | What It Contains |
|---|---|---|
| **External / Reviewer Quick Read** | `report.md` | Self-contained full report with zero external Drive or local file links: setup, all verified tables, negative/excluded audits, limitations, and SHA-256 receipts. |
| **Compiled Paper & LaTeX Source** | `paper/main.pdf`, `paper/main.tex` | Camera-ready paper draft (`sections/00–07*.tex`, `figures/fig1–fig3*.tex`, `references.bib`). |
| **Paper Writing & Claims Dossier** | `synthesis.md` | Authoritative Phase 5 numerical compendium, claim register (`C1–C6`), figure mapping, honest phrasing rules, strict exclusion guardrails (`E1-B`), ARR reviewer framing notes, and provenance hashes. |
| **Chronological Causal Logic** | `study.md` | Step-by-step narrative showing how each experiment (`E02/E31` → `E35/E38` → `D1/C1` → `D2-A` → `D3` → `Track E` → `D4-A/B` → `D5`) motivated the next. |
| **Orchestration & Stage Plans** | `P5.md`, `docs/phase5_stage*.md` | Full Track A/B/C/D/E execution contracts, Go/Kill gates, and notebook handoffs. |

---

## 2. Top-Level Directory Map

```text
.
├── instruction.md          # This file: complete guide to every file & folder in the repo
├── paper/                  # LaTeX manuscript, TikZ/PGF figures, bibliography, and compiled PDF
├── src/                    # Production Python packages across Stage 1–5, Phase 2–3, Postlim, Phase 5
├── scripts/                # Jupyter notebooks (.ipynb) and Colab recovery/cell helpers (.py)
├── tests/                  # 70 deterministic CPU unit & contract tests (pytest)
├── docs/                   # Detailed stage specifications & handoffs (Stage 1–5, Phase 2–3, Phase 5)
├── configs/                # Pinned model revisions/policies and dataset/evaluation protocol JSONs
├── data/                   # Small versioned dataset & split-planning manifests (plus data/README.md)
├── references/             # Literature survey synthesis & M1/M2 source manifests
├── reports/                # Stage 1–3 implementation, integration, planning & solver audit reports
└── tools/                  # Standalone split-audit verification script
```

---

## 3. Root Files Inventory

### 3.1 Phase 5 Main Paper, Synthesis & Planning Docs
- **`instruction.md`** — Repository navigation & file inventory guide.
- **`report.md`** — Standalone, link-free progress & results report for external readers.
- **`synthesis.md`** — Master Phase 5 evidence compendium (`C1–C6`, tables, limitations, phrasing rules, exclusions, Critique #1–#4 framing notes & To-Do, full SHA-256 ledger).
- **`study.md`** — Chronological experiment chain & decision logic guide.
- **`P5.md`** — Phase 5 master orchestration plan across **Track A** (CPU Go/No-Go screen), **Track B** (Direction 3 behavioral evaluation `E35`/`E38`), **Track C** (`C1` midpoint causal rescue), **Track D** (`D1–D5` localization, final-layer rescue, external `COCO-2017`, `CONFIRM` & replay), and **Track E** (`E1–E3` unembedding geometry, excluded `E1-B` offsets, selective abstention).
- **`final.md`** — Candidate Paper Directions 1–5 & Go/No-Go roadmap bridging Phases 1–4 into Phase 5.

### 3.2 Preliminary (`E01–E48`), Phase 1–3 & Post-Preliminary (`P1–P4`) Docs
- **`research.md`** — Core research questions (`G9–Q6`, `G7`, `G14–Q12`, `G2–Q2`, etc.).
- **`prelim.md`** — Full preliminary experiment design cards (`E01`–`E48`).
- **`experiments.md`** — Index of preliminary (`Qwen`/`Gemma`) and post-preliminary (`P1–P4`, `Aya`) experiments.
- **`directions.md`** — Historical post-Phase 1–3 research directions & gap audit.
- **`M1.md`**, **`M2.md`**, **`paper.md`** — Methodologies, architecture notes, and 164-paper annotated bibliography.
- **`plan.md`**, **`phase1.md`**, **`phase2.md`**, **`phase2_handoff.md`**, **`phase3.md`** — Detailed execution plans and results reviews for Phases 1–3.
- **`postlim.md`**, **`P1.md`**, **`P2.md`**, **`P3.md`**, **`P4.md`** — Separate historical post-preliminary pooling-portability study (Aya setup, SCREEN reconciliation, locked `P3 CONFIRM`, and `P4` replay + related-image audit).
- **`quality.md`** — Paper quality and reporting checklist.

### 3.3 Repo Operations, Config & Environment Specs
- **`README.md`** — Initial project overview & storage architecture (`PHASE1_ROOT`).
- **`AGENTS.md`** — Engineering invariants, stage integration rules, and Colab worker delivery rules.
- **`requirements-data.txt`**, **`requirements-stage2-cpu.txt`**, **`requirements-l4.txt`** — Pinned Python dependency lists for data prep, CPU scoring, and L4 GPU inference.
- **`.env.example`**, **`.gitignore`**, **`.gitattributes`** — Environment template and Git exclusion rules (keeping raw images, checkpoints, `.npy` arrays, `.env`, and `.local/` outside Git).

---

## 4. `paper/` — LaTeX Manuscript & Figures

- **`paper/main.tex`** — Top-level two-column ARR/ACL paper wrapper.
- **`paper/main.pdf`** — Compiled paper PDF (`185 KB`).
- **`paper/references.bib`** — BibTeX bibliography.
- **`paper/sections/`:**
  - `00_abstract.tex` · `01_introduction.tex` · `02_method.tex` · `03_experiments.tex` · `04_related_work.tex` · `05_conclusion.tex` · `06_limitations.tex` · `07_appendix.tex`
- **`paper/figures/`:**
  - `fig1_hero.tex` (Neutral intact vs. 3-regime collapse) · `fig2_mechanism.tex` (Layer-`L` truth persistence + `lm_head` alignment) · `fig3_rescue.tex` (`L/2` vs. `L` causal rescue & ranking-threshold dissociation)

---

## 5. `src/` — Source Code Architecture (213 Files Across 11 Packages)

### 5.1 Phase 5 Pipeline (`src/phase5/`, 64 Files)
- **Shared Core & Prompts:**
  - `contracts.py` (Track A/B/D/E namespaces, gates, seeds), `prompts.py` (frozen binary/joint/cue templates & `continuation_ids`), `prepare.py` (Stage A1/B1 plan initializer), `stage2.py` (`explicit_ref`, `load_plan`, receipts).
- **Track A (`a2_*`, `a3_*`, `a4_synthesize.py`):**
  - `a2_common.py`, `a2_cached.py`, `a2_learning.py` (Dir 1 calibration/`E20` + Dir 4 `E13`), `a2_geometry.py` (Dir 2 `E02/E23/E33` + Dir 4 subspace), `a2_consistency.py` (Dir 5 `E46`/consistency), `a2_run.py`; conditional follow-ups `a3_common.py`, `a3_dir2.py`, `a3_dir4.py`, `a3_dir5.py`, `a3_run.py`; synthesis & fresh-subprocess replay `a4_synthesize.py`.
- **Track B (`b2_*`, `b3_*`):**
  - `b2_adapter.py` (shared Qwen/Gemma/Aya adapter + prefill hooks + template-order checks), `b2_run.py` (`E35`, `E38`, Aya midpoint/`E31`/`E23`), `b3_common.py`, `b3_e35.py`, `b3_e38.py`, `b3_aya_repr.py`, `b3_checkpoint.py`.
- **Track C (`b4_*` / `C1` Midpoint Rescue & Audit):**
  - `b4_shared.py`, `b4_audit.py` (relaxed joint re-parse closing `E36`), `b4_rescue_spec.py`, `b4_rescue_gpu.py` (with `extend_random_match`), `b4_score.py`, `b4_checkpoint.py`.
- **Track D (`d1_*`–`d5_*` & `confirm_v2/`):**
  - **D1:** `d1_common.py`, `d1_audit.py` (decoupling + class-stratified `E38`), `d1_rescue_spec.py`.
  - **D2:** `d2_shared.py`, `d2_gpu.py`, `d2_localize_gpu.py` (4-depth `L/4..L` capture), `d2_order_gpu.py` (`unsupported_by_template` smokes), `d2_score_common.py`, `d2_score_localize.py`, `d2_score_order.py`, `d2_checkpoint.py`.
  - **D3:** `d3_shared.py`, `d3_rescue_spec.py`, `d3_rescue_gpu.py` (final-layer `L` sweep + `SCREEN`), `d3_score.py`, `d3_checkpoint.py`.
  - **D4-A (External COCO-2017):** `d4_shared.py`, `d4_prepare.py`, `d4_gpu.py`, `d4_score.py`, `d4_checkpoint.py`.
  - **D4-B (`CONFIRM` `720`-Image Locked & 2-Arm Amended Runs):** `confirm_v2/plan.py`, `confirm_v2/gpu.py`, `confirm_v2/score.py`, `confirm_v2/checkpoint.py`, plus `track_e_confirm.py`.
  - **D5 (Final Reconciliation & Replay):** `d5_synthesize.py` (produces `body.json`, `paper_tables.json`, `track_d_review.md` and verifies via fresh subprocess).
- **Track E (`e1_*`, `e2_abstain.py`, `e3_checkpoint.py`):**
  - `e1_shared.py`, `e1_readout_geometry.py` (`W_lm[Yes] - W_lm[No]` alignment `E1-A`), `e1_offset_recovery.py` (archived `E1-B`, excluded from paper claims), `e2_abstain.py`, `e3_checkpoint.py`.

### 5.2 Earlier & Supporting Packages (`src/`)
- **`src/common/`:** `contracts.py` (immutable `ModelInput`, `LockedConfirmInput`, split guards), `cache_keys.py`, `data.py`, `storage.py`.
- **`src/models/`:** `hf.py`, `registry.py`, `spans.py` (frozen Qwen/Gemma extraction & span logic).
- **`src/stage1/`–`src/stage5/`:** Phase 1 data/model configuration (`stage1`), cached feature & `E03` lexical extraction (`stage2`), `G0` + ridge fits & solver-budget amendment (`stage3`), `E01/E04/E19/E25` scoring (`stage4`), and reporting (`stage5`).
- **`src/phase2/` & `src/phase3/`:** Phase 2 (`E07/E11/E17/E29/E30`) and Phase 3 (`E12/E23/E31/E39/E40/E41/E44/E46`) workers.
- **`src/postlim/`:** `aya_setup.py` (reused by Phase 5 Aya wrapper) plus legacy `p1b`, `p1c`, `p3_confirm`, `p4`, and `related_image` stages.

---

## 6. `scripts/`, `docs/`, `configs/`, `data/`, `tests/`

- **`scripts/` (Colab Notebooks & Helpers):**
  - `scripts/phase5/` contains **67 primary Colab notebooks** covering `init_p5`, `prepare_p5_{a1,b1}`, all `A2–A4`, `B2–B4`, `D1–D5`, `E1–E3` runners, plus `build_p5_d4_external_manifest.ipynb` (builds the `COCO-2017 val` + `NLLB-200` external manifest).
  - `scripts/phase5/helpers/` preserves the **24 resume, recovery, and Colab cell-patch scripts/notebooks** (`stage2/`, `stage3/`, `stage4/`, `stage6/`) used during L4 execution.
  - `scripts/postlim/` (`27` notebooks + `p3_references.json`), `scripts/phase2/` (`10`), `scripts/phase3/` (`15`), `scripts/stage1–5/` (`28`).
- **`docs/` (37 Specification & Contract Documents):**
  - Detailed Phase 5 stage plans (`docs/phase5_stage2_plan.md` through `docs/phase5_stage9_d5_plan.md`) alongside Stage 1–5 and Phase 2–3 interface/contract docs.
- **`configs/` & `data/manifests/`:**
  - `configs/models.json` (pinned HF revisions, precision, image processor kwargs, decoder paths).
  - `configs/protocol.json` (4 languages, `25` WordNet categories / `14` primary categories, split sizes `2160/180/180/360/720`, masked cell).
  - `data/manifests/` (`g9q6_split_planning_audit.json`, `g9q6_preliminary_cards.json`, `source_hashes.json`, etc.).
- **`tests/` (70 Test Modules):**
  - Comprehensive CPU test suites for every stage, including 20 `test_phase5_*.py` modules covering prompt tokenization, anti-leakage CV folds, hook zero-delta parity, `bfloat16` norm-matching controls, D4 lock/amendment guards, Track E exclusion rules, and D5 fresh-subprocess replay.
- **`references/`, `reports/`, `tools/`:**
  - `references/analysis.md`, `m1_source_manifest.json`, `m2_source_manifest.json`; `reports/stage1–3*.md`; `tools/reproduce_split_audit.py`.

---

## 7. Data Kept Outside Git & Reproducibility Setup

Because binary datasets, model weights, and hidden-state arrays exceed GitHub limits, `.gitignore` excludes `/phase1/`, `/datasets/`, `/features/`, `/predictions/`, `/checkpoints/`, `*.npy`, `*.safetensors`, `.env`, and `.local/`. All immutable runtime artifacts and JSON/MD receipts live in Google Drive under `PHASE1_ROOT = /content/drive/MyDrive/phase1` (see exact paths & SHA-256 digests in `synthesis.md` §7 and `report.md` §4).

### Running Tests or Compiling the Paper on a New PC
```bash
git clone https://github.com/Drazr/Research.git
cd Research
git checkout phase5

# 1. Run CPU unit tests (example: Phase 5 suite)
pip install -r requirements-stage2-cpu.txt pytest
python -m pytest tests/test_phase5_*.py

# 2. Compile the LaTeX manuscript (requires TeX Live / MiKTeX)
cd paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

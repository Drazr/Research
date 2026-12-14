# Phase 3 execution plan — G9–Q6 Mechanistic & Behavioral Closure (plus isolated G7 probe)

Phase 3 began with independent CPU and L4 tracks (Parts A and B), building on the [Phase 1 review](phase1.md#phase-1-results-review--19-november-2026) and [Phase 2 review](phase2.md#phase-2-results-review--decision-register--20-november-2026). [Part 3](#part-3--e46-caption-view-decision-turnover) adds E46 as the final preliminary experiment before the post-preliminary phase. See [prelim.md §13](prelim.md#13-post-phase-1-and-post-phase-2-candidate-preliminary-experiments-e31e45) and [§6](prelim.md#6-detailed-later-preliminary-reserve) for the earlier scientific cards.

## Scientific scope & paper-boundary guardrail

Phase 3 targets the two ARR-worthy hooks uncovered in Phase 2 plus Phase 1's visual-routing mystery, while keeping **G7** strictly isolated so the research narrative never splits into two half-finished papers:

- **Primary G9–Q6 story (7 experiments across Tracks A & B):**
  1. *Asymmetric pooling & multimodal routing:* `E40` (CPU) + `E39+E31` (L4 GPU) + `E23` (L4 GPU).
  2. *Ranking vs. label-free probability calibration & selective risk:* `E41` (CPU) + `E44` (CPU) + `E12` (CPU).
- **Isolated G7 behavioral branch (`E35` only, L4 GPU):**
  - Executed and reported in its own namespace (`phase3/g7_e35/`) with its own decision entry.
  - **Paper-scope rule:** Phase 3 synthesis decides whether `E35` becomes the behavioral capstone of the `G9–Q6` paper or splits into a standalone `G7` paper. `E35` never alters `G9–Q6` claims or thresholds.
- **Frozen invariants across both tracks:**
  - Phase 1 (`PHASE1_ROOT/{datasets,shared,cache,features,checkpoints,predictions,results}/`) and Phase 2 (`PHASE1_ROOT/phase2/`) remain **strictly read-only**. All Phase 3 outputs live under `PHASE1_ROOT/phase3/`.
  - **`CONFIRM` (720 images) stays CLOSED** throughout Phase 3. (`CONFIRM` opens only in a single preregistered post-Phase-3 confirmation after the final paper story and any 3rd/larger model are locked.)
  - Reuse the exact frozen `FIT` (2,160) / `DEV-S` (180) / `DEV-C` (180) / `SCREEN` (360) partitions, 25 ordered categories, 14 fixed primary macro, preserved unknown cell `6a20677eee04fd08`, and frozen Stage 4 `(2000, 360)` bootstrap matrix (`PCG64(2026111804)`).
  - Detailed per-stage execution contracts will be finalized one stage at a time before coding each stage.

---

## Part A: CPU Track (`E40`, `E41`, `E44`, `E12`)

**Goal:** Zero-GPU, high-speed (~10–15 min wall-clock) mechanistic and calibration closure reusing Phase 1 & Phase 2 verified features, heads, statistics, and logits. **Track A can start and finish completely independently of Track B.**

| Stage | Work and handoff | Parallel execution | Est. Colab CPU time |
|---|---|---|---|
| **A1. Verify inputs & freeze CPU plan** | Bind Phase 1 Stage 4 release (`eb5cad38...`) and certified Phase 2 plan/outputs (`phase2.md` §2.9 & §4.7). Pre-initialize all `PHASE1_ROOT/phase3/` parent directories, run two-process `storage_probe`, verify `E12` FIT image-pair & source-PCA prerequisites, `E41` FIT/DEV-C/SCREEN bindings, `E44` DEV-C cutoff inputs, and publish immutable `phase3_cpu_plan`. | Runs once on 1 CPU runtime. Flush/unmount Drive afterward before launching Stage A2 parallel runtimes. | ~1–2 min |
| **A2. Parallel CPU fan-out (all 4 experiments × 2 models)** | Launch all 4 CPU experiments independently per `MODEL` (`qwen`, `gemma`):<br>• **`E40`** (cross-depth `L/4, L/2, 3L/4, L` + `caption_only` E30 head × pooling swap)<br>• **`E41`** (label-free `E11` + regularized full-covariance CORAL whitening + `E11+source_dev_c` vs `target_dev_c` ladder across both poolings)<br>• **`E44`** (`E19` 50%/75%/90% selective coverage & retained risk under `caption_mean`, `E11`, and `E17`)<br>• **`E12`** (PCA-64 image-anchored Procrustes vs ridge linear map on `caption_mean` residual `G_res`) | **Up to 8 CPU runtimes in parallel** (4 experiments × 2 models), zero cross-experiment dependencies. | ~2–5 min / run (~5–8 min total in parallel) |
| **A3. CPU Track synthesis & Track B gating** | Authenticate all 8 Stage A2 analysis artifacts, evaluate predeclared Track A decision rules (whether `E40` confirms caption-only vs visual swap, whether `E41`+`E44` solve probability/selective-risk without target labels, whether `E12` closes `G_res`), publish `phase3_cpu_summary`, and confirm/refine Track B GPU priorities (e.g., whether `E39+E31` should run `SCREEN`-only or add `FIT` matched heads). | Runs once on 1 CPU runtime (does not block launching Track B's `SCREEN`-only GPU jobs if already desired). | ~1 min |

### CPU Track parallel worker map (8 independent runs)

| Experiment | Runtime | Reused Phase 1 / Phase 2 inputs (read-only) | New Phase 3 outputs (`PHASE1_ROOT/phase3/...`) |
|---|---|---|---|
| **E40** | CPU × 2 (`qwen`, `gemma`) | Stage 4 matched blocks across all 4 depths × 2 conditions; Stage 2 SCREEN features; Stage 3 heads/scalers; Phase 2 E30 midpoint ref. | `predictions/e40_crossed/<model>/`, `results/e40/<model>/` |
| **E41** | CPU × 2 (`qwen`, `gemma`) | Stage 2 `FIT`/`DEV-C`/`SCREEN` midpoint features (`last_caption` + `caption_mean`); Stage 3 heads & FIT stats; Phase 2 E11/E17 refs. | `predictions/e41_cov/<model>/`, `results/e41/<model>/` |
| **E44** | CPU × 2 (`qwen`, `gemma`) | Stage 4 `DEV-C` & `SCREEN` logits; Phase 2 E17 DEV-C blocks & calibrators; Phase 2 E11 adapted SCREEN blocks + newly scored `caption_mean` DEV-C cutoffs. | `results/e44/<model>/` |
| **E12** | CPU × 2 (`qwen`, `gemma`) | Stage 2 `FIT`/`DEV-S`/`SCREEN` `caption_mean` midpoint features (paired FIT image anchors); Stage 4 `caption_mean` SCREEN blocks. | `maps/e12/<model>/`, `predictions/e12/<model>/`, `results/e12/<model>/` |

---

## Part B: L4 GPU Track (`E39+E31`, `E23`, `E35`)

**Goal:** Minimal, high-signal fresh L4 GPU forwards on **`SCREEN`-only first** (360 images) to resolve token-position pooling noise (`E39`), decoder visual-token routing (`E31`), direct visual-input sensitivity (`E23`), and isolated G7 structured reporting (`E35`).

| Stage | Work and handoff | Parallel execution | Est. Colab time |
|---|---|---|---|
| **B1. Pre-GPU CPU prep & pair/prompt freeze** | Run once on CPU (can overlap with Stage A1):<br>• Build deterministic **E23** disjoint `SCREEN` opposite-label image pairs (label/metadata-only rule, shared across all 4 languages, zero model scores accessed).<br>• Freeze **E39+E31** exact token-span extraction spec (`first`, `middle`, `penultimate`, `last_non_punct`, `first_half_mean`, `second_half_mean`, `last_caption`, `caption_mean` + decoder visual-token mean + caption-to-visual attention mass; `SCREEN` first).<br>• Freeze **E35** fixed category-ID prompt templates & deterministic JSON/Yes-No parser (14 primary categories; isolated G7 schema).<br>• Publish immutable `phase3_gpu_plan` under `phase3/plans/`. | Runs once on 1 CPU runtime; can run **in parallel with Stage A1/A2**. | ~1–2 min (CPU) |
| **B2. Parallel L4 GPU execution (3 independent GPU jobs × 2 models)** | Launch all 3 GPU jobs independently per `MODEL` (`qwen`, `gemma` with `HF_TOKEN` secret), using `bfloat16`, `eager`, batch 1, 32-image chunks, first/last repeat checks, and explicit-ref resume:<br>• **`E39+E31` combined extractor** *(1 shared forward per `SCREEN` view captures all 8 sub-caption token slices + decoder visual-token states + caption-to-visual attention mass across fixed depths)*<br>• **`E23` swapped-image extractor** *(midpoint `image_caption` `last_caption` + `caption_mean` on authentic vs opposite-label crossed `SCREEN` pairs)*<br>• **`E35` G7 structured reporter** *(isolated G7 branch: individual binary queries + joint multilabel category-ID report on 360 `SCREEN` images × 4 caption contexts + image-only)* | **Up to 6 L4 GPU runtimes in parallel** (3 jobs × 2 models), or queued per model on 1–2 L4s. Zero cross-job dependencies. | • `E39+E31`: ~20–35 min / model<br>• `E23`: ~15–25 min / model<br>• `E35`: ~20–35 min / model |
| **B3. Parallel CPU scoring & analysis (as each GPU job finishes)** | As soon as any model's Stage B2 GPU release publishes, immediately score & analyze on CPU:<br>• **`score_e39_e31`** (score frozen `last_caption` & `caption_mean` heads across all 8 sub-caption positions; analyze decoder visual-token accessibility & caption-to-visual attention vs `E01` gaps)<br>• **`score_e23`** (score frozen midpoint heads on authentic vs crossed pairs; compute paired signed shift toward positive image per category & language)<br>• **`score_e35`** *(isolated G7)* (format compliance, per-category F1/AUROC, exact-set accuracy by multiplicity, paired probe-minus-reporter gap vs Phase 1 `E01`/`E02`) | **Up to 6 CPU runtimes in parallel**; each starts immediately when its own Stage B2 GPU release completes (no waiting for other GPU jobs). | ~2–4 min / run (CPU) |
| **B4. Conditional `E39+E31` FIT extension** | **Skipped for both checkpoints.** Frozen-head E39 and the E31 accessibility diagnostic support the scoped preliminary claims. See the finalized B4 decision below. | Hand the B3 references and the skip decision to joint synthesis. | No jobs |

### L4 GPU Track parallel worker map (6 independent GPU runs + 6 CPU scoring runs)

| Experiment | Scope | GPU workload (Stage B2) | CPU analysis (Stage B3) | Output namespace (`PHASE1_ROOT/phase3/...`) |
|---|---|---|---|---|
| **E39 + E31** | G9–Q6 | 1 shared forward per `SCREEN` draw-0 view (`image_caption` + `caption_only`) capturing 8 caption slices + decoder visual tokens + attention mass. | Frozen-head token-position curves + attention/visual-routing correlations. | `features/e39_e31/<model>/`, `results/e39_e31/<model>/` |
| **E23** | G9–Q6 | Midpoint `image_caption` (`last_caption` + `caption_mean`) on deterministic opposite-label `SCREEN` pairs. | Frozen-head paired signed image-sensitivity shifts & category-wise bootstrap. | `features/e23/<model>/`, `results/e23/<model>/` |
| **E35** | **G7 (Isolated)** | 360 `SCREEN` images × (`en, hi, bn, te` + `image_only`): individual binary queries + joint multilabel fixed-ID generation. | Format compliance, per-category & exact-set metrics, probe-vs-reporter gap. | `g7_e35/outputs/<model>/`, `g7_e35/results/<model>/` |

---

## Joint Phase 3 Final Stage: Unified Synthesis & Paper-Lock Decision

| Stage | Work and handoff | Parallel execution | Est. time |
|---|---|---|---|
| **Stage 5 (Joint Synthesis)** | Authenticate the accepted A3 summary and the four B3 analysis refs on mounted `PHASE1_ROOT`, including E23 prediction lineage. Record B4 as skipped and E35 as excluded. Run fresh-subprocess independent readback and publish `phase3_release` and `phase3_review.md`. Scope the G9–Q6 claims to the observed evidence and plan any post-preliminary confirmation separately. | Runs once on CPU after A3 and B3 are ready and the B4 disposition is recorded. | Verify on mounted Drive |

---

## Execution timeline for Parts A/B and E46

1. **Wave 1 (CPU prep, ~2 min):** Run **Stage A1** (`prepare_phase3_cpu`) and **Stage B1** (`prepare_phase3_gpu`) in parallel (2 CPU runtimes). Flush/unmount Drive.
2. **Wave 2 (Full parallel fan-out):**
   - **CPU runtimes (up to 8 parallel, ~5–8 min):** Run `E40`, `E41`, `E44`, and `E12` for both `qwen` and `gemma`.
   - **L4 GPU runtimes (in parallel with Wave 2 CPU!):** Run `E39+E31`, `E23`, and `E35` for `qwen` and `gemma` (up to 6 L4s, or 2 L4s queueing `E39+E31 → E23 → E35` per model).
3. **Wave 3 (Rolling CPU scoring, ~3 min each):** Run **Stage A3** as soon as CPU Track finishes; launch `score_e39_e31`, `score_e23`, and `score_e35` on CPU immediately as each L4 job completes.
4. **Wave 4 (Parts A/B synthesis):** The joint release readback authenticates the earlier CPU and L4 results. E46 can verify its Phase 2 inputs independently.
5. **Part 3 (E46):** Run C1 once, run both C2 models in parallel, then run C3 once before planning the post-preliminary phase.

---

## Stage A1: finalized CPU foundation specification — 20 November 2026

Planning freeze `phase3-cpu-stageA1.v1`. This section finalizes **CPU Track Stage A1 only**: shared `src/phase3/` storage/namespace/resume contracts, read-only binding of certified Phase 1 + Phase 2 artifacts, inventory resolution and preflight checks for all four CPU Track workers (`E40`, `E41`, `E44`, `E12`), frozen Track A decision thresholds, `PHASE1_ROOT/phase3/` parent pre-initialization, and `scripts/phase3/prepare_phase3_cpu.ipynb`. Stages A2–A3 and Track B remain overview-only until finalized in turn.

### A1.1 Read-only Phase 1 & Phase 2 upstream bindings

Stage A1 binds immutable Phase 1 and Phase 2 pointers once on Colab CPU (pinned `requirements-stage2-cpu.txt`, Python 3.11/3.12, single BLAS/OpenMP thread) with **zero writes outside `PHASE1_ROOT/phase3/`**, **zero raw image IO**, and **`CONFIRM` strictly closed**:

| Upstream artifact | Authoritative relative path under `PHASE1_ROOT` | Pinned SHA-256 | Role in Track A |
|---|---|---|---|
| **Phase 1 Stage 4 release** | `results/stage4/releases/20261119T064951Z-07e6f916a67f46fdb88c1812763534bc/_COMPLETE.json` | `eb5cad38deecdd34e57f88f54a8a4fd8c47d7686fc3d159c240cde657d27c94c` | Bound via `src.phase2.inputs.bind_phase1`: supplies Stage 4 matched blocks across all 4 depths, `(2000, 360)` bootstrap, Stage 3 frozen heads/scalers/FIT stats, Stage 2 feature releases, unflagged G0 (`p = 0.362`). |
| **Phase 2 `phase2_plan`** | `phase2/plans/20261119T163039Z-52eb4650cec3436bb4bf989afe3cc303/_COMPLETE.json` | `c2d8e153802ebfefd1caddcb7b0cfc9e681bd1b978a422e4475c3187effbd62d` | Verifies shared `plan_identity`, `lineage_identity`, `dataset_fingerprint`, midpoints (`qwen` 18, `gemma` 17). |
| **Phase 2 `phase2_e17_auth`** | `phase2/plans/20261119T162232Z-710a83aae9064c1aa26086b34b17bf45/_COMPLETE.json` | `129cba3ef774dc4c69ecfeabc8547e2aa2186567ec1ee77fb047fc39ba96ddff` | Certifies baseline DEV-C transfer lineage for `E41` and `E44`. |
| **Phase 2 E29 analysis & gate** | `qwen`: `.../e29/qwen/20261119T173548Z-.../_COMPLETE.json` & `.../e29_gates/20261119T173548Z-...-gate/_COMPLETE.json`<br>`gemma`: `.../e29/gemma/20261119T173446Z-.../_COMPLETE.json` & `.../e29_gates/20261119T173446Z-...-gate/_COMPLETE.json` | `qwen`: `77a8dc8f...` / `3975fedb...`<br>`gemma`: `ae3b5183...` / `7434bee0...` | Reference midpoint `image_caption` & `caption_only` pooling gaps for `E40` and residual `G_res` for `E12`/`E41`. |
| **Phase 2 E30 analysis** | `qwen`: `phase2/results/e30/qwen/20261119T230416Z-8c601fa863604e3395624e37382fdedb/_COMPLETE.json`<br>`gemma`: `phase2/results/e30/gemma/20261119T225928Z-682c54d91984488aacffba40ab0f6b2c/_COMPLETE.json` | `qwen`: `0dbe25f3...`<br>`gemma`: `0de28dc4...` | Supplies already-scored midpoint `image_caption` crossed blocks so `E40` reuses them without recomputing. |
| **Phase 2 E11 analysis** | `qwen`: `phase2/results/e11/qwen/20261119T230112Z-af0550ca6a0c494e8a4f9d1728af213e/_COMPLETE.json`<br>`gemma`: `phase2/results/e11/gemma/20261119T230113Z-af983c1752eb4861a0c9390d53c096e5/_COMPLETE.json` | `qwen`: `552d0f4f...`<br>`gemma`: `09fa67ee...` | Supplies midpoint `caption_mean` `mean_shift`/`mean_scale` adapted blocks for `E41` and `E44`. |
| **Phase 2 E17 analysis** | `qwen`: `phase2/results/e17/qwen/20261119T174402Z-317626df13c944b188686ba32d9b92cb/_COMPLETE.json`<br>`gemma`: `phase2/results/e17/gemma/20261119T220802Z-167de08008b74942813cdf81ca061e43/_COMPLETE.json` | `qwen`: `fcb7c5b1...`<br>`gemma`: `ab3d8114...` | Supplies midpoint `last_caption` DEV-C off-diagonal blocks & calibrators for `E41` and `E44`. |

*(Full 64-character hashes are pinned in [phase2.md §2.9 & §4.7](phase2.md#29-stage-1--stage-2-certified-completion-ledger--20-november-2026) and embedded in `src/phase3/cpu_plan.py`.)*

### A1.2 Per-worker inventories & scoped authorizations frozen in `phase3_cpu_plan`

Stage A1 resolves and verifies all upstream pointers once so Stage A2 workers never search directories or re-verify raw images:

1. **`E40` inventory (Cross-depth & `caption_only` E30 swap):**
   - All **4 fixed depths** per model (`qwen`: `[9, 18, 27, 36]`; `gemma`: `[9, 17, 26, 34]`) × 2 conditions (`image_caption`, `caption_only`) × 2 poolings (`last_caption`, `caption_mean`) × 4 target languages (`en, hi, bn, te`).
   - Resolves all **64 reused Stage 4 matched SCREEN blocks/model**, all **64 Stage 2 SCREEN feature release refs/model**, and all **64 Stage 3 selected source systems/model**.
   - Reuses Phase 2 E30's 8 midpoint `image_caption` crossed blocks per model; schedules the remaining **7 `(depth, condition)` pairs = 56 new crossed blocks (224 routes) per model**.
   - Preflight assertion: verifies identical dimension, residual-stream hook (`decoder:<depth>`), and `model_plan` reference across `last_caption` and `caption_mean` at every `(depth, condition)`.
2. **`E41` inventory & scoped authorization (`phase3.e41_cov_and_calibration`):**
   - Scope: fixed **midpoint** (`qwen` 18, `gemma` 17) AND **final depth** (`qwen` 36, `gemma` 34) under `image_caption`, for **both** `last_caption` and `caption_mean`.
   - Reuses Phase 2 E17's midpoint `last_caption` DEV-C blocks & calibrators and Phase 2 E11's midpoint `caption_mean` diagonal adapted blocks.
   - Authorizes reading verified Stage 2 `FIT` (2,160 images, **unlabeled input-only** for `E11_cov` CORAL/whitening in source-FIT PCA subspace `r ∈ {64, 256}` — zero target labels!), `DEV-C` (180 images, for `source_dev_c` / `target_dev_c` calibrators on the newly covered pooling/depth cells), and `SCREEN` (360 images) features.
   - Freezes the 7-arm supervision ladder: `raw` (`source_only_transfer`), `source_dev_c` (`source_dev_c_calibrated`), `E11_diag` (`target_fit_input_adapted`), `E11_cov` (`target_fit_input_adapted`), `E11_diag+source_dev_c` (`target_fit_input_adapted_plus_source_dev_c`), `target_dev_c` (`target_dev_c_supervised_calibration`), and `E11_diag+target_dev_c`.
   - Preflight assertion: verifies all 4 language `FIT` releases exist with identical paired 2,160 image IDs and runs an in-memory `en→en` `caption_mean` midpoint SCREEN diagonal reproduction check (`atol=0, rtol=0`) against Stage 4.
3. **`E44` inventory & scoped authorization (`phase3.e44_selective_cutoffs`):**
   - Scope: fixed midpoint `image_caption` (`qwen` 18, `gemma` 17), nominal coverages `(0.50, 0.75, 0.90)` using `c = max(p, 1-p)` with exact tie handling matching Phase 1 `E19`.
   - Reuses Stage 4 `DEV-C` & `SCREEN` logits, Phase 2 E17 `DEV-C` blocks & calibrators, and Phase 2 E11 adapted `SCREEN` blocks.
   - Authorizes scoring Stage 2 midpoint `caption_mean` `DEV-C` features (4 source diagonals + 12 off-diagonal routes under `E11` `mean_scale`) strictly to compute frozen `DEV-C` confidence cutoffs for the `caption_mean` raw and `caption_mean + E11` arms. Never tunes cutoffs on `SCREEN`; never alters Phase 1 E19 artifacts.
4. **`E12` inventory & contract (`phase3.e12_pca_maps`):**
   - Scope: fixed midpoint `image_caption` / `caption_mean` (`qwen` 18, `gemma` 17).
   - Resolves the 4 Stage 2 `FIT` (2,160 paired images), `DEV-S` (180 paired images), and `SCREEN` (360 images) `caption_mean` feature releases + 4 reused Stage 4 `caption_mean` SCREEN blocks per model.
   - Freezes exact `E12` recipe: source-FIT PCA basis `r = min(64, source_rank)`, source logistic head refitted in the `r=64` basis (`C ∈ {0.01, 0.1, 1.0, 10.0}` selected on source `DEV-S` only), and three map arms inside that shared `r=64` basis: (1) `identity_centered`, (2) `orthogonal_procrustes` (SVD orthogonal target-to-source map on paired `FIT` image anchors, zero target labels), (3) `ridge_linear` (regularized linear map, `alpha ∈ {0.01, 0.1, 1.0, 10.0, 100.0}` selected strictly by paired `DEV-S` feature reconstruction MSE, zero target semantic labels). Supervision label: `"paired_image_adapted"`.
   - Preflight assertion: verifies exact 2,160 paired `FIT` and 180 paired `DEV-S` image IDs across all 4 languages without loading feature `.npy` arrays during A1.

### A1.3 Predeclared Track A decision ranges (frozen before Stage A2)

Frozen in `src/phase3/cpu_plan.py` (`PHASE3_CPU_DECISION_RANGES`) and embedded in `phase3_cpu_plan`:

| Experiment | Consequential threshold (14-primary macro, 12-route mean, `valid_draws >= 1900`) | Practically negligible / park bound | Mandatory automatic sanity checks |
|---|---|---|---|
| **E40** | `caption_only` replicates pooling asymmetry if `caption_only` `feature_gain\|last >= 0.50 * image_caption` `feature_gain\|last` (CI excluding 0); depth-localized if final depth `L` `\|interaction\| < 0.015` AUROC. | Swap asymmetry absent at a `(depth, condition)` if both fixed-head gains and `\|interaction\|` CIs lie wholly within `[-0.015, +0.015]`. | Identical depth/hook/width/row keys; `en→en` matched self-check `atol=0, rtol=0` per depth/condition; midpoint `image_caption` matches Phase 2 E30 to `<= 1e-12`. |
| **E41** | Label-free probability parity if `E11_diag + source_dev_c` beats FIT-prior (CI > 0) and trails `target_dev_c` by `< 0.015` NLL; `E11_cov` ranking recovery consequential if AUROC gap reduction `>= 0.010` (or `>= 25%` of `G_res`, CI > 0). | `E11_cov` ranking negligible if AUROC gap-reduction CI upper bound `< 0.005`. | `mean_shift` ranking invariance `<= 1e-12`; `E11_cov` uses zero target labels; positive `T > 0`; `E17` `<= 1e-12` AUROC/AP invariance. |
| **E44** | Selective-confidence recovery consequential if at nominal 75% coverage, mean `\|coverage - 0.75\|` drops to `<= 0.030` AND mean retained risk drops by `>= 0.020` vs Phase 1 raw E19 while positive retention remains `>= 0.50`. | Negligible if retained-risk reduction CI upper bound `< 0.005` or coverage drift worsens. | Cutoffs fitted strictly on `DEV-C` (zero `SCREEN` tuning); Phase 1 E19 raw baseline reproduced to `<= 1e-12`; explicit support status (`>= 20` per outcome class). |
| **E12** | Rotational/linear recovery consequential if `orthogonal_procrustes` or `ridge_linear` reduces `r=64` `G_res` by `>= 0.010` AUROC (or `>= 33%` of `G_res`, CI > 0); constraint matters if `\|ridge - procrustes\| >= 0.010` (CI excluding 0). | Negligible if both maps' AUROC gap-reduction CI upper bounds `< 0.005`. | Zero target semantic labels in map fitting or `DEV-S` MSE ridge selection; `r=64` full-space reference reported separately from reduced-space arms. |

### A1.4 Storage, pre-initialization, and wire schema (`phase3_cpu_plan`)

- **Strict namespace guard (`src/phase3/schema.py`):** `require_phase3_namespace(namespace)` rejects any write outside `PHASE1_ROOT/phase3/`. `require_open_split(split)` rejects `"CONFIRM"` before any IO.
- **Pre-initialized parent directories (`PHASE3_PARENT_DIRS`, created once in Stage A1 before concurrent writers):**
  - `phase3/probes`, `phase3/plans`, `phase3/releases`
  - `phase3/predictions/e40_crossed/{qwen,gemma}`, `phase3/results/e40/{qwen,gemma}`
  - `phase3/predictions/e41_cov/{qwen,gemma}`, `phase3/calibrators/e41/{qwen,gemma}`, `phase3/results/e41/{qwen,gemma}`
  - `phase3/results/e44/{qwen,gemma}`
  - `phase3/maps/e12/{qwen,gemma}`, `phase3/predictions/e12/{qwen,gemma}`, `phase3/results/e12/{qwen,gemma}`
  - Track B parent dirs pre-created simultaneously (`phase3/features/{e39_e31,e23}/{qwen,gemma}`, `phase3/results/{e39_e31,e23}/{qwen,gemma}`, `phase3/g7_e35/{outputs,results}/{qwen,gemma}`) so Drive never races when Track B starts.
- **Published artifact:** `phase3/plans/<run_id>/_COMPLETE.json` (`KIND_CPU_PLAN = "phase3_cpu_plan"`, `SCHEMA_CPU_PLAN = "phase3.cpu_plan.v1"`), containing `schema`, `phase3_version`, `plan_identity`, `lineage_identity`, `dataset_fingerprint`, `protocol_fingerprint`, `phase1_stage4_release`, `phase2_refs`, `bootstrap`, `depths`, `midpoints`, `storage_probe`, `initialized_dirs`, `e40_inventory`, `e41_inventory`, `e44_inventory`, `e12_inventory`, `preflight_checks`, `decision_ranges`, `confirm_excluded: True`.

### A1.5 Stage A1 acceptance criteria & implementation ownership

Stage A1 is a single foundation unit (no parallel split needed for A1; it freezes `src/phase3/interfaces.py` and `docs/phase3_cpu_interfaces.md` so all **4 Stage A2 CPU workers** can then branch and run in parallel):

- **Owned files (Stage A1 Foundation):** `src/phase3/{__init__,schema,cpu_plan,interfaces}.py`, `docs/phase3_cpu_interfaces.md`, `scripts/phase3/prepare_phase3_cpu.ipynb`, `tests/test_phase3_cpu_foundation.py`.
- **Acceptance checklist:**
  - [ ] All local unit/fixture tests in `tests/test_phase3_cpu_foundation.py` pass (namespace guard, `CONFIRM` rejection, two-process `storage_probe`, Phase 2 ref tamper rejection, `phase3_cpu_plan` roundtrip, notebook contract).
  - [ ] `scripts/phase3/prepare_phase3_cpu.ipynb` passes on mounted Colab CPU (`PHASE1_ROOT`), passes `storage_probe` under `phase3/probes/`, pre-initializes all `PHASE3_PARENT_DIRS`, passes `E40`/`E41`/`E12` metadata & `en→en` preflight checks, and publishes immutable `phase3_cpu_plan` `{path, sha256}`.
  - [ ] Zero Phase 1 or Phase 2 mutation; zero `CONFIRM` access.

---

## Stage A2: finalized CPU parallel workers (`E40`, `E41`, `E44`, `E12`) — 20 November 2026

Planning freeze `phase3-cpu-stageA2.v1`. All four Stage A2 CPU workers import shared contracts exclusively from `src.phase3.interfaces` (plus `src.phase2.interfaces`, `src.stage3.{engine,readouts}`, `src.stage4.{plan,predictions,metrics}`) and branch in parallel from `PHASE3_A2_BASE_SHA` on `phase3` with strictly disjoint file ownership.

### A2.1 Shared Stage A2 runtime & contract rules (all 4 workers)

- **Entry binding:** Load `plan = load_phase3_cpu_plan(root, protocol, plan_ref, bind=True)` so `plan.binding` (`Phase1Binding`) is already bound and authenticated.
- **Protocol keys:** Always read categories from `protocol["category_order"]` (25 ordered categories), primary categories from `protocol["primary_categories"]` (14 categories), and SCREEN minimum support from `int(protocol["minimum_positive_and_negative"]["SCREEN"])` (`20`). Preserve unknown cell `6a20677eee04fd08` (`plant.n.02 = null`).
- **Bootstrap & metrics:** Reuse frozen Stage 4 `(2000, 360)` bootstrap (`load_bootstrap(plan.binding.stage4_plan)`) and `src.stage4.metrics` (`probabilities`, `binary_metrics`, `bootstrap_counts`, `bootstrap_binary_metrics`, `fixed_macro`, `bootstrap_interval`, `paired_image_alignment`, `support_status`). Compute all differences, macros, and 12-route means **within every bootstrap draw** before taking linear 2.5th/97.5th percentiles.
- **Colab notebooks:** 4-cell structure (`CODE_REF = 'phase3'`, `PHASE1_ROOT = Path('/content/drive/MyDrive/phase1')`, single `MODEL` selector `'qwen'` or `'gemma'` in Cell 3, `PLAN_REF` in Cell 3, single BLAS/OpenMP thread, pinned `requirements-stage2-cpu.txt`, streaming JSON progress).
- **Guardrails:** Strictly one producer per `<experiment>/<model>`; writes only under `PHASE1_ROOT/phase3/` via `publish_phase3`; Phase 1 & Phase 2 strictly read-only; `CONFIRM` strictly closed (`require_open_split`); explicit-ref resume via `verify_resume_ref`.

### A2.2 Frozen wire schemas & worker specifications

#### Worker 1 — `E40` (`src/phase3/run_e40.py`, `scripts/phase3/run_e40.ipynb`, `tests/test_phase3_e40.py`)
- **Scope:** Cross-depth (`qwen`: `[9, 18, 27, 36]`, `gemma`: `[9, 17, 26, 34]`) and `caption_only` E30 2×2 head × pooling swap.
- **Reuse:** Reuses Phase 2 E30's 8 midpoint `image_caption` crossed blocks (`plan["e40_inventory"][model]["reused_midpoint_crossed_refs"]`) and all 64 Stage 4 matched SCREEN blocks.
- **New scoring:** Scores the remaining **7 `(depth, condition)` cells** (56 new crossed blocks / 224 routes per model: `head_last_on_mean` and `head_mean_on_last`, including crossed `t→t` diagonals) via `src.stage3.engine.transform` after running in-memory `en→en` matched self-checks (`atol=0, rtol=0`) per `(depth, condition, pooling)` and asserting midpoint `image_caption` parity (`<= 1e-12`) against Phase 2 E30.
- **Outputs:**
  - Crossed blocks under `phase3/predictions/e40_crossed/<model>/<run_id>/` (`KIND_PREDICTION`, `SCHEMA_PREDICTION`).
  - Analysis under `phase3/results/e40/<model>/<run_id>/` (`KIND_ANALYSIS`, `SCHEMA_ANALYSIS`) containing per-`(depth, condition)` 4-arm summaries, paired `feature_gain_fixed_head_last`, `feature_gain_fixed_head_mean`, `interaction`, `off_distribution_collapse`, AND the paired `image_caption − caption_only` swap contrast on identical `(2000, 360)` draws.

#### Worker 2 — `E41` (`src/phase3/run_e41.py`, `scripts/phase3/run_e41.ipynb`, `tests/test_phase3_e41.py`)
- **Scope:** Unified 7-arm supervision ladder (`raw`, `source_dev_c`, `E11_diag`, `E11_cov`, `E11_diag+source_dev_c`, `target_dev_c`, `E11_diag+target_dev_c`) across **midpoint** and **final depth** (`image_caption`, both `last_caption` and `caption_mean`).
- **Reuse & new computations:**
  - Reuses Phase 2 E17's midpoint `last_caption` DEV-C blocks/calibrators and Phase 2 E11's midpoint `caption_mean` diagonal adapted blocks.
  - Fits `temp` and `temp_intercept` BFGS calibrators (exact analytic gradient, `gtol=1e-10`, `maxiter=500`, L-BFGS-B polish on `status == 2` precision loss matching Phase 2 `run_e17.py`) on `source_dev_c` and `target_dev_c` for the newly covered `(depth, pooling)` cells (explicitly verifying `T > 0` and `<= 1e-12` AUROC/AP invariance).
  - Computes **`E11_diag`** (`mean_shift` + `mean_scale` from Stage 3 FIT `statistics`, verifying `mean_shift` `<= 1e-12` AUROC/AP invariance) and **`E11_cov`** (regularized full-covariance CORAL whitening in source-FIT PCA subspace `r ∈ {64, 256}` using unlabeled `FIT` features only — **zero target labels** — projecting `H_t` into source-FIT PCA, whitening by shrunk `Sigma_t^{-1/2}`, re-coloring by `Sigma_s^{1/2}`, reconstructing back to raw space, and passing through unchanged source scaler + head).
  - Evaluates all 7 arms on reused Stage 4 `SCREEN` logits/features vs `raw`, vs `FIT-prior`, and vs `target_dev_c` on `(2000, 360)` bootstrap draws.
- **Outputs:** `phase3/predictions/e41_cov/<model>/<run_id>/`, `phase3/calibrators/e41/<model>/<run_id>/`, `phase3/results/e41/<model>/<run_id>/`.

#### Worker 3 — `E44` (`src/phase3/run_e44.py`, `scripts/phase3/run_e44.ipynb`, `tests/test_phase3_e44.py`)
- **Scope:** Selective-confidence coverage and retained risk (`E19` protocol at nominal `50%`, `75%`, `90%` coverage using `c = max(p, 1-p)` with exact tie handling) at midpoint `image_caption` across 5 arms:
  1. `last_caption:raw` (reproducing Phase 1 E19 to `<= 1e-12`),
  2. `last_caption:source_dev_c` (Phase 2 E17 `source_dev_c:temp_intercept`),
  3. `last_caption:target_dev_c` (Phase 2 E17 `target_dev_c:temp_intercept`),
  4. `caption_mean:raw` (cutoffs fitted on Stage 2 `caption_mean` `DEV-C` source diagonals),
  5. `caption_mean:e11_mean_scale` (cutoffs fitted on `caption_mean` `DEV-C` diagonals/adapted routes, evaluated on Phase 2 E11 `mean_scale` `SCREEN` logits).
- **Mandatory reporting:** Actual coverage & `|coverage - nominal|` drift, retained risk vs base error vs score-blind risk at matched coverage, positive vs negative retention rates, explicit support status (`>= 20` per outcome class), and paired differences vs `last_caption:raw` on `(2000, 360)` bootstrap draws (cutoffs held fixed during resampling).
- **Output:** `phase3/results/e44/<model>/<run_id>/` (`KIND_ANALYSIS`, `SCHEMA_ANALYSIS`).

#### Worker 4 — `E12` (`src/phase3/run_e12.py`, `scripts/phase3/run_e12.ipynb`, `tests/test_phase3_e12.py`)
- **Scope:** Image-anchored PCA-64 constrained (`orthogonal_procrustes`) vs flexible (`ridge_linear`) feature maps on midpoint `image_caption` / `caption_mean` (`G_res` residual).
- **Exact recipe:**
  - Verify exact 2,160 paired `FIT` and 180 paired `DEV-S` image IDs across all 4 languages.
  - For each source language `s`, fit a source-`FIT` PCA basis `r = min(64, source_rank)` (mean-centered on source `FIT`) and fit the `r=64` source linear category head (`C ∈ {0.01, 0.1, 1.0, 10.0}` selected on source `DEV-S` primary macro AUROC, deterministic tie-break favoring stronger regularization). Report full-space Stage 4 `caption_mean` performance separately as reference.
  - For each off-diagonal route `s ≠ t` (12 directed routes), project target `t` `FIT`/`DEV-S`/`SCREEN` features into source `s`'s `r=64` basis and compare 3 arms:
    1. `identity_centered` (target centered by target `FIT` mean, shifted to source `FIT` mean in `r=64` space),
    2. `orthogonal_procrustes` (SVD orthogonal `Q ∈ O(r)` minimizing `||Z_t Q - Z_s||_F^2` on paired 2,160 `FIT` image anchors — zero target labels),
    3. `ridge_linear` (`W = (Z_t^T Z_t + alpha I)^{-1} Z_t^T Z_s`, with `alpha ∈ {0.01, 0.1, 1.0, 10.0, 100.0}` selected strictly by paired 180-image `DEV-S` feature reconstruction MSE — **zero target semantic labels!**).
  - Report paired `SCREEN` `AUROC`/`AP`/`Brier`/`NLL` gap reductions, `ridge − procrustes` constraint contrast, recovered fraction of `r=64` `G_res`, and paired `SCREEN` feature reconstruction MSE alongside functional transfer (`supervision_label = "paired_image_adapted"`).
- **Outputs:** `phase3/maps/e12/<model>/<run_id>/` (`KIND_MAPS`, `SCHEMA_MAPS`), `phase3/predictions/e12/<model>/<run_id>/` (`KIND_PREDICTION`, `SCHEMA_PREDICTION`), `phase3/results/e12/<model>/<run_id>/` (`KIND_ANALYSIS`, `SCHEMA_ANALYSIS`).

### A2.3 Stage A2 parallel coding ownership

| Chat | Branch / base | Owned files (exclusive) | Est. Colab CPU runtime |
|---|---|---|---|
| **Chat 1: E40** | Branch from `PHASE3_A2_BASE_SHA` | `src/phase3/run_e40.py`, `scripts/phase3/run_e40.ipynb`, `tests/test_phase3_e40.py` | ~3–5 min / model |
| **Chat 2: E41** | Branch from `PHASE3_A2_BASE_SHA` | `src/phase3/run_e41.py`, `scripts/phase3/run_e41.ipynb`, `tests/test_phase3_e41.py` | ~3–5 min / model |
| **Chat 3: E44** | Branch from `PHASE3_A2_BASE_SHA` | `src/phase3/run_e44.py`, `scripts/phase3/run_e44.ipynb`, `tests/test_phase3_e44.py` | ~2–3 min / model |
| **Chat 4: E12** | Branch from `PHASE3_A2_BASE_SHA` | `src/phase3/run_e12.py`, `scripts/phase3/run_e12.ipynb`, `tests/test_phase3_e12.py` | ~3–5 min / model |


---

## Stage B1: finalized L4 GPU foundation specification (`E39+E31`, `E23`; `E35` dropped) — 20 November 2026

Planning freeze `phase3-gpu-stageB1.v1`. Based on Stage A3 priorities, **`E35` (`G7`) is dropped** (`e35_excluded = True`) so Track B focuses strictly on closing **`G9–Q6`** (`E39+E31` and `E23`).

- **Owned files (Stage B1 Foundation):** `src/phase3/gpu_plan.py`, `scripts/phase3/prepare_phase3_gpu.ipynb`, `tests/test_phase3_gpu_foundation.py` (plus Stage B1 exports in `src/phase3/{schema,interfaces}.py`).
- **Scope & artifacts (`phase3_gpu_plan`, `KIND_GPU_PLAN = "phase3_gpu_plan"`, `SCHEMA_GPU_PLAN = "phase3.gpu_plan.v1"`):**
  - Authenticates Phase 1 (`bind_phase1`), optional Stage A1 `phase3_cpu_plan` (`93cbf480...`), and Stage 1 metadata with zero raw image IO and `CONFIRM` strictly closed.
  - Freezes `E39_SITES` (8 sub-caption token slices + Unicode `P*/Z*/C*` non-punct heuristic in `select_e39_token_indices`), `E31_SITES` (`decoder_visual_mean`, `attention_from_last_caption`, `attention_from_caption_mean`), 12 `SCREEN`-only 32-image chunks (`1,440` views/condition).
  - Freezes `build_e23_pair_plan`: deterministic label/metadata-only (`G9Q6-E23-pair-v1`) disjoint opposite-label `SCREEN` pairs per category (`6a20677eee04fd08 / plant.n.02 = None` preserved; zero model scores accessed), deduplicated directed swapped-image pairs chunked at 32 pairs, plus 8-row `authentic_parity_sample`.
  - Freezes `PHASE3_GPU_DECISION_RANGES` for `E39`, `E31`, and `E23`.
- **Authoritative Stage B1 `phase3_gpu_plan` reference:** `phase3/plans/20261120T060305Z-11b534d878f84475a50b561efbd06650/_COMPLETE.json` (`sha256: 3603f36631ec8165445613e08caf2a3b74bd7626f84f79fdde59fc34f0088b1c`), pinned as `CERTIFIED_STAGE_B1_GPU_PLAN`.

---

## Stage B2: finalized L4 GPU parallel extraction workers (`E39+E31`, `E23`; `E35` dropped) — 20 November 2026

Planning freeze `phase3-gpu-stageB2.v1`. Based on Stage A3 priorities, **`E35` (`G7`) is dropped** (`e35_excluded = True`), leaving **2 parallel L4 GPU extraction workers** that branch from `PHASE3_B2_BASE_SHA` on `phase3` with strictly disjoint file ownership.

### B2.1 Shared Stage B2 L4 GPU contract rules (both workers)

- **L4 GPU binding & producer rule:** Load `plan = load_phase3_gpu_plan(resolved_root, protocol, plan_ref or plain(CERTIFIED_STAGE_B1_GPU_PLAN), bind=False)` so GPU workers do **not** run Stage 3 CPU `requirements-stage2-cpu.txt` package checks via `bind_phase1` or `src.phase2.interfaces.current_producer`. Obtain producer metadata exclusively from `from src.stage2.operations import current_producer as stage2_current_producer` (`scope="persistent-drive"` in Colab notebooks).
- **Stage 2 model plan & readiness verification:** Resolve `model_spec = plan["models"][model]`, load `model_plan` via `src.stage2.plans.load_job_plan`, verify against `configs/models.json` (`checkpoint_id`, `revision`) and Stage 2 `readiness.json` (`model_fingerprint`, `execution_identity`, `dimensions`), and after instantiating `adapter` via `src.models.registry.create_adapter`, enforce `src.stage2.readiness.assert_runtime(adapter, model_plan)`, `adapter.config["precision"] == "bfloat16"`, `adapter.config["attention_backend"] == "eager"`, `model_fingerprint`, `execution_fingerprint`, and `site_specs` (matching `src/phase2/extract_e07.py`).
- **Immutability of Phase 1 / Phase 2 extraction code:** **NEVER** modify `src/models/hf.py`, `src/models/spans.py`, or `src/stage2/evidence.py`, because `HFAdapter.describe_execution()` hashes `hf.py` and `spans.py` into `execution_fingerprint` and `bridge_hash()` hashes `src/stage2/evidence.py`.
- **Split & token hygiene:** Enforce `require_open_split("SCREEN")` before any IO; confirm `plan["confirm_excluded"] is True` and `plan["e35_excluded"] is True`. Keep `import numpy as np` lazy inside functions (or guarded with `try/except ImportError`) so stdlib-only tests and CLI `--help`/blocked-exit checks run without `numpy`/`torch`. Redact `HF_TOKEN` (`hf_[A-Za-z0-9]+`) from all stdout/stderr/exception messages.
- **Colab notebooks:** 4-cell L4 GPU pattern matching `scripts/phase2/extract_e07.ipynb`: Python `3.11`/`3.12`, `requirements-l4.txt`, explicit `torch.cuda.is_bf16_supported()` + `'L4' in torch.cuda.get_device_name(0)` check, visible Cell 3 `MODEL = 'qwen'` (`'qwen'` or `'gemma'`), `PLAN_REF` pre-populated with `CERTIFIED_STAGE_B1_GPU_PLAN`, optional `RESUME_REFS = None`, `HF_TOKEN` retrieval for `'gemma'`, token redaction, and streaming JSON progress.

### B2.2 Frozen worker specifications & disjoint file ownership

#### Worker 1 — `extract_e39_e31` (`src/phase3/extract_e39_e31.py`, `scripts/phase3/extract_e39_e31.ipynb`, `tests/test_phase3_extract_e39_e31.py`)
- **Scope:** Iterates over the 12 `SCREEN`-only 32-image chunks (`SCREEN_0000`..`SCREEN_0011`, `1,440` views per condition) in `plan["e39_e31_plan"]["chunks"]`, extracting both `image_caption` and `caption_only` in one chunked pass.
- **Exact hook & sub-caption alignment recipe (no edits to `hf.py`/`spans.py`):**
  - For each view `(image_id, language)` and `condition in ("image_caption", "caption_only")`:
    1. Verify image SHA-256 (for `image_caption`) and UTF-8 `caption_text_sha256`, construct `ModelInput`, and call `inputs, raw_evidence = adapter._prepare(model_input, condition=condition, purpose="preliminary_features")`.
    2. Recover exact per-token Unicode substrings `caption_token_texts` of length `L == len(raw_evidence["caption_positions"])` (so multi-byte Indic UTF-8 characters such as `।` U+0964 are never split into `\ufffd`): use `raw_evidence["caption_token_texts"]` directly if present (e.g., unit-test fake adapter), otherwise tokenize `alignment_text = raw_evidence["native_serialization"] if adapter.config["adapter"] == "qwen" else raw_evidence["decoded_processor_sequence"]` with `adapter.processor.tokenizer(..., add_special_tokens=False, return_offsets_mapping=True, return_special_tokens_mask=True)` and slice `[alignment_text[a:b] for (a, b) in [aligned["offset_mapping"][idx] for idx in src_caption_pos]]` via `src.models.spans.caption_positions(...)`. Pass `caption_token_texts` to `select_e39_token_indices(caption_token_texts)`.
    3. Copy `raw_evidence` minus `native_serialization`/`decoded_processor_sequence` (recording `native_serialization_sha256`), and validate via `src.stage2.evidence.validate_token_evidence(evidence, condition, model_input.row_key, adapter.config["max_input_tokens"])`.
    4. Attach read-only forward hooks on `[adapter.blocks[d - 1] for d in depths]` (`qwen`: `[9, 18, 27, 36]`; `gemma`: `[9, 17, 26, 34]`) around one single `with adapter.torch.inference_mode(): out = adapter.model(**inputs, use_cache=False, output_attentions=(condition == "image_caption"), return_dict=True)` call (unwrapping hidden tensors identically to `HFAdapter._tensor(output)` and validating shape `(1, token_count, dimension)`). Remove hooks in `finally`.
    5. Extract all **8 `E39_SITES`** (`first_caption`, `middle_caption`, `penultimate_caption`, `last_non_punct_caption`, `first_half_mean`, `second_half_mean`, `last_caption`, `caption_mean`) as `<f4` vectors of shape `(dimension,)` at every `d in depths` for both conditions (`h[0, caption_pos][idx].float()` for single-token sites; `h[0, caption_pos][s0:s1].mean(0).float()` for span-mean sites).
    6. When `condition == "image_caption"`, on the **same forward pass** at every `d in depths`, also extract the **3 `E31_SITES`**:
       - `decoder_visual_mean`: `h[0, image_pos].mean(0).float()` as `<f4` shape `(dimension,)`.
       - `attention_from_last_caption` and `attention_from_caption_mean`: extract layer `att = out.attentions[d - 1][0].detach().float().cpu().numpy()`, validate with `src.models.spans.validate_attention(att, caption_pos, image_pos)`, form head-averaged row weights `w_last = att[:, caption_pos[-1], :].mean(axis=0)` and `w_mean = att[:, caption_pos, :].mean(axis=(0, 1))` in float64, sum over `[image_pos, caption_pos, other_pos]` checking `abs(total - 1.0) <= 0.02`, normalize by `total` in float64, cast to `<f4` shape `(3,)`, and verify `abs(float(vec3.sum()) - 1.0) <= 1e-4`.
- **Determinism & artifacts:**
  - Run first/last row repeat determinism check (`repeat_indices = sorted({0, n_views - 1})`) on both conditions within `(atol, rtol)` (attention vectors checked within `max(atol, 1e-5)`).
  - Publish each chunk under `phase3/features/e39_e31/<model>/<batch_run_id>/chunk_<chunk_index:04d>/_COMPLETE.json` (`KIND_E39_E31_CHUNK`, `SCHEMA_E39_E31_FEATURES`) containing all **76 arrays** (`f"{cond}__d{d}__{site}"` for E39 `4×2×8=64` arrays of shape `(n_views, dim)`; `f"image_caption__d{d}__{site}"` for E31 `4×3=12` arrays), `rows.jsonl` (including per-condition `e39_token_selection` metadata and `last_non_punct_fallback_used`), `token_evidence_image_caption.jsonl`, `token_evidence_caption_only.jsonl`, `audits.json`.
  - Publish final release index under `phase3/features/e39_e31/<model>/<batch_run_id>/_COMPLETE.json` (`KIND_E39_E31_RELEASE`, `SCHEMA_E39_E31_FEATURES`).
  - Supports `--resume-refs` (`{chunk_index: ref}`) with full artifact + array checksum/shape/finiteness verification (`KIND_E39_E31_CHUNK`).

#### Worker 2 — `extract_e23` (`src/phase3/extract_e23.py`, `scripts/phase3/extract_e23.ipynb`, `tests/test_phase3_extract_e23.py`)
- **Scope:** Extracts `SCREEN`-only swapped-image midpoint `image_caption` features for all deduplicated directed pairs (`shown_image_id != caption_owner_image_id`) in `plan["e23_plan"]["chunks"]`, plus the 8 authentic anchor rows in `plan["e23_plan"]["authentic_parity_sample"]`.
- **Exact extraction recipe:**
  - Uses `src.stage2.evidence.extract_with_evidence(adapter, request)` directly (same single forward pass as `src/phase2/extract_e07.py`), requesting `FeatureSite("decoder", midpoint_depth, "last_caption")` and `FeatureSite("decoder", midpoint_depth, "caption_mean")` under `condition="image_caption"`, `purpose="preliminary_features"`.
  - For each swapped row in each chunk (`chunk_size_pairs <= 32`, up to `128` views per chunk), verifies `shown_image_path` SHA-256, `caption_text_sha256`, constructs `ModelInput(image_id=row["shown_image_id"], image_path=row["shown_image_path"], image_sha256=row["shown_image_sha256"], language=row["language"], caption_id=row["caption_id"], caption_text=row["caption_text"], split="SCREEN")`, runs repeat determinism check on `repeat_indices = sorted({0, n_views - 1})`, and publishes chunk `phase3/features/e23/<model>/<batch_run_id>/chunk_<chunk_index:04d>/_COMPLETE.json` (`KIND_E23_CHUNK`, `SCHEMA_E23_FEATURES`) with `last_caption.npy`, `caption_mean.npy`, `rows.jsonl`, `token_evidence.jsonl`, `audits.json`.
  - Extracts `plan["e23_plan"]["authentic_parity_sample"]` (8 rows: first/last `SCREEN` image ID × 4 languages) and writes `authentic_parity_last_caption.npy`, `authentic_parity_caption_mean.npy`, and `authentic_parity_rows.jsonl` (with repeat check on `{0, n_parity - 1}`) inside the final release artifact `phase3/features/e23/<model>/<batch_run_id>/_COMPLETE.json` (`KIND_E23_RELEASE`, `SCHEMA_E23_FEATURES`).
  - Supports `--resume-refs` (`{chunk_index: ref}`) with full chunk + array verification (`KIND_E23_CHUNK`).

| Chat | Branch / base | Owned files (exclusive) | Est. Colab L4 runtime |
|---|---|---|---|
| **Chat 1: `extract_e39_e31`** | Branch from `PHASE3_B2_BASE_SHA` | `src/phase3/extract_e39_e31.py`, `scripts/phase3/extract_e39_e31.ipynb`, `tests/test_phase3_extract_e39_e31.py` | ~8–15 min / model |
| **Chat 2: `extract_e23`** | Branch from `PHASE3_B2_BASE_SHA` | `src/phase3/extract_e23.py`, `scripts/phase3/extract_e23.ipynb`, `tests/test_phase3_extract_e23.py` | ~8–15 min / model |

---

## Stage B3: finalized CPU scoring & analysis workers (`E39+E31`, `E23`; `E35` dropped) — 20 November 2026

Planning freeze `phase3-gpu-stageB3.v1`. **`E35` (`G7`) is dropped** (`e35_excluded = True`), leaving **2 parallel CPU scoring & analysis workers** that branch from `PHASE3_B3_BASE_SHA` on `phase3` with strictly disjoint file ownership.

### B3.1 Authoritative Stage B2 GPU releases (`CERTIFIED_STAGE_B2_RELEASES`)

- `e39_e31/qwen`: `phase3/features/e39_e31/qwen/20261120T074829Z-d93cc9472d3c4351a9d3716d4134fe0b_release/_COMPLETE.json` (`sha256: ac78f75a3eac730c769093c3418e6c518fd198d4d972bcbd7124af871b1ad545`)
- `e39_e31/gemma`: `phase3/features/e39_e31/gemma/20261120T081027Z-1f61264d896f40d0905ebd1c2f768b93_release/_COMPLETE.json` (`sha256: d35300cdcf761aa803713182510aff3728644a7f12edf3b4278c7ee332bd9bc9`)
- `e23/qwen`: `phase3/features/e23/qwen/20261120T074434Z-26e5715a45cf438b9d3685c5468f2171_release/_COMPLETE.json` (`sha256: 6897146dd0be6f90df2d3ab02314efc4af01fb016a1ff273f4cebc3d6fa82bfe`)
- `e23/gemma`: `phase3/features/e23/gemma/20261120T074434Z-08939d4b431e4a89b8a5f552112e4bd9_release/_COMPLETE.json` (`sha256: 2c1a81fbaa3ddd78374eb8593b234f61b3ad60e51b78df24f367bf16f1b0ef99`)

### B3.2 Shared Stage B3 CPU contract rules (both workers)

- **Entry binding:** Authenticate `gpu_plan = load_phase3_gpu_plan(resolved_root, protocol, plan_ref or plain(CERTIFIED_STAGE_B1_GPU_PLAN), bind=True)`, verifying `gpu_plan["confirm_excluded"] is True` and `gpu_plan["e35_excluded"] is True`. Reuse `gpu_plan.binding` (`Phase1Binding`), frozen `(2000, 360)` bootstrap (`load_bootstrap(gpu_plan.binding.stage4_plan)`), `src.stage4.metrics`, and `src.stage3.engine.transform` (`current_producer` from `src.phase3.interfaces` with `requirements-stage2-cpu.txt` on CPU Colab).
- **Protocol keys & closed splits:** Always use `protocol["category_order"]` (25 ordered categories), `protocol["primary_categories"]` (14 categories), and `int(protocol["minimum_positive_and_negative"]["SCREEN"])` (`20`). Preserve unknown cell `6a20677eee04fd08 / plant.n.02 = None` via `paired_image_alignment` / known-mask logic. `CONFIRM` remains closed; Phase 1 & Phase 2 directories remain strictly read-only.
- **Colab notebooks:** 4-cell CPU pattern matching `scripts/phase3/run_e40.ipynb` (`CODE_REF = 'phase3'`, `PHASE1_ROOT = Path('/content/drive/MyDrive/phase1')`, single `MODEL` selector `'qwen'` or `'gemma'` in Cell 3, `PLAN_REF` pre-populated with `CERTIFIED_STAGE_B1_GPU_PLAN`, `RELEASE_REF = None` defaulting cleanly to `CERTIFIED_STAGE_B2_RELEASES[...][MODEL]`, `requirements-stage2-cpu.txt`, single BLAS/OpenMP thread, streaming JSON progress).

### B3.3 Frozen worker specifications & disjoint file ownership

#### Worker 1 — `run_e39_e31` (`src/phase3/run_e39_e31.py`, `scripts/phase3/run_e39_e31.ipynb`, `tests/test_phase3_e39_e31.py`)
- **Authentication & reassembly:** Authenticate `verify_e39_e31_release(root, protocol, release_ref, expected_plan_identity=gpu_plan["plan_identity"], expected_model=model)` from `src.phase3.extract_e39_e31`. Reassemble the 12 chunks into `(360, dim)` `SCREEN` feature matrices (and `(360, 3)` attention matrices) per `(condition, depth, site, language)` in `gpu_plan.binding.stage4_plan["screen_ids"]` order.
- **Stage 2 draw-0 parity gate (`<= 1e-4`):** Compare reassembled `last_caption` and `caption_mean` `SCREEN` features against verified Stage 2 `SCREEN` features (`src.stage3.data._read_verified_group`) across all `4 depths × 2 conditions × 4 languages`, asserting `max_abs_diff <= 1e-4`, plus in-memory `en->en` matched logit self-checks (`<= 1e-4` against Stage 4 `SCREEN` logits).
- **`E39` sub-caption scoring & bootstrap analysis:**
  - Score all **8 `E39_SITES`** across `4 depths × 2 conditions × 16 routes (s -> t)` through **both** frozen Stage 3 source head types (`head_pool = "last_caption"` and `head_pool = "caption_mean"`) via `src.stage3.engine.transform`.
  - Evaluate on the frozen `(2000, 360)` bootstrap (`AUROC`, `AP`, `Brier`, `NLL`, primary 14-category & all-category macros, 12 off-diagonal route mean & 4 diagonal route mean):
    - Paired gain vs `last_caption` (`site - last_caption` for AUROC/AP; `last_caption - site` for Brier/NLL),
    - Paired recovery fraction `(site - last_caption) / (caption_mean - last_caption)` under fixed `last_caption` head, fixed `caption_mean` head, and matched-type head,
    - Paired `image_caption − caption_only` sub-caption profile difference on identical bootstrap draws,
    - Token-selection audit (`token_count` distribution, fraction where `last_non_punct_caption != last_caption`, `last_non_punct_fallback_used` count),
    - Decision summary against `PHASE3_GPU_DECISION_RANGES["E39"]` (`terminal_token_recovery_fraction_min = 0.50`, `auroc_gain_min = 0.015`, `negligible_ci_within = (-0.005, 0.005)`).
- **`E31` decoder visual-token & attention-mass analysis:**
  - **Cross-language visual-token invariance:** Across the 360 `SCREEN` images at each depth `d ∈ depths`, measure cosine similarity and `max_abs_diff` of `decoder_visual_mean` between `en` and `hi, bn, te` on the same image.
  - **Semantic probe on `decoder_visual_mean` (`encoder -> projector -> decoder:d1..d4`):** Deterministic 5-fold cross-validated L2 logistic probe (`fold = image_idx % 5` on `screen_ids`, within-fold FIT standardization + `C = 1.0` via `src.stage3.engine` producing out-of-fold `(360, 25)` logits) on `decoder_visual_mean` at each `d ∈ depths` (`en` and per language) AND on Stage 2 `SCREEN` `encoder:None:visual_mean` and `projector:None:visual_mean` under the exact same 5-fold CV protocol (also reporting Stage 4 `FIT`-trained `encoder`/`projector` `SCREEN` metrics as reference), evaluated on `(2000, 360)` bootstrap draws.
  - **Attention mass summary & gap correlation:** Summarize `[visual_mass, caption_mass, system_mass]` for `attention_from_last_caption` and `attention_from_caption_mean` (plus paired `caption_mean − last_caption` visual mass shift) across depths and languages on the `(2000, 360)` bootstrap, and compute Pearson `r` and Spearman `rho` between visual attention mass (and visual mass shift) vs `G_last`, `G_mean`, and `G1` pooling gap reduction across routes/depths, evaluating `PHASE3_GPU_DECISION_RANGES["E31"]` (`decoder_visual_auroc_min = 0.90`, `attention_gap_corr_min = 0.30`, `attention_mass_sum_tol = 1e-4`).
- **Output:** `phase3/results/e39_e31/<model>/<run_id>/_COMPLETE.json` (`KIND_ANALYSIS`, `SCHEMA_ANALYSIS`).

#### Worker 2 — `run_e23` (`src/phase3/run_e23.py`, `scripts/phase3/run_e23.ipynb`, `tests/test_phase3_e23.py`)
- **Authentication & parity gate:** Authenticate `verify_e23_release(root, protocol, release_ref, expected_plan_identity=gpu_plan["plan_identity"], expected_model=model)` from `src.phase3.extract_e23`. Compare the 8 `authentic_parity_{last_caption,caption_mean}.npy` vectors against Stage 2 midpoint `image_caption` `SCREEN` features (`read_verified_midpoint_features`), asserting `max_abs_diff <= 1e-4`, plus in-memory `en->en` matched logit self-check (`atol=0, rtol=0`) against Stage 4 `SCREEN` logits.
- **Frozen-head scoring & authentic anchor lookup:** Score all swapped views from `phase3_e23_feature_chunk` across `t ∈ LANGUAGES` and `pool ∈ ("last_caption", "caption_mean")` through the 4 frozen Stage 3 midpoint `image_caption` source heads `s ∈ LANGUAGES` (`src.stage3.engine.transform`), publish `phase3/predictions/e23/<model>/<run_id>/_COMPLETE.json` (`KIND_PREDICTION`, `SCHEMA_PREDICTION`), and load Stage 4 midpoint `image_caption` `SCREEN` authentic anchor probabilities `P_auth`.
- **Paired opposite-label swap bootstrap analysis (`(2000, 360)` draws):**
  - For each category `c` with `K_c = n_pairs` disjoint pairs `(pos_id, neg_id)` in `gpu_plan["e23_plan"]["per_category"][c]["pairs"]`, route `s -> t` (`16` routes), and `pool ∈ ("last_caption", "caption_mean")`:
    - `delta_auth = P_auth(I_pos, C_pos) - P_auth(I_neg, C_neg)`
    - `shift_neg_caption_to_pos_image = P_swapped(shown=I_pos, owner=I_neg) - P_auth(I_neg, C_neg)`
    - `shift_pos_caption_to_neg_image = P_auth(I_pos, C_pos) - P_swapped(shown=I_neg, owner=I_pos)` (plus raw `signed_drop_on_neg_image = -shift_pos_caption_to_neg_image`)
    - `signed_shift_toward_shown_image = 0.5 * (shift_neg_caption_to_pos_image + shift_pos_caption_to_neg_image)`
    - `visual_grounding_fraction = mean_pairs(signed_shift_toward_shown_image) / mean_pairs(delta_auth)`, `caption_dominance_fraction = 1.0 - visual_grounding_fraction`
    - Pair bootstrap weight in draw `b` from `(2000, 360)` `counts = bootstrap_counts(draws, 360)`: `w_{b,k} = 0.5 * (counts[b, idx(pos_id)] + counts[b, idx(neg_id)])`.
  - Aggregate over supported primary categories (`K_c >= 20`, `support_status == "ok"`) and all categories, 12 off-diagonal routes and 4 diagonal routes, compute paired `caption_mean − last_caption` differences on identical bootstrap draws, evaluate `PHASE3_GPU_DECISION_RANGES["E23"]`, and publish `phase3/results/e23/<model>/<run_id>/_COMPLETE.json` (`KIND_ANALYSIS`, `SCHEMA_ANALYSIS`).

| Chat | Branch / base | Owned files (exclusive) | Est. Colab CPU runtime |
|---|---|---|---|
| **Chat 1: `run_e39_e31`** | Branch from `PHASE3_B3_BASE_SHA` | `src/phase3/run_e39_e31.py`, `scripts/phase3/run_e39_e31.ipynb`, `tests/test_phase3_e39_e31.py` | ~3–5 min / model |
| **Chat 2: `run_e23`** | Branch from `PHASE3_B3_BASE_SHA` | `src/phase3/run_e23.py`, `scripts/phase3/run_e23.ipynb`, `tests/test_phase3_e23.py` | ~2–4 min / model |

## Stage B4 — Finalized gate decision, 21 November 2026

**Disposition: skipped for Qwen and Gemma.** The optional extension requires both a consequential B3 effect and a specific unresolved conclusion that needs an independently `FIT`-trained, site-matched probe. The B3 outputs meet the first condition for span pooling. The current preliminary conclusions are supported with the frozen heads and the separate decoder visual-accessibility diagnostic, so the second condition is unmet. Stage B4 launches no GPU jobs, probe fits or new evaluations. Joint synthesis should record the skip decision without expecting a B4 artifact.

### B4.1 Evidence behind the gate

The four supplied B3 completion summaries report passed status, passed parity checks, `confirm_excluded=true` and `e35_excluded=true`. Both E39+E31 summaries report zero maximum feature and logit parity differences. E23 reports zero maximum feature difference and maximum logit differences of approximately 1.24e-14 for Qwen and 7.99e-15 for Gemma. These are run-reported checks. Mounted release and payload readback belongs to joint synthesis.

| Midpoint B3 result | Qwen, depth 18 | Gemma, depth 17 |
|---|---:|---:|
| E39 combined-input second-half mean gain over last-caption, same frozen last-caption head, primary macro AUROC over 12 transfer routes | +0.0567 [0.0508, 0.0625] | +0.0395 [0.0345, 0.0443] |
| Fraction of the full caption-mean gain recovered by that half-span | 0.650 | 0.689 |
| E39 last non-punctuation token gain under the same head | −0.0203 [−0.0257, −0.0151] | −0.0138 [−0.0175, −0.0098] |
| E31 four-language mean midpoint decoder visual-token AUROC, SCREEN five-fold out-of-fold | 0.9184 | 0.9190 |
| E23 caption-mean minus last-caption signed score shift toward shown image, all 16 routes | +0.1190 [0.1144, 0.1234] | +0.0847 [0.0806, 0.0889] |

- **E39.** The second-half mean clears the existing 0.015 gain and 0.50 recovery thresholds with a positive gain interval in both checkpoints. Neither terminal-token alternative clears the positive-gain gate. The half-span effect also occurs in caption-only inputs. The main result is that span pooling improves transferred scores under unchanged readouts. The `matched_head` summary for novel sites uses the existing Phase 1 head family selected by site type. It supplies no independently fitted half-span head.
- **E31.** Both midpoint visual-probe values clear the existing 0.90 accessibility threshold. Report these as out-of-fold SCREEN estimates alongside the same-protocol visual references. The attention association screen passed in both runs, with different strongest metric/slice combinations. Those correlations can motivate a later hypothesis about routing. They do not identify a causal mechanism or establish the benefit of attending to particular tokens.
- **E23.** The released decision is `visual_grounding_consequential` for Qwen and `partial_visual_sensitivity` for Gemma. The reported score shifts support a scoped image-sensitivity result under the authentic/crossed input design. They do not require a newly fit position-specific head. Keep model-specific decisions and signed shifts separate from the visual-grounding fraction, whose pooling difference is unresolved in the all-route summaries.

### B4.2 Conditional scope if a later claim requires reopening

Reopen by explicit protocol amendment only if the focused study requires a paired comparison of independently trained site-matched and existing frozen systems and the resulting contrast would change the claim. Name that comparison and freeze one site, one input condition and one scheduled depth role before new extraction. The common descriptive candidate for an E39 study is the combined-input midpoint second-half mean. A decoder visual-token extension is a separate candidate if independent `FIT`-trained estimation is needed. Do not sweep all eight sites or choose another site from SCREEN results during the extension.

If reopened, authenticate the original checkpoint, input serialization, token spans and site identities. Use the frozen image-group `FIT` split for feature statistics and training and source-only `DEV-S` for selection. Extract only the declared `FIT` and `DEV-S` features. Reuse compatible B2 `SCREEN` features and Phase 1 reference heads. Match fitting capacity, supports and cells across the old and new arms. Preserve source/target ownership, the unknown mask and the fixed bootstrap. Include parity, convergence and appropriate shuffled-target controls for the new fits. Existing SCREEN evidence is exploratory, including the choice of candidate site. Keep `CONFIRM` closed. Persist only verified new feature releases, selected head artifacts and analysis outputs needed for reuse. Use separate versioned Phase 3 outputs and the existing single-`MODEL` pattern if both checkpoints are later authorized.

### B4.3 Handoff to joint synthesis

Use the exact B3 analysis references below, relative to `PHASE1_ROOT`. Check completion kinds, hashes, model and accepted B1/B2 identity, parity status, and closed-split flags. Authenticate the E23 predictions via the analysis lineage. B4 requires no additional completion reference. The finalized B1–B4 sections supersede the earlier E35 entries in the Track B overview.

| B3 unit | Completion marker | SHA-256 |
|---|---|---|
| E39+E31 Qwen | `phase3/results/e39_e31/qwen/20261120T185426Z-93905408d9e640788e4b67e7b111dcf8/_COMPLETE.json` | `55eb8eaf0cdf9308bbd9ba099107b1517b499232cd93c1b515e38f07bca0cd09` |
| E39+E31 Gemma | `phase3/results/e39_e31/gemma/20261120T183043Z-f1cb5e73dd894dbeba70a63c7f433db9/_COMPLETE.json` | `58735b5c413d602b202c7d93ab1f01bb3ee360c73ecdf4fc4dd09a60cf191065` |
| E23 Qwen | `phase3/results/e23/qwen/20261120T172641Z-2b15cfced66242b2b134f39e950f0191/_COMPLETE.json` | `a923172f405ec31298644142e2d7a1f323e37d585aa2bdb1dc54b2d3795cc0f5` |
| E23 Gemma | `phase3/results/e23/gemma/20261120T172641Z-936693b7a49347a1bc7f37638a571d63/_COMPLETE.json` | `c8a0ac4682d0b6c22aafd3da3d965a1dfb22959e41bdd3b9f852bb495596d2d9` |

## Phase 3 results review — 21 November 2026

This review uses the supplied Stage A3 decision register and the four B3 completion summaries recorded above. Both tracks used the frozen image-level `SCREEN` split, known-cell masks and established image bootstrap. `CONFIRM` stayed closed. All scheduled experimental runs have reported completion. B4 was skipped and E35 was excluded. The review does not establish the separate mounted joint-release readback.

### What the experiments establish

| Experiment | Main result | Disposition |
|---|---|---|
| **E40 — Cross-depth and caption-only pooling** | At the combined midpoint, mean features improved transferred primary-macro AUROC by +0.0919 [0.0853, 0.0985] in Qwen and +0.0512 [0.0457, 0.0567] in Gemma with the last-caption head fixed. With the mean head fixed, the corresponding gains were +0.0054 and +0.0059, with intervals spanning zero. The head-by-pooling interaction was positive at all four depths in both models, including caption-only. | **Retain.** The measured pooling benefit depends on the head and is not confined to a single depth or the presence of an image. |
| **E39 — Caption-token positions** | Under the frozen last-caption head, the combined-input second-half mean recovered about 65% and 69% of the full-mean AUROC gain in Qwen and Gemma. Both gains clear the existing decision thresholds. The last non-punctuation and penultimate tokens underperformed the last token at the tested midpoint. Caption-only also showed a consequential half-span effect. | **Retain span pooling. Park the simple terminal-token substitution account within the tested scope.** |
| **E31 — Decoder visual states and attention** | Four-language mean visual-token AUROC at midpoint was 0.9184 and 0.9190 under the common five-fold out-of-fold SCREEN procedure. The attention-association screen passed in both checkpoints. Their strongest reported associations use different metrics and slices. | **Retain visual accessibility as supporting evidence.** Treat attention associations as exploratory and leave causal routing unresolved. |
| **E23 — Frozen-head image sensitivity** | Holding the caption fixed, the signed score shift toward the shown image increased under caption-mean pooling for both checkpoints. The pooling contrast was +0.1190 [0.1144, 0.1234] for Qwen and +0.0847 [0.0806, 0.0889] for Gemma over all 16 routes. The prespecified outcome was consequential for Qwen and partial for Gemma. | **Retain as a bounded input-sensitivity result.** Contrasts use crossed image–caption inputs and may reflect their distribution shift. The all-route change in normalized grounding fraction remains unresolved. |
| **E41 — Probability calibration and covariance variants** | On midpoint caption-mean transfer, diagonal FIT normalization plus source DEV-C calibration improved NLL relative to the target DEV-C comparator by 0.0738 [0.0682, 0.0791] for Qwen and 0.0338 [0.0299, 0.0375] for Gemma. AUROC moved by only +0.0005 and +0.0003 from raw. PCA-CORAL reduced midpoint caption-mean AUROC by 0.0266 and 0.0109. | **Retain probability quality as a distinct direction.** The successful arm uses target-context FIT inputs and source DEV-C labels, with no target labels for adaptation. Park computationally heavier covariance correction as the default for this setting. |
| **E44 — Selective risk** | Neither checkpoint had an arm that met the prespecified decision gate at nominal 75% coverage. For example, caption-mean plus mean/scale normalization reached actual coverage of 73.9% and 74.3% with retained risk of 6.6% and 5.7%. Coverage, base risk and class retention vary across arms. | **Revise or park as a primary claim.** Retain the risk-coverage profiles as supporting diagnostics and require matched operating conditions for a stronger claim. |
| **E12 — Paired-image maps** | In the fixed PCA-64 basis, ridge improved transferred AUROC relative to the centered identity by +0.0155 [0.0129, 0.0183] and +0.0084 [0.0066, 0.0101]. Ridge exceeded Procrustes by +0.0256 and +0.0582. Procrustes improved correspondence MSE over identity while worsening probe transfer. | **Retain as a secondary constraint comparison.** Recovery refers to the reduced-basis gap, and the method uses paired-image FIT correspondence. Results leave the underlying geometric explanation open. |

### What to carry into post-preliminary work

- **Primary G9–Q6 result.** Category information is accessible within a caption context, while unchanged readout portability depends strongly on how caption states are pooled and on which head is applied. Span gains under a frozen head and their caption-only replication make a vision-specific cause insufficient for the observed pooling effect. Visual-token decoding and crossed-image sensitivity establish complementary evidence for visual information without identifying the downstream mechanism.
- **Distinct reliability result.** Target-input normalization with source-side calibration improves proper losses with little change in ranking under the strongest tested midpoint settings. Treat this separately from selective-risk improvement and paired-image map recovery, which answer different questions under different supervision.
- **Claims to leave open.** Pure language effects, causal routing, and generalization beyond the two checkpoints and released caption contexts remain unresolved. E35 supplies no behavioral evidence. B4 was unnecessary for the frozen-readout claim, so no conclusion about independently trained half-span probes is available.

Formal release publication for Parts A/B can use the accepted A3 summary and authenticated B3 outputs. Part 3 below is the last preliminary experiment. The focused post-preliminary protocol will use its readback and decision together with the prior results.

## Part 3 — E46 caption-view decision turnover

[E46](prelim.md#e46-does-stable-average-transfer-conceal-changes-in-individual-category-decisions-across-caption-views) asks whether relatively stable aggregate transfer in E07 conceals changes in which image-category decisions the frozen readouts get right. This is an exploratory `SCREEN` analysis with `CONFIRM` closed. It reuses the same frozen image labels, known mask and checkpoint configurations. Its outcome can refine the scope of the asymmetric pooling portability lead and decide whether caption-view robustness merits follow-up.

| Stage | Work and handoff | Runtime and parallelism |
|---|---|---|
| **C1. Verify inputs and freeze the design** | Bind the two E07 reports and their prediction references, reproduce the shared changed-caption cohorts from metadata and publish one plan. | CPU, one shared run. |
| **C2. Measure paired turnover** | Read each model's changed-view and draw-0 logits, verify the joins and compute the paired estimates. Publish one analysis per model. | CPU, same entry point with `MODEL=qwen` or `MODEL=gemma`. Run both in parallel after C1. |
| **C3. Validate and decide** | Independently read back the two explicitly referenced analyses and publish one synthesis with estimates, scope and decisions. | CPU, one shared run after both C2 jobs. |

### C1. Verify inputs and freeze the design

- Use the [Phase 2 §4.7 authoritative E07 analyses](phase2.md#47-stage-3--stage-4-certified-completion-ledger--20-november-2026), Qwen marker SHA-256 `f8bda6f082862a07a15b42d497d605894ab4ceed7403dfdb257d9ff013f3ee09` and Gemma `4603c8d8120d816ce14a7c299e561248a1f63fa670ac6c776e7a6034f09bdd95`. Follow each analysis's `prediction_block_refs` and each changed-view block's `draw0_block_ref`. Bind the common E07 audit, Stage 4 SCREEN order and bootstrap matrix, and frozen dataset labels by reference. Check `passed_restricted`, recorded draw-0 parity, exact model/revision and shared lineage. Parts A/B provide scientific context. Their joint release and numeric payloads are outside the E46 input set.
- Freeze `image_caption` at Qwen depth 18 and Gemma depth 17, and the two matched systems (`last_caption` head and features, `caption_mean` head and features). For each target pair and draw, select the exact intersection of images with changed original caption text in both contexts versus draw 0. Expected sizes for draws 1/2 are EN–HI 103/101, EN–TE 92/89 and HI–TE 105/97. Use the two frozen source heads outside each target pair, so Bengali can serve as a source. Bengali has no alternate target caption in E07.
- Freeze the seven primary category IDs that meet 20 known positives and 20 known negatives in every pair/draw: `body_part.n.01`, `building.n.01`, `clothing.n.01`, `furniture.n.01`, `person.n.01`, `plant.n.02`, and `sky.n.01`. Apply the existing unknown mask. Record exact memberships and support from metadata before looking at scores. If any membership or support differs, resolve the discrepancy against the cited inputs before running C2.
- Publish only the compact shared plan under `PHASE1_ROOT/phase3/plans/e46/`. Include the references, cohort IDs, category and route order, decision bounds and code identity. Initialize the model-specific results directories before parallel writers start. C2 authenticates the numeric payloads it consumes. C1 reads metadata only.

### C2. Measure paired turnover for each model

- Load the six relevant E07 changed-view blocks and their six draw-0 anchors (three target contexts × two poolings). Use the stored changed-row map for draw 1/2 and join by verified image and caption identity. Verify artifact checksums, row order, caption hash, category order, source system, estimability and split before using logits. The four scores for a comparison use the same source head within one pooling system. Check an identical-view control by routing unchanged views to their exact draw-0 scores and requiring zero turnover. Report any missing or unestimable required cells as incomplete rather than changing the panel.
- For target pair A/B and draw *k*, predict presence at probability ≥ 0.5 using the existing Stage 4 conversion. On the same known image-category cells compute **W**, the mean disagreement on A0↔Ak and B0↔Bk, and **B**, the mean disagreement on A0↔B0 and Ak↔Bk. The primary contrast is **B − W** for `caption_mean`, which is the system carried forward by the earlier pooling results. Report the complete `last_caption` reference and paired mean-minus-last differences in W, B and B − W. These are differences between two matched head-and-pooling systems.
- Average over eligible images within each stratum, then equally over the fixed seven categories, two source heads per pair, two draws and three target pairs. Report per-pair and per-draw estimates alongside each model's aggregate. For 95% intervals, apply the existing 2,000 Stage 4 bootstrap draws over all 360 `SCREEN` image IDs. Within each resample restrict weights to each prebound cohort and known mask, and recompute the same aggregate. Share draw indices across all views, heads, categories, systems and models. Record valid draws and undefined strata.
- Report absolute four-view error, class-stratified correct→wrong and wrong→correct rates for alternate captions per known cell in the class, and common-wrong rates on the within- and between-context edges. Include denominators. Use logit-ranking Kendall tau-b over the same images as a descriptive threshold-free diagnostic, with constant rankings marked undefined. Agreement and error need separate interpretation.
- Reuse verified numeric arrays in memory. Write one completed, hash-pinned result per model under `PHASE1_ROOT/phase3/results/e46/<model>/` with estimates, intervals, denominators and input lineage. If a required prediction is absent, report the exact missing reference. Prefer targeted CPU recovery from the authorized E07 features and the same frozen head, with draw-0 parity retained. If a feature is missing too, pause for a scoped recovery decision. The normal path requires no GPU, new cache of logits, probe fitting, or manual annotation.

#### C2.1 Notebook settings and input authentication

- Use one CPU notebook, `scripts/phase3/run_e46.ipynb`, backed by `src/phase3/run_e46.py`. Supply `MODEL` and the exact `E46_PLAN = {"path": ..., "sha256": ...}` printed by the successful C1 run. Pass the same plan to both models. Keep the default `PHASE1_ROOT` unless Drive is mounted elsewhere. Use the existing pinned CPU scientific environment and a fixed worker version. The local C1 checks do not substitute for its mounted completion reference.
- Verify the C1 marker, `body.json`, schema `phase3.e46_plan.v1`, body identity, and passed status. Check the declared cohort and system inventory, `SCREEN` role, closed-split flag and decision bounds before opening arrays. Select only this model's six prediction pairs. Authenticate the dataset's `targets.jsonl` and the Stage 4 `bootstrap.npy` using the bound manifests. Verify the original 360-image order, all cohort memberships and support, the known mask, the bootstrap file digest and raw-array digest, and the exact `(2000, 360)` integer draw matrix.
- Read each consumed payload once per run. Check float64 logits and boolean estimability arrays against source, image and category dimensions. Map Stage 4 source slots by frozen source group and row positions by image ID. Map E07 slots by explicit source and changed-view indices. Compare source selection and candidate references, and use the original E07 audit and canonical text identity for aliases. Check that E07 and Stage 4 agree on estimability after source alignment. Invalid or unestimable required cells block the complete model result. Never score the padding or silently change the panel.
- Assemble draws 1 and 2 in memory by copying the authenticated draw-0 rows and replacing only mapped changed rows. Require exact equality on all unchanged rows and zero threshold turnover there. Recheck that all four predictions contributing to each comparison have the fixed source head, correct caption identity and the same known target cell. Keep the full three eligible target pairs and both source heads outside each pair.

#### C2.2 Numerical contract

- Produce **84 required strata per system** from three target pairs × two draws × two source heads × seven categories. Preserve their identities and report counts of cohort images, known cells, known positives and known negatives. Use float64 Stage 4 sigmoid probabilities and `p >= 0.5` for decision metrics. Keep both edges of W and B separately in the stratum record. On each edge, disagreement compares the two decisions, common-wrong requires both decisions to be wrong, and absolute error averages the incorrect indicators across all four views. Within each truth class, average the two alternate-caption transition rates, using all known cells in that class as the denominator for both flip directions.
- Compute point estimates by equal-image averaging in each stratum and equal-stratum averaging within each declared summary. Include per-pair, per-draw and overall summaries for each system. Form W, B, B − W and mean-minus-last differences using the same per-image inputs or matched summary values. Include paired absolute-error and common-wrong differences alongside turnover so C3 can distinguish stable correct decisions from stable shared errors.
- Convert the shared image bootstrap draws to image multiplicities once. Restrict each weighted numerator and denominator to the fixed cohort and relevant known cells. Apply the same averaging rules inside every draw, then take linear 2.5th and 97.5th percentiles across valid replicates for the headline contrasts and paired error diagnostics. A draw with an undefined required stratum is undefined for that aggregate. Report valid/total draws. Mark an empty denominator undefined and preserve the frozen 20/20 observed support rule without applying it anew to resamples. Compute the four edge-wise Kendall tau-b diagnostics on the original paired images, with standard tie handling and no confidence intervals for these descriptive ranks.

#### C2.3 Publication, recovery and acceptance

- Publish `phase3_e46_analysis` with body schema `phase3.e46_analysis.v1` in a unique run directory under `phase3/results/e46/<model>/`. The body binds the C1 reference and identity, model fingerprint and midpoint, all consumed artifact references, worker/dependency identity, cohort/category/system inventory, bootstrap identity, checks, and the stratum and aggregate results. Include `confirm_excluded=true` and `e46_complete=false`. C3 consumes the two printed path/hash references and this compact evidence.
- Verify the just-published marker and payload before reporting success. Each model directory is independently owned. If resuming, reuse an explicitly supplied finished reference only after verifying the same C1 plan, model and worker identity. No intermediate checkpoint is needed for the CPU arithmetic. On a missing or corrupt input, report the exact reference and affected pool/context, without publishing a passed result. If targeted recovery yields a new upstream reference, issue a newly bound C1 plan before running either model for the joint comparison.
- Before production, check the implementation with a small deterministic fixture against direct image/edge counts and expanded bootstrap rows. Cover permuted anchor/source order, E07 aliases, threshold ties, unknown and unestimable cells, corrupt payloads and model isolation. Verify that the mean alternate-caption error change equals the difference of wrongward and rightward transition rates under the same denominator and weighting. C2 acceptance requires all 168 strata per model, verified readback and both explicit references. Production outcomes remain pending until the actual notebook runs pass.

### C3. Validate and decide

- Read back the C1 plan and both C2 results by explicit path and SHA-256 in a separate invocation. Check completeness, fixed support and system definitions, input identity, parity and the closed-split flag. Use the compact C2 results for synthesis and leave verified upstream logits in place.
- Use an operational turnover floor of **5 percentage points** (one changed decision in twenty) and an equivalence margin of **±3 percentage points** for B − W. These are exploratory decision bounds to lock before examining E46 outcomes. Judge each model separately on its primary `caption_mean` contrast.
  - **Prioritize caption-view robustness** if the lower 95% bound on W exceeds 5 points and the B − W interval is entirely within ±3 points or entirely below −3 points.
  - **Prioritize caption-context portability** if the lower 95% bound on B exceeds 5 points and the lower bound on B − W exceeds 3 points.
  - **Park for low turnover** if the upper bounds on W and B are both below 5 points. Other cases receive an inconclusive verdict. Mixed model verdicts remain model-specific.
- Interpret any drop in disagreement together with absolute and common-wrong error. Treat the caption contrast as descriptive because native caption views can vary simultaneously in wording and content, and every result applies to the restricted changed-caption cohort.
- Publish one compact decision register and readback under `PHASE1_ROOT/phase3/results/e46/synthesis/` and append the verified outcome to this plan after execution. A valid null, mixed or inconclusive result can close E46. Completion requires verified results for both models and a recorded scope decision. Post-preliminary planning starts after C3, with `CONFIRM` still closed until its own protocol is locked.

#### C3.1 Notebook settings and validation

- Run one shared CPU notebook, `scripts/phase3/synthesize_e46.ipynb`, backed by `src/phase3/synthesize_e46.py`. Use `PHASE1_ROOT` and the C1 reference below. Supply `C2_ANALYSES` with the exact printed `e46_analysis` path and SHA-256 for both `qwen` and `gemma`. The notebook uses both reports in the same run. The C1 reference was supplied by the user and will be authenticated on mounted Drive during C3.

  ```python
  E46_PLAN = {
      "path": "phase3/plans/e46/20261121T082437Z-90dc1948881640ba927d00b7f1850ad2/_COMPLETE.json",
      "sha256": "3847bf7c44208088d1280ee6c70a35ee9cfb2ad82660c69a7bee746529571ad9",
  }
  ```

- Verify the C1 marker, body digest and plan identity. For each C2 report authenticate its marker and body, passed `phase3_e46_analysis` kind, `phase3.e46_analysis.v1` schema and correct model namespace, fingerprint and midpoint. Require the same exact C1 reference, input dataset/protocol, fixed system and decision identities, bootstrap identity, and worker fingerprint across both models. Check the C2 input references against that model's C1 binding and confirm that the six pool/context controls passed with unchanged rows accounted for. Verify `SCREEN` and `confirm_excluded=true`. Two distinct model results are required.
- Check the exact 168 unique strata against the frozen panel and cohort grid, including source ownership, category, draw, target-pair order and matched support counts. Validate the compact overall, per-pair and per-draw summaries against their declared strata. Check finite point estimates, legal bounds and used-draw counts, and recompute point-estimate means and differences from the C2 tables. Keep the C2 intervals and their valid-draw counts. C3 performs no logit reads, fits or resampling. Missing, corrupt or incompatible results block synthesis and identify the affected reference.

#### C3.2 Decision register

- Apply the frozen rules above to overall `caption_mean` for each model separately, in proportion units using the C1 values `0.05` and `0.03`. Use verified two-sided 95% bounds, with equivalence requiring the entire gap interval within the closed margin. Apply strict inequalities where the rules say “exceeds” or “below.” If W, B or gap lacks a defined interval, record insufficient evidence for the decision. A defined interval that crosses a decision boundary can yield an inconclusive result.
- The register records W, B, B − W, support and intervals for both systems and the paired system differences. Use the per-pair and per-draw rows to show the strongest qualification. Show absolute error and common-wrong differences alongside any stability result, and retain defined rank diagnostics as descriptive evidence. Report agreement between model verdicts on their shared images. Preserve differing verdicts separately without pooling them or treating the models as independent data replications.
- State what E46 changes about the scope of the asymmetric pooling portability direction and whether caption-view robustness or caption-context sensitivity warrants follow-up. Keep the conclusion tied to the seven-category panel and three target pairs. The result is about frozen readout decisions and the two tested systems. The chosen lead is grounded in the prior pooling evidence.

#### C3.3 Output and completion

- Publish `phase3_e46_synthesis` with body schema `phase3.e46_synthesis.v1` and a human-readable `e46_review.md` under a unique `phase3/results/e46/synthesis/<run_id>/` directory. Bind the C1 and both C2 references, frozen decision settings, scoped verdicts and `confirm_excluded=true`. Run a fresh-process readback of the compact bundle and its three bound inputs. Print the verified synthesis path and SHA-256 and `e46_complete=true` only after readback passes. Reuse verified results by explicit reference.
- Fixture checks should cover each decision branch and boundary, mixed model conclusions, wrong lineage or duplicate models, incomplete strata, corrupted payloads and fresh-process readback. The production completion evidence is the verified Drive synthesis reference. Append the observed decision and scope to Phase 3 then, before moving on to the post-preliminary plan.

## E46 results review — 21 November 2026

The supplied C3 notebook output reports a passed independent readback, `e46_complete=true` and joint verdict `caption_context_portability`. E46 closes the preliminary experimental phase. **Asymmetric pooling portability remains the lead.** E46 adds a specific follow-up question about why disagreement across caption contexts persists after the mean-pooling system improves stability across alternate captions within each context.

### Decision and interpretation

- **Both models cleared the frozen caption-context portability gate.** For caption-mean, Qwen's lower 95% bounds were 25.89 points for between-context disagreement and 13.18 points for the between-minus-within gap. Gemma's were 18.67 and 4.05 points. Both clear the respective 5-point and 3-point thresholds.
- **The larger gap comes from a larger drop in within-context disagreement.** Switching from the last-caption system to the caption-mean system reduced both within- and between-context disagreement in both models. Within-context disagreement fell by 15.84 points for Qwen and 7.88 for Gemma, compared with between-context reductions of 3.21 and 4.56. The resulting gap increased by 12.63 and 3.32 points respectively.
- **Accuracy improved alongside agreement.** Absolute error fell by 10.65 points for Qwen and 4.10 for Gemma. Common-wrong errors between contexts fell in both models. Within-context common-wrong errors fell in Qwen, while the Gemma interval spans zero.
- **Scope for the next phase.** E46 compares matched head-and-pooling systems on the same changed-caption images. Caption content and wording can both vary. The result concerns frozen readout decisions for these seven roots and three caption-context pairs. The two models share the evaluation images. Keep `CONFIRM` closed until a separate post-preliminary protocol is locked.

### Model outputs

All values are percentages or percentage-point differences with 95% paired image-bootstrap intervals in brackets. All displayed intervals used 2,000 of 2,000 draws. W is within-context disagreement and B is between-context disagreement.

| Model | Measure | Last-caption | Caption-mean | Mean minus last |
|---|---|---:|---:|---:|
| Qwen | W | 28.80 [27.76, 29.80] | 12.96 [12.14, 13.84] | −15.84 [−16.98, −14.72] |
| Qwen | B | 30.51 [29.37, 31.64] | 27.29 [25.89, 28.67] | −3.21 [−4.73, −1.72] |
| Qwen | B − W | 1.71 [0.67, 2.75] | 14.34 [13.18, 15.40] | +12.63 [10.99, 14.17] |
| Qwen | Absolute error | 34.82 [33.42, 36.24] | 24.18 [22.85, 25.49] | −10.65 [−11.96, −9.35] |
| Qwen | Common wrong within | 20.42 [19.19, 21.71] | 17.70 [16.54, 18.87] | −2.73 [−4.03, −1.46] |
| Qwen | Common wrong between | 19.57 [18.31, 20.79] | 10.53 [9.59, 11.56] | −9.04 [−10.30, −7.76] |
| Gemma | W | 22.97 [21.50, 24.43] | 15.09 [13.99, 16.15] | −7.88 [−9.21, −6.60] |
| Gemma | B | 24.55 [23.17, 25.95] | 19.99 [18.67, 21.26] | −4.56 [−5.95, −3.19] |
| Gemma | B − W | 1.58 [0.76, 2.46] | 4.90 [4.05, 5.85] | +3.32 [2.19, 4.44] |
| Gemma | Absolute error | 24.81 [23.04, 26.56] | 20.71 [19.27, 22.16] | −4.10 [−5.33, −2.91] |
| Gemma | Common wrong within | 13.33 [11.93, 14.85] | 13.17 [11.98, 14.38] | −0.16 [−1.29, 0.89] |
| Gemma | Common wrong between | 12.54 [11.16, 13.96] | 10.72 [9.60, 11.88] | −1.82 [−2.90, −0.79] |

The most deviant caption-mean slice was English–Telugu for Qwen, with B − W of 17.31 [15.49, 19.23] points, and Hindi–Telugu for Gemma, with 3.11 [1.98, 4.27]. These are slice estimates. The prespecified verdict uses each model's overall estimate.

### Cohort support

| Target pair | Draw | Paired images | Minimum known positives / negatives across the seven roots |
|---|---:|---:|---:|
| English–Hindi | 1 | 103 | 31 / 52 |
| English–Hindi | 2 | 101 | 34 / 53 |
| English–Telugu | 1 | 92 | 29 / 45 |
| English–Telugu | 2 | 89 | 28 / 49 |
| Hindi–Telugu | 1 | 105 | 32 / 52 |
| Hindi–Telugu | 2 | 97 | 26 / 46 |

### Output references

These paths are relative to `PHASE1_ROOT`. The C3 bundle contains `e46_review.md` and the compact decision register.

| Output | Completion marker | SHA-256 |
|---|---|---|
| C1 shared plan | `phase3/plans/e46/20261121T082437Z-90dc1948881640ba927d00b7f1850ad2/_COMPLETE.json` | `3847bf7c44208088d1280ee6c70a35ee9cfb2ad82660c69a7bee746529571ad9` |
| C2 Qwen analysis | `phase3/results/e46/qwen/20261121T083235Z-ed178196626c4847add095981bd3ab01/_COMPLETE.json` | `b4dc9566d4c5349b213d00d7caac96c50a025c77d43311d1a033bb6b6d790386` |
| C2 Gemma analysis | `phase3/results/e46/gemma/20261121T083303Z-4e242d1e46ec455b8e56d29d40e8c94f/_COMPLETE.json` | `878e5c4b2d312dbc31c8b18df20a305a3e865fa78fb1c9a8b2e91b876e3f4765` |
| C3 verified synthesis | `phase3/results/e46/synthesis/20261121T084818Z-1d6dd9e4be10442c98feb042a4a64948/_COMPLETE.json` | `72170700c1a8dbd8a6fc49b2095b76a2a691364f4ee8bf134d05a98537f7e6bb` |

# Phase 5 Stage A3 Execution Plan (Conditional CPU Follow-Ups)

Prepared 27 November 2026. Companion to [P5.md](../P5.md), [docs/phase5_stage2_plan.md](phase5_stage2_plan.md), and [src/phase5/a2_run.py](../src/phase5/a2_run.py).

Stage A3 runs **only** for directions that clear **Stage A2** in `P5_A2_ROUTING` (`phase5.a2.routing.v1`), keeping `CONFIRM` strictly closed and all Phase 1–4 directories read-only. Qwen and Gemma A3 lanes launch immediately on CPU after `P5_A2_ROUTING`; Aya A3 lanes launch in parallel as soon as Track B `B2-3a` (`aya_midpoint`) publishes the required `DEV-C` / `SCREEN` `image_caption` component releases.

---

## 1. Entry Bindings, Gating & Parallel Waves

### 1.1 Required Inputs
- **`P5_TRACK_A_PLAN`** (`p5_track_a_plan`, `phase5.track_a.plan.v1`): supplies frozen `common` metadata, `gates`, `ids`, `categories`, `languages`, and `AYA_FEATURES`/`AYA_HEADS` lineage.
- **`P5_A2_ROUTING`** (`p5_a2_routing`, `phase5.a2.routing.v1`) + referenced `P5_A2_RESULT_<WORKER>_<MODEL>` markers: determines which directions/branches are `"advance"`, `"park"`, `"inconclusive"`, or `"blocked"`.
- **Aya `B2-3a` component releases** (only for Aya A3 lanes):
  - `P5_B2_RELEASE_AYA_MIDPOINT_AYA_SCREEN_IMAGE_CAPTION` (required by Dir 2, Dir 4, Dir 1, Dir 5 Aya lanes).
  - `P5_B2_RELEASE_AYA_MIDPOINT_AYA_DEV-C_IMAGE_CAPTION` (additionally required by Dir 1 Aya calibration/risk lanes).
  - *Note:* Aya's `FIT` and `DEV-S` combined-input midpoint features come from `AYA_FEATURES` (verified in `P5_TRACK_A_PLAN`); Aya has no `FIT`/`DEV-S` `caption_only` or alternate-caption caches, so those comparisons stay explicitly `unavailable`.

### 1.2 Gate-Opening Rule
A3 opens **per direction** (never wait for unrelated directions):
- **Dir 2 opens** if `P5_A2_ROUTING["routing"]["dir2_source_stratify"]` or `dir2_e33_langid` has any branch with `decision == "advance"`.
- **Dir 4 opens** if `dir4_nuisance_subspace` (subspace branch and/or removal-only diagnostic) or `dir4_e13_imitation` has `decision == "advance"`.
- **Dir 1 opens** if `dir1_logit_norm_e20` has `decision == "advance"` on calibration (and/or `E20` correctness).
- **Dir 5 opens** if `dir5_consistency_probe` or `dir5_e46_concordance` has `decision == "advance"`.
- Parked/blocked directions emit zero A3 jobs (`skipped_by_a2_gate`).

### 1.3 Two-Wave Parallel Schedule (Zero Cross-Model Blocking)

```text
P5_A2_ROUTING published
   │
   ├──► Wave 1 (Immediate CPU fan-out — Qwen & Gemma, zero GPU wait)
   │       ├── Dir 2 advance → a3_dir2_e32 (qwen, gemma) + a3_dir2_e37 (qwen, gemma)
   │       ├── Dir 4 advance → a3_dir4_e22 (qwen, gemma) + a3_dir4_pool_reg (qwen, gemma)
   │       ├── Dir 1 advance → a3_dir1_e44_risk (qwen, gemma)
   │       └── Dir 5 advance → a3_dir5_e07_turnover (qwen, gemma)
   │
   └──► Wave 2 (Immediate CPU fan-out once B2-3a SCREEN/DEV-C image_caption publishes)
           ├── Dir 2 advance → a3_dir2_aya_e33 (aya)
           ├── Dir 4 advance → a3_dir4_aya_subspace (aya)
           ├── Dir 1 advance → a3_dir1_aya_calib (aya) ──► a3_dir1_e44_risk (aya)
           └── Dir 5 advance → a3_dir5_aya_consistency (aya, consumes A2 FIT/DEV-S heads)
```

---

## 2. Shared Stage A3 Foundation & Output Schema

- **Foundation (`src/phase5/a3_common.py` + `src/phase5/a3_run.py`):**
  - Reuses `src/phase5/a2_common.py` (`CpuLane`, `auc_draws`, `interval`, `contrast`, `combined`, `random_orthogonal_bases`) and `src/phase5/stage2.py` (`load_plan`, `publish_body`, `verify_output`, `receipt`).
  - Adds `load_a3_gate(root, a1_ref, routing_ref, *, worker, model)` which authenticates `P5_TRACK_A_PLAN` + `P5_A2_ROUTING` and verifies the direction's `advance` trigger before running.
  - Adds `AyaLane(root, a1_ref, b2_screen_ref, b2_devc_ref=None)` which authenticates `AYA_FEATURES` (`FIT`/`DEV-S`), `AYA_HEADS`, and `B2-3a` `screen_image_caption` / `dev-c_image_caption` chunk arrays (`d16_last_caption`, `d16_caption_mean`), verifying exact row alignment against `common["ids"]`, `common["categories"]`, and `common["bootstrap"]` (`(2000, 360)`).
- **Output schema (`p5_a3_lane_result`, `schema="phase5.a3.result.v1"`):**
  - Published under `phase5/track_a/results/a3/<worker>/<model>/<run_id>/` (with any reusable fitted probes/maps under `phase5/track_a/checkpoints/a3/<worker>/<model>/`).
  - Fields: `plan_ref`, `routing_ref`, `worker`, `model`, `lane_status` (`"evaluated"` | `"blocked"` | `"skipped"`), `upstream_refs`, `parity_checks`, `primary_contrasts`, `descriptive_panels`, `support`, `confirm_excluded: True`.
  - Printed handoff token: `P5_A3_RESULT_<WORKER>_<MODEL> = {"path": ..., "sha256": ...}`.

---

## 3. Conditional Worker Specifications (Disjoint Files & Namespaces)

### 3.1 Direction 2 Survivors
1. **`a3_dir2_e32` (`qwen`, `gemma` — Wave 1):**
   - *Design (`E32`, [prelim.md](../prelim.md#e32-leave-one-language-out-multi-source-transfer-and-source-consensus-directions)):* For each held-out target language `t ∈ {en, hi, bn, te}`, use **only** the 3 source languages `s ≠ t` on `FIT`/`DEV-S` (`image_caption`, midpoint `L/2` and final `L`, both `last_caption` and `caption_mean`) to evaluate:
     - (a) Single-source heads (`E01`/`E04` baseline, plus `T23` source-`DEV-S`-selected single source),
     - (b) **LOLO 3-source pooled linear head** (`1/3` loss weight per source view, equal image weight 1, `C ∈ {0.01, 0.1, 1, 10}` selected on 3-source `DEV-S`),
     - (c) **Equal-weight 3-source logit ensemble**,
     - (d) **`S39` source-only SVD consensus direction** (top right singular vector of the 3 raw-coordinate source directions, with scalar slope/intercept fitted strictly on 3-source `FIT`/`DEV-S`),
     - (e) Target-`DEV-S` oracle selector (explicitly labeled `target_dev_s_supervised`).
   - *Readout:* Paired `SCREEN` AUROC/AP/Brier/NLL and `En → Indic` vs. `Indic → En` asymmetry reduction vs. single-source baselines.
2. **`a3_dir2_e37` (`qwen`, `gemma` — Wave 1):**
   - *Design (`E37`, [prelim.md](../prelim.md#e37-released-caption-mention-proxy-versus-shared-image-presence-targets-in-english-and-hindi) + [directions.md](../directions.md#one-secondary-analysis-from-the-gap-audit)):* Restricted strictly to **English and Hindi** using released `xm3600_en.json`, `xm3600_hi.json`, and hierarchy SHA-256 `869daead5af0d38b9696c24931ed225a33d760b223968344ce3deefa166f5637` (supplied via explicit `--proxy-dir`; fails closed as `lane_status="blocked"` if absent/hash-mismatched).
   - *Computations:* (a) Re-fit midpoint (`image_caption`, `caption_only`, `image_only`, both poolings) against mention-proxy targets vs. shared presence targets on identical `FIT`/`DEV-S`/`SCREEN` cohorts; (b) on known presence-positive `SCREEN` images across the 8 supported roots (`>= 20` marked and `>= 20` unmarked), compare paired `last_caption → caption_mean` sensitivity gains on proxy-marked vs. proxy-unmarked positives.
3. **`a3_dir2_aya_e33` (`aya` — Wave 2 after `B2-3a` `screen_image_caption`):**
   - *Design:* Runs the exact `dir2_e33_langid` combined-input midpoint (`block 16`) pipeline on `AYA_FEATURES` (`FIT`/`DEV-S`), `AYA_HEADS`, and `B2-3a` `screen_image_caption` (`last_caption` + `caption_mean`), verifying `AYA_HEADS` `last_caption` and `caption_mean` baseline parity before projection. Reports `caption_only` as explicitly `unavailable`.

### 3.2 Direction 4 Survivors
1. **`a3_dir4_e22` (`qwen`, `gemma` — Wave 1):**
   - *Design (`E22`, [prelim.md](../prelim.md#e22-category-anchor-alignment-versus-image-context-alignment)):* Inside source-`FIT` PCA of rank `r = min(16, 14 - 1, source_rank) = 13` on midpoint `image_caption` `caption_mean`, compute `FIT` present-minus-absent prototypes for the 14 primary categories and fit an orthogonal Procrustes map `Q ∈ O(13)` from those 14 category-direction anchors. Compare on `SCREEN` against matched-$r$ `identity_centered`, image-anchor Procrustes, direct target-supervised comparator, and a category-identity-permuted training-anchor null.
2. **`a3_dir4_pool_reg` (`qwen`, `gemma` — Wave 1):**
   - *Design:* Fit a **pooling-invariance regularized** linear head on `FIT` `image_caption` midpoint `caption_mean` features with an added penalty $\gamma \cdot \frac{1}{N}\sum_i ((x_{i,\text{last}} - x_{i,\text{mean}})^\top w)^2$ ($\gamma \in \{0, 0.01, 0.1, 1.0, 10.0\}$, `C ∈ {0.01, 0.1, 1.0, 10.0}` selected on `DEV-S` reverse-swap + native `mean` macro AUROC). Evaluate all 4 cells (`last→last`, `last→mean`, `mean→last`, `mean→mean`) on `SCREEN` to test whether penalizing $\delta = h_{\text{last}} - h_{\text{mean}}$ variance during fitting eliminates the `−12.5` to `−17.2` pt `Mean → Last` collapse without hurting `Mean → Mean`.
3. **`a3_dir4_aya_subspace` (`aya` — Wave 2 after `B2-3a` `screen_image_caption`):**
   - *Design:* Runs the exact `dir4_nuisance_subspace` pipeline (rank $k \in \{1, 4, 8, 16\}$ selected on Aya `DEV-S`, `SCREEN` removal + add-back + 8 equal-rank controls + `E10` cosine/CKA) on Aya midpoint (`block 16`) using `AYA_FEATURES`, `AYA_HEADS`, and `B2-3a` `screen_image_caption` (requiring `<= 1e-12` parity against `P1B`/`P3` Aya four-cell anchor scores if supplied).

### 3.3 Direction 1 Survivors
1. **`a3_dir1_aya_calib` (`aya` — Wave 2 after `B2-3a` `dev-c_image_caption` + `screen_image_caption`):**
   - *Design:* Runs the `dir1_logit_norm_e20` midpoint calibration ladder (`raw`, `source_dev_c`, `E11_diag`, `E11_diag+source_dev_c`, `logit_norm`, `logit_norm+source_dev_c`, `target_dev_c`, `E11_diag+target_dev_c`) on Aya combined-input midpoint (`last_caption` and `caption_mean`), reusing `AYA_FEATURES` (`FIT` statistics/logits), `AYA_HEADS`, and `B2-3a` `DEV-C`/`SCREEN`. Plus pooled `E20` correctness readout if `E20` cleared A2 (using A1's 5-fold `FIT` scheme on `AYA_FEATURES`). Verifies `<= 1e-12` AUROC invariance on monotone transforms.
2. **`a3_dir1_e44_risk` (`qwen`, `gemma` in Wave 1; `aya` in Wave 2 after `a3_dir1_aya_calib`):**
   - *Design:* Applies the `src/phase3/run_e44.py` selective-confidence protocol (`nominal ∈ {0.50, 0.75, 0.90}`, primary `0.75`, `c = max(p, 1 - p)`, cutoffs fitted strictly on `DEV-C` and held fixed during `(2000, 360)` bootstrap) to the winning A2/A3 calibrated arms (`E11_diag + source_dev_c`, `logit_norm`, `logit_norm + source_dev_c`) vs. `raw` and `target_dev_c` at midpoint `caption_mean`. Reports actual coverage, `|coverage - nominal|` drift, retained risk vs. base error vs. score-blind risk, positive/negative retention, and explicit `>= 20` outcome support flags.

### 3.4 Direction 5 Survivors
1. **`a3_dir5_aya_consistency` (`aya` — Wave 2 after `B2-3a` `screen_image_caption`):**
   - *Design:* Authenticates `P5_A2_RESULT_DIR5_CONSISTENCY_PROBE_AYA` (the frozen 4-fold `FIT`/`DEV-S` heads, selected $\lambda$, `λ = 0` baseline, and same-label different-image controls) and scores them on `B2-3a` `screen_image_caption` `d16_caption_mean` using the exact A1/A2 `dir5_consistency_probe` rules (`B` over the 3 pairs touching the held-out 4th language per fold, `AUROC`, `accuracy`, positive rate). Records `W` and `B − W` explicitly as `unavailable`.
2. **`a3_dir5_e07_turnover` (`qwen`, `gemma` — Wave 1, conditional on `dir5_consistency_probe` advancing):**
   - *Design:* Scores the A2 3-source consistency-trained and control probes (`λ_selected`, `λ = 0`, `diff_image`) on `E07` changed-caption `SCREEN` features (`phase2/features/e07/<model>/`) for the `E46` 7-root cohort (`en`, `hi`, `te` changed views + draw-0 aliases) to test whether consistency regularization preserves or improves within-context stability `W` alongside between-context turnover `B` (`B − W` check).

---

## 4. Coding Ownership & Handoff to Stage A4

- **Disjoint implementation layout (only implemented for directions that pass Stage A2):**
  - Shared A3 foundation: `src/phase5/a3_common.py`, `src/phase5/a3_run.py`, `tests/test_phase5_a3_foundation.py`.
  - Per-direction workers: `src/phase5/a3_dir2.py`, `src/phase5/a3_dir4.py`, `src/phase5/a3_dir1.py`, `src/phase5/a3_dir5.py` (with corresponding `scripts/phase5/run_p5_a3_*.ipynb` and `tests/test_phase5_a3_*.py`).
- **Handoff to Stage A4 (`a4_synthesize`):** Stage A4 consumes `P5_TRACK_A_PLAN`, `P5_A2_ROUTING`, all `P5_A2_RESULT_*`, and all triggered `P5_A3_RESULT_*` markers to issue the final Track A disposition (`Advance Standalone` / `Merge into Track B Dir 3` / `Park`) across all three models (`qwen`, `gemma`, `aya`).

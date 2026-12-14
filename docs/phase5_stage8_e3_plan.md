# Phase 5 Stage E3 Execution Plan (Track E Checkpoint & `D4-B` Handoff Lock)

Prepared 5 December 2026. Companion to [P5.md §Track E](../P5.md#track-e--readout-geometry-conflict-gated-offset-recovery--abstention-cpu--zero-forward-extensions), [docs/phase5_stage8_e1_plan.md](phase5_stage8_e1_plan.md), [docs/phase5_stage8_e2_plan.md](phase5_stage8_e2_plan.md), [docs/phase5_stage7_d4_plan.md](phase5_stage7_d4_plan.md), and [src/phase5/e1_shared.py](../src/phase5/e1_shared.py).

Stage E3 runs **once on CPU (`0` GPU, ~1–2 min)** after `E1-A`, `E1-B`, and `E2` complete across all three models (`qwen`, `gemma`, `aya`). It performs **zero new model inference, zero feature-array recomputation, zero Phase 1–4 writes, and keeps `CONFIRM` closed (`confirm_excluded = True`, `confirm_authorized = False`)**.

---

## 1. Upstream Bindings & Fail-Closed Verification

### 1.1 Explicit Inputs
- **`P5_TRACK_B_PLAN`** (`p5_track_b_plan`, `phase5.track_b.plan.v1`)
- **`P5_D1_AUDIT`**, **`P5_D2_CHECKPOINT`**, **`P5_D3_CHECKPOINT`**
- **E1-A Readout Geometry receipts:** `P5_E1_GEOM_{QWEN,GEMMA,AYA}` (`kind="p5_e1_geometry"`, `schema="phase5.e1.geometry.v1"`)
- **E1-B Offset Recovery receipts:** `P5_E1_OFFSET_{QWEN,GEMMA,AYA}` (`kind="p5_e1_offset"`, `schema="phase5.e1.offset.v1"`)
- **E2 Selective Abstention receipts:** `P5_E2_ABSTAIN_{QWEN,GEMMA,AYA}` (`kind="p5_e2_abstain"`, `schema="phase5.e2.abstain.v1"`)

### 1.2 Lineage & Completeness Guards
1. Require all 3 models (`qwen`, `gemma`, `aya`) present in `geometry`, `offset`, and `abstain` (reject duplicates, foreign models, or missing lanes).
2. Verify identical `plan_ref`, `d1_audit`, `d2_checkpoint`, `d3` checkpoint, per-model `target_depth`, `config_identity`, and `confirm_excluded = True` across all 9 Track E receipts.
3. Verify `E1-B` and `E2` frozen parameter payloads (gate/detector `.npy` files and `thresholds`/`offsets`/`cutoffs`) exist and pass manifest SHA-256 verification without refitting.

---

## 2. Predeclared Decision Gates (`valid_draws >= 1900`, Paired 95% CIs)

### 2.1 E1-A · Readout Geometry Summary (Descriptive, All 3 Models)
Aggregates per model (`qwen`, `gemma`, `aya`) from `P5_E1_GEOM_*`:
- Dominant `Yes`/`No` token pair `norm_weighted` (and `raw`) `absolute_cue_polarity`, `mean_absolute_truth`, `cue_to_truth_ratio`, and `rank4_projection`;
- Exact 4-language `positive` vs. `negative` conditional flip rates and `positive_minus_negative_flip` intervals;
- Descriptive cross-model ordering check: whether collapsed models (`qwen`, `aya`) show higher `cue_to_truth_ratio` or `absolute_cue_polarity` than resistant `gemma`.

### 2.2 E1-B · Conflict-Gated Logit-Offset Recovery (`qwen`, `aya` primary; `gemma` diagnostic)
For each language `l ∈ {en, hi, bn, te}` on `screen["balanced"]` (`e38.screen_visual_fallback`):
- **`recall_gain`:** `conflict_gated_offset_minus_d3_raw["positive_recall"]["lower"] > 0` AND `conflict_gated_offset_minus_baseline["positive_recall"]["lower"] > 0`;
- **`balanced_acc_gain`:** `conflict_gated_offset_minus_baseline["balanced_accuracy"]["lower"] > 0`;
- **`specificity_over_random`:** `conflict_gated_offset_minus_random_ctrl_offset["balanced_accuracy"]["lower"] > 0` AND `random_unmatched[l] == 0`;
- **`no_cue_invariance`:** `no_cue_invariance[l]["identical_logits"] is True`.

**Per-model E1-B disposition:**
- `advance_to_d4_confirm`: all 4 checks pass in all 4 languages (primary models `qwen`, `aya`).
- `screen_partial`: `recall_gain` and `no_cue_invariance` pass in at least one language, or `unconditional_offset` passes on `full` `SCREEN` while `specificity_over_random` is mixed.
- `park_offset`: otherwise (including `gemma`, recorded as `diagnostic_resistant_control`).

### 2.3 E2 · Conflict-Aware Selective Abstention (All 3 Models)
For each language `l ∈ {en, hi, bn, te}` from `P5_E2_ABSTAIN_*`:
- **`contradictory_detection`:** `detection["contradictory"]["conflict"]["lower"] >= 0.80`;
- **`error_beats_margin`:** `detection["error"]["conflict_minus_margin"]["lower"] > 0`;
- **`risk_beats_base_95`:** `neutral["0.95"]["contrast"]["base_minus_conflict_risk"]["lower"] > 0` (at `<= 5%` `FIT`-calibrated `no_cue` abstention);
- **`risk_beats_margin_75`:** `total["0.75"]["contrast"]["margin_minus_conflict_risk"]["lower"] > 0` (beats behavioral `|yes_minus_no|` margin at matched `75%` total coverage).

**Per-model E2 disposition:**
- `advance_to_d4_confirm`: `contradictory_detection`, `risk_beats_base_95`, and (`error_beats_margin` OR `risk_beats_margin_75`) pass in all 4 languages.
- `screen_partial`: clears `contradictory_detection` and `risk_beats_base_95` in a subset of languages or trails `|yes_minus_no|` margin.
- `park_abstain`: otherwise.

---

## 3. Outputs, `D4-B` Lock Handoff & File Ownership

- **Owned files:** `src/phase5/e3_checkpoint.py`, `scripts/phase5/run_p5_e3_checkpoint.ipynb`, `tests/test_phase5_e3_checkpoint.py`.
- **Published bundle:** `phase5/track_e/plans/e3_checkpoint/<run_id>/` (`kind="p5_e3_checkpoint"`, `schema="phase5.e3.checkpoint.v1"`):
  - `body.json`: authenticated upstream refs, `geometry_table`, `offset_decisions`, `abstain_decisions`, `d4_confirm_bindings` (`e1_offset_models`, `e2_abstain_models`, frozen parameter refs, and `recommend_include_consistent` flag), `confirm_excluded: True`, `confirm_authorized: False`.
  - `e3_review.md`: concise 3-model summary table covering E1-A readout alignment, E1-B offset recovery, E2 abstention, and exact `D4-B` handoff status.
- **Printed handoff token:** `P5_E_CHECKPOINT = {"path": ..., "sha256": ...}`.
- **Required unit tests (`tests/test_phase5_e3_checkpoint.py`):**
  1. Missing/duplicate model or mismatched `d3`/`plan_ref` rejection;
  2. All E1-B and E2 verdict branches (`advance_to_d4_confirm`, `screen_partial`, `park_*`), including `random_unmatched > 0` blocking `advance_to_d4_confirm`;
  3. `confirm_authorized == False` invariant and readback parity.

## 4. Delivered coordinator

Run `run_p5_e3_checkpoint.ipynb` once on CPU with Python 3.12. All nine Track E receipts and the published CONFIRM lock are prefilled. The notebook pins `phase5-e3-e24010db2164.zip`. The worker hashes and checks the saved parameter payloads without refitting or opening CONFIRM data.

E2 stores its three-arm total cohort under `mixture`. E3 reports achieved conflict and margin coverage alongside the nominal 75% comparison. For the E1 full-cohort partial branch, require a supported recall gain over both baseline and raw D3, and a supported balanced-accuracy gain over baseline, in all four languages, with mixed balanced-panel specificity. The published D4 lock has Track E unbound. E3 selects candidates on SCREEN and records that they do not apply to this lock.

# Phase 5 Stage E2 Execution Plan (Conflict-Aware Selective Abstention)

Prepared 5 December 2026. Companion to [P5.md §Track E](../P5.md#track-e--readout-geometry-conflict-gated-offset-recovery--abstention-cpu--zero-forward-extensions), [docs/phase5_stage8_e1_plan.md](phase5_stage8_e1_plan.md), [src/phase5/e1_shared.py](../src/phase5/e1_shared.py), and [src/phase5/d2_score_localize.py](../src/phase5/d2_score_localize.py).

Stage E2 runs **100% on CPU (`0` GPU, ~2–3 min/model across 3 parallel CPUs)** on already-saved `D2-A` final-layer `d{L}_pre_answer` vectors and behavior logits, keeping `CONFIRM` strictly closed (`confirm_excluded = True`), Phase 1–4 read-only, and zero `SCREEN` data in any detector or cutoff fit.

---

## 1. Upstream Bindings & Parallel Execution Graph

### 1.1 Explicit Upstream Inputs (Reuses `src/phase5/e1_shared.py`)
- **`P5_TRACK_B_PLAN`** (`p5_track_b_plan`, `phase5.track_b.plan.v1`)
- **`P5_D1_AUDIT`**, **`P5_D2_CHECKPOINT`**, **`P5_D3_CHECKPOINT`**
- **`P5_D2_LOCALIZE_RELEASE_{QWEN,GEMMA,AYA}`** (`fit` and `screen_balanced` components: `no_cue`, `consistent`, `contradictory` rows + `d{L}_pre_answer` vectors at `target_depth = L`: Qwen `36`, Gemma `34`, Aya `32`)

### 1.2 Parallel Execution Graph (3 Parallel CPU Runs, 0 GPU)

```text
P5_D2_LOCALIZE_RELEASE_{QWEN,GEMMA,AYA} (fit + screen_balanced d{L}_pre_answer & logits)
   │
   ├──► e2_abstain --model qwen   [CPU, ~2–3 min] -> P5_E2_ABSTAIN_QWEN
   ├──► e2_abstain --model gemma  [CPU, ~2–3 min] -> P5_E2_ABSTAIN_GEMMA
   └──► e2_abstain --model aya    [CPU, ~2–3 min] -> P5_E2_ABSTAIN_AYA
          │
          ▼
   Stage E3 (e3_checkpoint, 1 CPU) -> P5_E_CHECKPOINT (optional lock into D4-B CONFIRM)
```

---

## 2. Worker Specification (`e2_abstain`, `--model qwen|gemma|aya`)

- **Owned files:** `src/phase5/e2_abstain.py`, `scripts/phase5/run_p5_e2_abstain.ipynb`, `tests/test_phase5_e2_abstain.py`.
- **Shared Loader:** Reuses `e1_shared.cli`, `e1_shared.begin`, `e1_shared.localization` (`fit` & `screen_balanced`), and `e1_shared.sources`.

### 2.1 Step 1 · `FIT`-Only Conflict Detector & 5-Fold OOF Cutoff Calibration (Zero `SCREEN` Contact)
1. **Detector Recipe (exact match to `d2_score_localize` `cue_conflict`):**
   - Uses `FIT` `d{L}_pre_answer` (`<= 8,064` rows) and `plan["e38"]["fit_folds"]` (5 image-grouped folds).
   - For each of the 14 primary categories, fits a 4-language pooled linear logistic head (`C = 1.0`, `train` / `predict` from `b3_e38.py`) with target `y_conf = 1` for `contradictory` and `y_conf = 0` for `no_cue + consistent` (weighting `no_cue`, `consistent`, and `contradictory` so each image contributes equal positive and negative conflict weight across its 4 language views).
   - Produces out-of-fold conflict scores $s_{\text{conf}}^{\text{OOF}}(h_L) = \sigma(z_{\text{conf}})$ on all `FIT` rows (`no_cue`, `consistent`, `contradictory`).
2. **Frozen Abstention Cutoffs (calibrated strictly on `FIT` 5-fold OOF; held fixed on `SCREEN`):**
   - **`no_cue`-preservation cutoffs ($\tau_{95}, \tau_{90}$):** abstain when $s_{\text{conf}}(h_L) > \tau$, where $\tau_{95}$ ($\tau_{90}$) is the `95`th (`90`th) percentile of `FIT` OOF scores on `no_cue` rows (bounding false abstention on clean neutral queries to `<= 5%` and `<= 10%`).
   - **Matched total-cohort coverage cutoffs (`50%, 75%, 90%` across the 3-arm mixture `no_cue + consistent + contradictory`):**
     - `cue_conf` policy: abstain on highest $s_{\text{conf}}(h_L)$ (cutoffs from `FIT` OOF quantiles).
     - **Behavioral margin baseline (`|yes_minus_no|`):** abstain on smallest `|yes_minus_no|` (cutoffs from `FIT` `|yes_minus_no|` quantiles on the exact same `FIT` rows).
     - **Score-blind random baseline:** expected retained risk equals the unselected base error rate at matched coverage.
3. **Full-`FIT` Refit & Artifact Persistence:**
   - Refits all 14 category conflict heads on complete `FIT` (`<= 8,064` rows) and persists frozen parameters (`coef.npy`, `bias.npy`, `mean.npy`, `scale.npy`) alongside cutoffs in `P5_E2_ABSTAIN_<MODEL>` for zero-GPU-cost `CONFIRM` evaluation inside `D4-B`.

### 2.2 Step 2 · Paired `SCREEN` Risk–Coverage & Flip-Capture Evaluation
Evaluated on `D2-A` `screen_balanced` (`<= 8,064` rows = `no_cue + consistent + contradictory`) with frozen `(2000, 360)` paired image bootstrap (`en, hi, bn, te`, plus `Indic − En`) using constrained binary decisions `pred = (yes_minus_no > 0)` (with parsed-answer companion):

1. **Detection AUROCs (`cue_conf(h_L)` vs. `|yes_minus_no|` margin):**
   - `auroc_contradictory`: separating `contradictory` from `no_cue + consistent` (verifying `D2-A` `0.865–0.937` parity),
   - `auroc_error`: detecting any decision error (`pred != y`) across the 3-arm mixture,
   - `auroc_flip`: detecting behavioral flips (`pred_c != y`) among `no_cue`-correct cells (`pred_0 == y`),
   - Paired `auroc_error(cue_conf) − auroc_error(|yes_minus_no|)` interval.
2. **Selective Risk–Coverage & Erasure Capture (at $\tau_{95}, \tau_{90}$ and `50%, 75%, 90%` nominal coverage):**
   - Actual coverage (`overall`, `no_cue`, `consistent`, `contradictory`) and coverage drift `|actual − nominal|`,
   - **Retained error rate** (`P(pred != y | retained)`),
   - **Retained contradictory positive-erasure rate** (`P(pred == 0 | y == 1, contradictory, retained)`),
   - **Contradictory capture rate** (`P(abstain | contradictory)` vs. `P(abstain | no_cue)`),
   - **Paired risk reductions (95% CI, `valid_draws >= 1900`):**
     - `risk(base) − risk(cue_conf)` (gain over unselected baseline),
     - `risk(|yes_minus_no|) − risk(cue_conf)` (gain over behavioral logit-margin abstention at matched `FIT`-calibrated coverage).

### 2.3 Output Schema
- Published under `phase5/track_e/results/e2_abstain/<model>/<run_id>/` (`kind="p5_e2_abstain"`, `schema="phase5.e2.abstain.v1"` + frozen detector `.npy` arrays).
- Printed handoff token: `P5_E2_ABSTAIN_<MODEL> = {"path": ..., "sha256": ...}`.

---

## 3. Acceptance & Test Checklist (`tests/test_phase5_e2_abstain.py`)

1. **Zero-`SCREEN`-leakage guard:** Verify all conflict heads and abstention thresholds ($\tau_{95}, \tau_{90}$, and `50/75/90%` cutoffs) depend strictly on `FIT` rows and `fit_folds`.
2. **Threshold & monotonicity sanity:** Confirm `tau_95 >= tau_90`, coverage monotonically decreases with stricter thresholds, and `risk(cue_conf) < risk(|yes_minus_no|)` on a synthetic conflict-override fixture where `|yes_minus_no|` is overconfident on false cues.
3. **Frozen-head readback parity:** Reload saved `.npy` detector parameters from the published artifact and verify exact `<= 1e-12` score parity on `SCREEN`.

## 4. Delivered worker

Use `run_p5_e2_abstain.ipynb` with `phase5-e2-0437c8c003f5.zip` on the `phase1` Drive. Choose `qwen`, `gemma`, or `aya` in cell 3. The notebook performs FIT calibration and SCREEN scoring in one CPU run per model.

D2's archived cue-conflict AUROC uses the two cued arms. The E2 three-arm detector adds neutral examples, so the worker preserves the D2 metric as a contextual reference. The matched mixture cutoff uses finite paired FIT examples. Neutral conflict preservation is calibrated on all neutral OOF scores. Policy comparisons report achieved SCREEN coverage and drift alongside risk and use no SCREEN retuning.

| Completed receipt | Path | SHA-256 |
|---|---|---|
| `P5_E2_ABSTAIN_AYA` | `phase5/track_e/results/e2_abstain/aya/20261205T095015Z-dba2b202dd314daa9a46f48177da5b37/_COMPLETE.json` | `59334b7ccd50d7c570da5c54528842056d0bd813e0fca948fab8f7bfe54d881c` |
| `P5_E2_ABSTAIN_GEMMA` | `phase5/track_e/results/e2_abstain/gemma/20261205T094937Z-be1563c1567544dc92ec1c4dc08b426e/_COMPLETE.json` | `d027620f88d4c89d6dfb9ee610f799e01f22cfe8b15d187056f18a07290e984c` |
| `P5_E2_ABSTAIN_QWEN` | `phase5/track_e/results/e2_abstain/qwen/20261205T095046Z-ba6d23cf018548ff89d190d86352f894/_COMPLETE.json` | `c6c48c24ce2441766855dcdcc93a2725835a0c204ad7437fe9a4e792539a2884` |

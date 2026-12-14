# Phase 5 Stage D5 Execution Plan (Final Synthesis & Independent Subprocess Replay)

Prepared 6 December 2026. Companion to [P5.md §Track D](../P5.md#track-d--end-to-end-causal-rescue-localization--confirmation-pipeline), [docs/phase5_stage7_d4_plan.md](phase5_stage7_d4_plan.md), [src/phase5/confirm_v2/checkpoint.py](../src/phase5/confirm_v2/checkpoint.py), [src/phase5/d4_checkpoint.py](../src/phase5/d4_checkpoint.py), and [src/phase5/a4_synthesize.py](../src/phase5/a4_synthesize.py).

Stage D5 runs **once on CPU (`0` GPU, ~3–5 min)** after `D4` (`P5_D4_CHECKPOINT`) completes. It performs **zero new model inference, zero VLM weight loading, zero feature-array reads, and zero mutations** outside `PHASE1_ROOT/phase5/track_d/releases/`.

---

## 1. Explicit Upstream Inputs & Fail-Closed Authentication

All inputs are supplied by explicit `{path, sha256}` completion references (never directory scanning for "latest"):

1. **Core Lineage:** `P5_TRACK_B_PLAN`, `P5_D1_AUDIT`, `P5_D2_CHECKPOINT`, `P5_D3_CHECKPOINT`, `P5_E_CHECKPOINT`.
2. **Authoritative Stage B/C Context:** `P5_B3_CHECKPOINT`, `P5_B3_E35_{QWEN,GEMMA,AYA}`, `P5_B3_E38_{QWEN,GEMMA,AYA}`, `P5_B4_CHECKPOINT` (C1 midpoint diagnostic baseline).
3. **D1–D3 & Track E Receipts:**
   - `P5_D2_LOCALIZE_SCORE_{QWEN,GEMMA,AYA}`, `P5_D2_ORDER_SMOKE_{AYA,QWEN}` / `P5_D2_ORDER_RELEASE_AYA`
   - `P5_D3_SCORE_{QWEN,GEMMA,AYA}`
   - `P5_E1_GEOM_{QWEN,GEMMA,AYA}`, `P5_E1_OFFSET_{QWEN,GEMMA,AYA}` *(retained only to document explicit exclusion)*, `P5_E2_ABSTAIN_{QWEN,GEMMA,AYA}`
4. **D4 External & Amended `CONFIRM` Receipts:**
   - **`P5_D4_CHECKPOINT`** (from `plans/d4_checkpoint_track_e` containing `core_checkpoint`, `confirm_lock`, `amendment`, `external_lock`, `confirm_scores`, `external_scores`, and `track_e`)
   - Verified child score releases `P5_D4_EXT_SCORE_{QWEN,GEMMA,AYA}`, `P5_D4_CONFIRM_SCORE_{QWEN,GEMMA,AYA}`, and `P5_D4_TRACK_E_SCORE_{QWEN,GEMMA,AYA}`.

**Authentication Checks (Fail Closed):**
- Every referenced `_COMPLETE.json` + payload SHA-256 passes `Store.marker` / `Store.json` readback without opening raw image/feature `.npy` tensors.
- `plan_ref`, `d1_audit`, `d2_checkpoint`, `d3_checkpoint`, `confirm_lock`, `amendment`, `external_lock`, `models`, and `categories` agree identically across all upstream links.
- Verify exact `36` Family H1 comparisons on `CONFIRM` (`3` models × `4` languages × `auroc_drop`, `truth_auc_c`, `cue_conf_auc`, plus Qwen `flip_asymmetry` where applicable, matching `d4_checkpoint` `analysis_status == "post_lock_amendment"`, `ordering == False`, `conflict_negative_arm == "no_cue"`).

---

## 2. Independent Numerical Reconciliation & Claim Register

Matching [src/phase5/a4_synthesize.py](../src/phase5/a4_synthesize.py) and `P4` replay discipline, Stage D5 independently recomputes summary consistency checks from raw per-model score bodies (zero copy-paste from downstream checkpoints):

1. **Cross-Checkpoint Parity Replay:**
   - Re-verify `P5_D4_CHECKPOINT` `h1_model_pass`, `h2_descriptive` pass flags (`rescue_gain >= 0.05`, `specificity >= 0.05` point / `> 0.0` lower bound, `neutral_safety >= -0.01`, `all_random_matched == True`), and `D4-A` external category support & parallel-caption metrics directly from `ext_scores` and `confirm_scores` `body.json`.
   - Re-verify `C1` (`L/2`) vs. `D3` (`L`) vs. `D4-B CONFIRM` (`L`) progression tables across `qwen`, `gemma`, `aya` × `{en, hi, bn, te}` (`AUROC`, `spec`, `neutral_safety`, `pos/neg` flip rates).
   - Re-verify `E1-A` (`W_lm[Yes] − W_lm[No]` `norm_weighted` cue-to-truth ratios: `4.8278` Aya, `4.2050` Qwen, `2.3291` Gemma) directly from `P5_E1_GEOM_*`.
   - Re-verify `D1-A` strict vs. relaxed `E35` joint `j_fmt`, `e36_gate == "skip_no_multi_object_drop"`, and `E38` `format_compliance` vs. `constrained_auroc` decoupling directly from `P5_D1_AUDIT`.
2. **Paper Claim Register (`claim_register` in `body.json`):**
   Produces one entry per primary & supporting ARR claim containing `claim_id`, `status` (`"confirmed"` | `"external_replicated"` | `"screen_mechanistic"` | `"excluded"`), `evidence_scope`, `quantitative_summary`, `caveats_and_limits`, and `authoritative_receipts`:
   - **`C1_neutral_vs_contradictory_collapse` (`H1` + `E38`):** Neutral visual routing is intact (`0.89–0.95` AUROC across all 3 models × 4 languages, zero Indic penalty), while contradictory cues collapse Aya and Qwen on `SCREEN`, `D4-A` external parallel captions, and `D4-B CONFIRM` (`20,000` draws).
   - **`C2_final_layer_truth_persistence` (`D2-A` + `H1`):** Visual truth survives through final decoder block `L` (`0.871–0.935` adjusted lower bounds across all 3 models on `CONFIRM`), proving collapse occurs at `final_norm + lm_head`.
   - **`C3_unembedding_geometry_regimes` (`E1-A`):** `W_lm[Yes] − W_lm[No]` cue-to-truth alignment ratio (`4.83×` Aya, `4.21×` Qwen vs. `2.33×` Gemma) explains symmetric chance collapse vs. 100% positive-class erasure vs. resistance at `lm_head`.
   - **`C4_depth_localized_causal_rescue` (`C1` `L/2` vs. `D3`/`CONFIRM` `L` — `H2`):** Downstream blocks overwrite midpoint (`L/2`) edits in Qwen (`+0.001`), whereas final-layer `L` `truth_steer(alpha=8.0)` passes every `CONFIRM` ranking, causal-specificity (`> matched_norm_random`), and neutral-safety gate across all 4 languages in Qwen and Aya (`dPosRec = 0.000` exposes ranking-vs-threshold dissociation).
   - **`C5_methodological_and_abstain_boundaries` (`D1-A`, `D2-B`, `E2`):** Strict parser fragility (`E35` unquoted/duplicate JSON, Qwen `consistent` `13%` fmt vs. `0.98` AUROC), `D2-B` modality-ordering `unsupported_by_template`, and `E2` conflict detection (`0.87–0.94` on 3-arm `SCREEN` vs. 2-arm shift `not_confirmed` on Qwen `CONFIRM`).
   - **`C6_excluded_e1b_offset` (`excluded`):** Explicitly records why **`E1-B` (cue-sign logit offset) is excluded from paper claims** (`cue = not y` cue-inversion shortcut; only `+0.013–0.036` `specBalAcc` over `gated_random_plus_offset`).
3. **Honest Limitations & Scope Matrix (`drawbacks_register`):** Carries forward the exact 6 boundaries from [docs/phase5_stage7_d4_plan.md §8](phase5_stage7_d4_plan.md#8-known-drawbacks--honest-scope-boundaries-arr-submission-checklist) plus `D4` amendment arm-shift transparency (`cue_conf_auc` & Qwen `E2` evaluated on `contradictory vs. no_cue`).

---

## 3. Fresh-Subprocess Independent Readback (`verify-release`)

Matching `src/phase5/a4_synthesize.py`, `src/phase5/d5_synthesize.py` exposes a `verify-release` CLI subcommand executed inside a clean isolated `subprocess.run(...)`:
1. Re-authenticates `P5_TRACK_D_SYNTHESIS` `_COMPLETE.json`, `body.json`, `paper_tables.json`, and `track_d_review.md` SHA-256s on disk without sharing in-memory state.
2. Re-authenticates every bound upstream completion marker across `B1–E3` and checks all reconciled tables/claims match on disk.
3. Requires `subprocess.returncode == 0` before publishing final `verified = True` status (or publishing pending readback marker + verified final readback receipt, matching `a4_synthesize.py`'s immutable two-step readback contract).

---

## 4. Outputs, File Ownership & Acceptance Tests

- **Owned files:** `src/phase5/d5_synthesize.py`, `scripts/phase5/run_p5_d5_synthesize.ipynb`, `tests/test_phase5_d5_synthesize.py`.
- **Published bundle (`phase5/track_d/releases/<run_id>/`, `kind="p5_track_d_synthesis"`, `schema="phase5.d5.synthesis.v1"`):**
  - `body.json`: complete verified lineage, reconciled tables (`SCREEN`, `D4-A External`, `D4-B CONFIRM`, `E1-A Geometry`, `D1-A Format`), `claim_register`, `drawbacks_register`, `independent_readback`.
  - `paper_tables.json`: clean LaTeX/Markdown-ready numerical records (point estimate, `[lower, upper]` / `adjusted_lower`, support) keyed by table ID (`table1_e38_confirm_and_external`, `table2_d2_depth_curve`, `table3_e1a_unembedding_geometry`, `table4_d3_confirm_causal_rescue`, `table5_d1_format_decoupling`, `table6_e2_abstain_screen_vs_confirm`).
  - `track_d_review.md`: concise paper-ready synthesis of every verified claim, excluded claims (`E1-B`, `D2-B`), and ARR limitations checklist.
- **Printed handoff token:** `P5_TRACK_D_SYNTHESIS = {"path": ..., "sha256": ...}`.
- **Required unit tests (`tests/test_phase5_d5_synthesize.py`):**
  1. Missing/tampered `D4` / `D3` / `D2` / `E3` / `B3` receipt rejection;
  2. Mismatched `P5_D4_CHECKPOINT` vs. child `confirm_scores` / `external_scores` detection;
  3. Exact numerical reconciliation across `E1-A`, `H1`, `H2`, and `E1-B` explicit exclusion flag;
  4. Fresh-subprocess `verify-release` readback parity (`returncode == 0`).

## 5. Notebook handoff

Run `run_p5_d5_synthesize.ipynb` once with Colab CPU and Python 3.12. Cell 3 already contains the integrated D4 checkpoint, Track B plan, C1 checkpoint and D2 ordering receipts. Setup verifies the pinned `phase5-d5-2b6d3aac9f0a.zip` worker in the mounted `phase1` root. The last cell publishes the final receipt after the subprocess checks the candidate release.

The replay recomputes decisions from saved point estimates, adjusted bounds, support and per-model score records. This stage follows the score-only plan. Bootstrap quantiles and model outputs come from the previously published scoring workers. In the claim register, the external drop check is a reporting criterion, and the H2 companion retains its descriptive status even when every gate clears. Geometry is reported as alignment evidence. Differences between C1 and D3 include cohort and recipe changes as well as hook depth.

Cell 4 verifies the archived C1 norm-recovery overlay and loads its checkpoint module before starting D5. C1 used that version to include the complete random-norm-match gate in its published decisions. A connected runtime can retry with the updated cell 4. The D4 worker identity and all checkpoint references are preserved.

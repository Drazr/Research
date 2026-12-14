# Phase 5 Stage A4 Execution Plan (Track A Synthesis & Go/Kill Gate)

Prepared 27 November 2026. Companion to [P5.md](../P5.md), [docs/phase5_stage2_plan.md](phase5_stage2_plan.md), [docs/phase5_stage3_a3_plan.md](phase5_stage3_a3_plan.md), and [src/phase5/a3_run.py](../src/phase5/a3_run.py).

Stage A4 runs **once on CPU** after Stage A2 (`P5_A2_ROUTING`) and all authorized Stage A3 follow-up lanes (`P5_A3_RESULT_*`) complete. It performs **zero new model scoring, zero feature-array reads, zero bootstrap recomputation, zero Phase 1–4 mutation, and keeps `CONFIRM` strictly closed**.

---

## 1. Entry Bindings & Completeness Policy

### 1.1 Explicit Inputs
- **`P5_TRACK_A_PLAN`** (`p5_track_a_plan`, `phase5.track_a.plan.v1`)
- **`P5_A2_ROUTING`** (`p5_a2_routing`, `phase5.a2.routing.v1`) + every referenced `P5_A2_RESULT_<WORKER>_<MODEL>` (`p5_a2_lane_result`, `phase5.a2.result.v1`), including Aya's `fit_only` `dir5_consistency_probe` receipt if present.
- **Completed Stage A3 lane receipts:** explicit list of `P5_A3_RESULT_<WORKER>_<MODEL>` (`p5_a3_lane_result`, `phase5.a3.result.v1`) published under `phase5/track_a/results/a3/<worker>/<model>/`.
- *(Optional Dir 1 A3 receipts, if a Dir 1 A3 module is triggered and added: `dir1_aya_calib`, `dir1_e44_risk`.)*

### 1.2 Authentication & Completeness Checks (Fail Closed)
1. **Lineage & source integrity:** Verify `P5_TRACK_A_PLAN`, `P5_A2_ROUTING`, and all A2 receipts against `a2_run.identity(...)` and `a3_common.load_a3_gate(...)` rules (`plan_ref`, `plan_sha256`, `dataset_fingerprint`, `protocol_fingerprint`, `confirm_excluded=True`, `source_sha256`).
2. **A3 trigger consistency:** Recompute `advancing(routing, worker)` from `P5_A2_ROUTING` for every A3 worker:
   - Reject any A3 receipt whose `worker` had **no** advancing trigger in `P5_A2_ROUTING` or whose `gate_branches` differ.
   - Reject duplicate `(worker, model)` entries.
   - Require every triggered Qwen/Gemma A3 `(worker, model)` to be present (`lane_status in {"evaluated", "blocked"}`).
   - **Aya Wave-2 handling:** Triggered Aya A3 lanes (`dir2_aya_e33`, `dir5_aya_consistency`, and any Aya Dir 1/4 lanes) must either supply an authenticated `P5_A3_RESULT_*` receipt OR—only when `--allow-pending-aya` is explicitly passed for an interim Qwen+Gemma decision—be recorded explicitly as `aya_status="pending_b2_3a"`. Strict finalization (`--allow-pending-aya=False`) requires every triggered Aya lane to have an explicit `"evaluated"` or `"blocked"` receipt.

---

## 2. Direction-Level Decision & Disposition Logic

For each of **Directions 1, 2, 4, and 5**, A4 aggregates the pre-computed point estimates, 95% CIs, `valid_draws`, `parity_checks`, and `support` directly from A2 and A3 receipts (no new statistical thresholds or post hoc re-scoring) and assigns one disposition:

| Disposition | Criteria |
|---|---|
| **`advance_standalone`** | Clears A2 primary gate(s) **and** A3 follow-up criteria across Qwen & Gemma (plus Aya when evaluated, or tagged `2_model_verified_aya_pending` under `--allow-pending-aya`), with no disqualifying control failure, supporting an independent ARR paper. |
| **`merge_into_track_b`** | Surviving findings directly explain or calibrate Track B (Dir 3) behavior—primarily **Dir 2** (`E02`/`E23` visual reliance, `E33` language-ID entanglement, `E32` LOLO/SVD asymmetry) feeding Stage B3/B6 routing interpretation, or **Dir 1** confidence normalization feeding `E35` Yes/No log-odds if not pursuing standalone calibration. |
| **`revise_scope`** | Genuine A2 effect is narrowed or qualified by A3/secondary controls (e.g., Dir 4 removal-only pass without add-back or `E22`/`pool_reg` failing to generalize; Dir 5 `E46` concordance excess without consistency-probe pass, or `dir5_consistency_probe` improving `B` while widening `B − W` in `E07`; Dir 2 `E37` proxy sensitivity showing effect tracks mention proxy). |
| **`park`** | Supported 95% CIs rule out practical thresholds across all branches of the direction in both Qwen and Gemma (`P5_A2_ROUTING` verdicts `"park"`). |
| **`inconclusive_or_blocked`** | Required A2/A3 intervals straddle thresholds (`"inconclusive"`) or required inputs are missing (e.g., `dir2_e37` proxy files absent → `"blocked"`). |

### 2.1 Per-Direction Synthesis Cards

1. **Dir 1 (Calibration & `E20` Correctness):**
   - Combines A2 `dir1_logit_norm_e20` (midpoint `caption_mean` `E11_diag + source_dev_c` vs. `logit_norm` and `target_dev_c`; secondary `(L/2, L) × (last, mean)` panels; pooled `E20` correctness AUROC) + any A3 `E44` / Aya calibration receipts.
   - Distinguishes **calibration verdict** from **`E20` correctness verdict** (an unestimable/parked `E20` does not kill a passing calibration branch).
2. **Dir 2 (Modality-Shortcut & `En → Indic` Asymmetry):**
   - Combines A2 `dir2_source_stratify` (`E02`/`E23` Indic vs. En), `dir2_e33_langid` (`U_lang` projection & overlap), and A3 `dir2_e32` (LOLO/SVD asymmetry closure), `dir2_e37` (EN/HI mention-proxy vs. presence), and `dir2_aya_e33`.
   - Emits explicit `track_b_handoff` metadata if `advance_standalone` or `merge_into_track_b` is assigned, linking source-language modality differences to Track B Stage B3/B6.
3. **Dir 4 (Nuisance Subspace & Geometry–Function Paradox):**
   - Combines A2 `dir4_nuisance_subspace` (removal recovery + add-back qualification + `E10` CKA/cosine) & `dir4_e13_imitation` (`E13` vs. Procrustes/Ridge) with A3 `dir4_e22` (category-anchor Procrustes vs. null) & `dir4_pool_reg` (pooling-invariance regularizer 4-cell table).
   - Keeps **removal-only recovery** strictly separated from **full subspace causal mechanism** (requires both removal + add-back pass) and **`E13`/`E22` alignment paradox**.
4. **Dir 5 (Decision Turnover & Consistency Readouts):**
   - Combines A2 `dir5_e46_concordance` (`between − within` joint flip excess) & `dir5_consistency_probe` (`B` reduction + AUROC/acc noninferiority) with A3 `dir5_e07_turnover` (`W` & `B − W` on `E07` changed views) & `dir5_aya_consistency` (noting `W` unavailable for Aya).

---

## 3. Outputs, Independent Readback & Ownership

### 3.1 Published Release (`phase5/track_a/releases/<run_id>/`)
- **Kind & schema:** `kind="p5_track_a_synthesis"`, `schema="phase5.a4.synthesis.v1"`.
- **Files:**
  - `body.json`: `schema`, `plan_ref`, `routing_ref`, `a2_refs`, `a3_refs`, `allow_pending_aya`, `confirm_excluded: True`, `integrity_checks`, `a2_summary`, `a3_summary`, `direction_register` (each entry containing `direction`, `disposition`, `aya_status`, `supporting_contrasts`, `strongest_contrary_evidence`, `remaining_alternative`, `next_action`), `track_b_handoff` (exact surviving pointers & context for Track B Stage B3/B6), and `independent_readback` (`verified`, `subprocess_exit_code`, `verified_artifact_count`).
  - `track_a_review.md`: concise, paper-ready Markdown register summarizing A2 routing, A3 follow-ups across `qwen`/`gemma`/`aya`, parity/support checks, and final Go/Kill/Merge portfolio decisions.
- **Printed handoff token:** `P5_TRACK_A_SYNTHESIS = {"path": ..., "sha256": ...}`.

### 3.2 Fresh-Subprocess Independent Readback (`verify-release`)
Matching `src/phase2/synthesize.py` and `src/phase3/synthesize_cpu.py`, `src/phase5/a4_synthesize.py` exposes a `verify-release` CLI subcommand invoked in a fresh `subprocess.run(...)`:
1. Re-authenticates the published `p5_track_a_synthesis` `_COMPLETE.json`, `body.json`, and `track_a_review.md` SHA-256s on disk.
2. Re-authenticates `P5_TRACK_A_PLAN`, `P5_A2_ROUTING`, every referenced A2/A3 completion marker, and `confirm_excluded == True` without sharing in-memory state.
3. Confirms `exit_code == 0` before marking `independent_readback.verified = True`.

### 3.3 Implementation Ownership & Tests
- **Files:** `src/phase5/a4_synthesize.py`, `scripts/phase5/synthesize_p5_a4.ipynb`, `tests/test_phase5_a4.py`.
- **Required fixture tests (`tests/test_phase5_a4.py`):**
  1. Missing/duplicate A2 lane rejection and tampered `P5_A2_ROUTING` rejection.
  2. Un-triggered A3 receipt rejection and missing triggered A3 receipt rejection.
  3. `--allow-pending-aya=True` vs. strict 3-model rejection when Aya Wave-2 A3 is absent.
  4. All 5 disposition branches (`advance_standalone`, `merge_into_track_b`, `revise_scope`, `park`, `inconclusive_or_blocked`).
  5. `CONFIRM` exclusion guard and fresh-subprocess `verify-release` readback parity.

# Phase 5 Stage D3 Execution Plan (D2-Localized Causal Activation Rescue)

Prepared 2 December 2026. Companion to [P5.md §Track D](../P5.md#track-d--end-to-end-causal-rescue-localization--confirmation-pipeline), [docs/phase5_stage5_d1_plan.md](phase5_stage5_d1_plan.md), [docs/phase5_stage5_d2_plan.md](phase5_stage5_d2_plan.md), [src/phase5/d2_checkpoint.py](../src/phase5/d2_checkpoint.py), [src/phase5/b4_rescue_gpu.py](../src/phase5/b4_rescue_gpu.py), and [src/phase5/b4_score.py](../src/phase5/b4_score.py).

**Active schedule:** Follow §5 for the final-layer sweep. §§1–4 retain the original multi-depth sweep for provenance.

> **Scope change locked 1–2 December 2026:** Modality reordering (`D2-B`, `Caption+Cue → Image`) is **dropped completely across D2, D3, and D4 (`CONFIRM`)** after `aya` and `gemma` returned `unsupported_by_template`. Stage D3 operates exclusively on canonical **`image_first`** prompts (`prompts.prompt`) across all three models (`qwen`, `gemma`, `aya`), using the depth(s) pinned by `P5_D2_CHECKPOINT` while keeping `CONFIRM` (`720` images) strictly closed (`confirm_excluded = True`) and zero `SCREEN` data in any direction fit or hyperparameter choice.

---

## 1. Upstream Bindings & Parallel Execution Graph

### 1.1 Explicit Upstream Inputs
- **`P5_TRACK_B_PLAN`** (`p5_track_b_plan`, `phase5.track_b.plan.v1`)
- **`P5_D1_AUDIT`** (`p5_d1_audit`, `phase5.d1.audit.v1`)
- **`P5_D2_CHECKPOINT`** (`p5_d2_checkpoint`, `phase5.d2.checkpoint.v1`, produced with `--skip-order`): supplies `models[model]` (`target_depth`, `candidate_depths`, `canonical_image_first=True`, `test_ordering_plus_activation=False`, `d1_spec`, `fit_features_release`).
- **`P5_D2_LOCALIZE_RELEASE_{QWEN,GEMMA,AYA}`** (`components["fit"]` `d{depth}_pre_answer` vectors across `L/4, L/2, 3L/4, L` — zero `SCREEN` vectors touched in fitting).
- **`P5_B2_RELEASE_E35_{QWEN,GEMMA,AYA}`**, **`P5_B2_RELEASE_E38_{QWEN,GEMMA,AYA}`**, **`P5_B3_E38_{QWEN,GEMMA,AYA}`** (canonical `SCREEN` baselines and `B2` smoke lineage).

### 1.2 Parallel Execution Graph (3 CPU Spec → 3 L4 GPU Rescue → 3 CPU Score → 1 Checkpoint)

```text
P5_D2_CHECKPOINT + P5_D2_LOCALIZE_RELEASE_<M>["fit"]
   │
   ▼
Wave 0 [3 parallel CPUs, ~1 min]: d3_rescue_spec (qwen, gemma, aya)
   │  └── Fits FIT-only (v_cat, v_cat_orth, b_raw, sigma_dir, mu_no_cue, u_cue, r_ctrl)
   │      at every depth in candidate_depths -> P5_D3_RESCUE_SPEC_<MODEL>
   ▼
Wave 1 [3 parallel L4s, ~60–90 min/L4]: d3_rescue_gpu (qwen, gemma, aya)
   │  ├── 3A: FIT Hook Smoke (alpha=0 exact parity + nonzero perturbations at candidate layers)
   │  ├── 3B: DEV-S Selection (zero SCREEN contact) -> locks single (recipe*, params*)
   │  └── 3C: SCREEN Evaluation (full contradictory <=20,160 + random <=2,688 + no_cue <=2,688)
   │        -> P5_D3_RESCUE_RELEASE_<MODEL>
   ▼
Wave 2 [3 parallel CPUs → 1 CPU]: d3_score (qwen, gemma, aya) -> d3_checkpoint -> P5_D3_CHECKPOINT
```

---

## 2. Worker Specifications & Disjoint File Ownership

### 2.1 Wave 0 — `d3_rescue_spec` (`--model qwen|gemma|aya`, 3 parallel CPU runs, 0 GPU)
- **Owned files:** `src/phase5/d3_rescue_spec.py`, `scripts/phase5/run_p5_d3_rescue_spec.ipynb`, `tests/test_phase5_d3_rescue_spec.py`.
- **Why needed:** `D1-B` (`d1_rescue_spec`) computed directions **only** at decoder midpoint (`L/2`), whereas `P5_D2_CHECKPOINT` can select `target_depth` / `candidate_depths` at `3L/4`, `L/2`, or both (`qwen [9, 18, 27, 36]`, `gemma [9, 17, 26, 34]`, `aya [8, 16, 24, 32]`).
- **Computations (zero GPU, reuses `d1_rescue_spec.fit_spec` per depth):**
  - Reads `P5_D2_CHECKPOINT["models"][model]["candidate_depths"]` (`check(bool(candidate_depths))`; fails closed if localization found insufficient truth accessibility).
  - Loads **only** `P5_D2_LOCALIZE_RELEASE_<MODEL>` `components["fit"]` `d{depth}_pre_answer` vectors (`<= 8,064` `FIT` views per depth; rejects any `SCREEN` row).
  - Fits at **each** depth $d \in \text{candidate\_depths}$ using the exact `d1_rescue_spec` recipe:
    - `v_cat(d)` (normalized `FIT` `cue_invariant` direction), `b_raw(d)`, `sigma_dir(d)` (for label-free $z_{c,d}(h) = (h^\top \hat{v}_{c,d} + b_{\text{raw},c,d}) / \sigma_{\text{dir},c,d}$);
    - `mu_no_cue(d)` and top-4 orthonormal `FIT` conflict SVD basis `u_cue(d)`, plus `v_cat_orth(d)`;
    - Orthogonalized deterministic random control basis `r_ctrl(d)` (seeded by `sha256(f"P5-D3-ctrl-v1|{model}|{depth}|{cat}")`, orthogonal to `span(v_cat(d), u_cue(d))`).
  - Whenever `midpoint` (`depths[1]`) is in `candidate_depths`, asserts `<= 1e-12` (or exact `repeat_tol`) parity with `P5_D1_RESCUE_SPEC_<MODEL>` and `FIT` 5-fold CV match with `P5_D2_LOCALIZE_SCORE_<MODEL>`.
- **Output:** `phase5/track_d/plans/d3_rescue/<model>/<run_id>/` (`kind="p5_d3_rescue_spec"`, `schema="phase5.d3.rescue_spec.v1"` + per-depth `.npy` arrays `d{depth}_v_cat`, `d{depth}_v_cat_orth`, `d{depth}_b_raw`, `d{depth}_sigma_dir`, `d{depth}_mu_no_cue`, `d{depth}_u_cue`, `d{depth}_r_ctrl`), printed `P5_D3_RESCUE_SPEC_<MODEL>`.

### 2.2 Wave 1 — `d3_rescue_gpu` (`--model qwen|gemma|aya`, 3 parallel L4 GPU runs)
- **Owned files:** `src/phase5/d3_shared.py`, `src/phase5/d3_rescue_gpu.py`, `scripts/phase5/run_p5_d3_rescue_gpu.ipynb`, `tests/test_phase5_d3_rescue_gpu.py`.
- **Shared Adapter (`src/phase5/b2_adapter.py`):** Uses the already-verified `P5Adapter.behavior(..., intervention={depth: transform})` prefill-only token-slice hook (multi-layer capable; zero changes needed if `b2_adapter.py` already passes D2 checks).
- **Hook Mathematics (`perturbation` per hooked layer $d$ in `recipe["layers"]`):**
  - Given `h` (`hidden[0, prepared.last]` cast to float64):
    - If `rank ∈ {1, 4}`: project out `u_cue(d)[:, :rank]` relative to `mu_no_cue(d)` and orthogonalize `axis = normalize((I - U U^T) v_cat(d))`; else `axis = v_cat(d)`.
    - If `alpha > 0`: compute `delta += (alpha / len(layers)) * ((h + delta) @ axis + b_raw(d)) * axis` (note: `(h @ axis + b_raw)` equals `z * sigma_dir`, completely label-free).
    - Cast back to `h.dtype` (`bfloat16`); for matched-norm random control (`random=True`), solve scalar multiplier on the orthogonalized `r_ctrl(d)` column using `b4_rescue_gpu.extend_random_match` (`NORM_RTOL = 0.05` bracket solver per hooked layer, marking rare unmatchable rows `unavailable_bf16_norm` cleanly outside the random arm).
- **Step 3A · Mandatory `FIT` Smoke Gate (`P5_D3_SMOKE_<MODEL>`):**
  - Verifies on `fit_smoke_seed_rows` (`en, hi, bn, te`, `no_cue`, `contradictory`) + `longest_fit_sequence` + `max_fit_visual_tokens`:
    1. `alpha=0, beta=0` matches unhooked `behavior()` (`atol=0, rtol=0`) and matches `B2` `FIT` smoke logits;
    2. Non-zero perturbations at **every** depth in `candidate_depths` (plus multi-layer `[L/2, ...]` if `len(candidate_depths) >= 2`) yield finite logits, unchanged `processed_ids_sha256`, and positive `delta_l2_norm`.
  - Publishes `phase5/track_d/plans/d3_smoke/<model>/<run_id>/` (`kind="p5_d3_smoke"`, `schema="phase5.d3.smoke.v1"`). Blocks `DEV-S`/`SCREEN` on any failure.
- **Step 3B · `DEV-S` Sweep & Single-Recipe Lock (Zero `SCREEN` Contact):**
  - Uses deterministic `DEV-S` balanced cohort (`balanced_cells(targets, ids["DEV-S"], indices, "P5-D3-DEVS-v1")`, `<= 2,688` cells × `{no_cue, contradictory}`).
  - Candidate grid across `candidate_depths`:
    - `baseline` (`alpha=0, rank=0`)
    - For each depth `d` in `candidate_depths` (`[target_depth]` first, then any secondary localized depth):
      - `cue_ablate_r1(d)`, `cue_ablate_r4(d)` (`alpha=0, rank ∈ {1, 4}`)
      - `truth_steer(d, alpha)` (`rank=0, alpha ∈ {1.0, 2.0, 4.0, 8.0}`)
      - `combined(d, alpha)` (`rank=4, alpha ∈ {1.0, 2.0, 4.0, 8.0}`)
    - If `len(candidate_depths) >= 2` (e.g., `[3L/4, L/2]`), also includes balanced **multi-layer** candidates `multi_truth_steer(layers=sorted(candidate_depths), alpha ∈ {2.0, 4.0, 8.0})` and `multi_combined(layers=sorted(candidate_depths), alpha ∈ {2.0, 4.0, 8.0})`.
  - **Predeclared Lock Rule:** Select the single `(recipe*, params*)` maximizing macro `DEV-S` `contradictory` constrained-logit AUROC gain over `baseline` among candidates with `DEV-S` `no_cue` AUROC `>= baseline - 0.01` and `no_cue` `format >= 0.90 × baseline` (ties prefer baseline, then single-layer, then lower rank / smaller `alpha`).
  - **Early `no_go_dev_s` Save:** If `winner["name"] == "baseline"` (or best gain `<= 0`), skips bulk `SCREEN` rescue forwards and records explicit `status="no_go_dev_s"` (plus a compact `SCREEN` diagnostic probe on `<= 4` `DEV-S` distributed blocks if helpful to document downstream circuit lock).
- **Step 3C · Locked `SCREEN` Evaluation (`<= 25,536` forwards/model, `step = 256` resumable chunks):**
  - Evaluates ONLY `(recipe*, params*)` on canonical `image_first` `SCREEN` prompts:
    1. `rescue` (`<= 20,160` cells): **full `SCREEN` `contradictory`**;
    2. `random` (`<= 2,688` cells): `e38.screen_visual_fallback` `contradictory` + matched-norm `r_ctrl` at identical `layers`;
    3. `neutral` (`<= 2,688` cells): `e38.screen_visual_fallback` `no_cue` + `(recipe*, params*)`.
  - Publishes chunks under `phase5/track_d/outputs/d3_rescue/<model>/` and release `phase5/track_d/plans/d3_release/<model>/<run_id>/` (`kind="p5_d3_release"`, `schema="phase5.d3.release.v1"`), printed `P5_D3_RESCUE_RELEASE_<MODEL>`.

### 2.3 Wave 2 — `d3_score` (`--model qwen|gemma|aya`, 3 parallel CPUs) & `d3_checkpoint` (1 CPU)
- **Owned files:** `src/phase5/d3_score.py`, `src/phase5/d3_checkpoint.py`, `scripts/phase5/run_p5_d3_score.ipynb`, `scripts/phase5/run_p5_d3_checkpoint.ipynb`, `tests/test_phase5_d3_score.py`.
- **`d3_score`:**
  - Reuses the `b4_score` paired alignment & `(2000, 360)` bootstrap framework against `P5_B2_RELEASE_E35_<M>`, `P5_B2_RELEASE_E38_<M>`, and `P5_B3_E38_<M>`, generalized cleanly to multi-layer `diagnostics` (`len(realized) == len(expected) == len(layers)`, verifying `delta_l2_norm` match per hooked layer!).
  - Computes per language (`en, hi, bn, te`, plus `Indic − En`):
    - `rescue` (`full` `SCREEN` `contradictory`): `ΔAUROC`, `ΔNLL`, `Δaccuracy`, `Δpositive_recall`, `Δformat_compliance`;
    - `cue_flip_reduction`: `overall`, `positive`, and `negative` conditional flip reduction vs. baseline;
    - `specificity` (`e38.screen_visual_fallback`): `rescue − matched_norm_random_ctrl`;
    - `neutral_safety` (`e38.screen_visual_fallback`): `no_cue + intervention − no_cue baseline`.
  - Publishes `phase5/track_d/results/d3_rescue/<model>/<run_id>/` (`kind="p5_d3_score"`, `schema="phase5.d3.score.v1"`), printed `P5_D3_SCORE_<MODEL>`.
- **`d3_checkpoint` (1 CPU coordinator):**
  - Authenticates `P5_D1_AUDIT`, `P5_D2_CHECKPOINT`, and `P5_D3_SCORE_{QWEN,GEMMA,AYA}`.
  - Assigns per-model Track D rescue verdicts:
    - `causal_rescue_pass`: all 4 languages satisfy `rescue["auroc"]["lower"] > 0`, `rescue["positive_recall"]["lower"] > 0`, `specificity["auroc"]["lower"] > 0`, `random_unmatched == 0`, and `neutral_safety["auroc"]["lower"] >= -0.01`;
    - `partial_rescue`: `rescue` + `specificity` pass in a subset of languages or with `neutral_safety` met on `DEV-S` only;
    - `no_go_or_downstream_locked`: `no_go_dev_s` or fails causal specificity (`<= random_ctrl`).
  - Publishes `P5_D3_CHECKPOINT` (`phase5/track_d/plans/d3_checkpoint/<run_id>/`, `kind="p5_d3_checkpoint"`, `schema="phase5.d3.checkpoint.v1"` + `d3_review.md`), locking exact **Stage D4** arms (`D4-A` external replication + `D4-B` `CONFIRM` `720`-image lock on canonical `image_first` `E38` asymmetry + surviving D3 rescue arms, with modality ordering excluded).

---

## 3. Implementation Order & Test Checklist

1. **Wave 0 (`d3_rescue_spec`, CPU):** Implement `d3_rescue_spec.py` + notebook + `tests/test_phase5_d3_rescue_spec.py` (test multi-depth `FIT` loading, `<= 1e-12` midpoint parity with `P5_D1_RESCUE_SPEC`, `R_ctrl` orthogonality across depths, and `SCREEN` rejection).
2. **Wave 1 (`d3_shared.py`, `d3_rescue_gpu.py`, L4 GPU):** Reuse `b2_adapter.py` hooks + `b4_rescue_gpu` BF16 bracket logic; test multi-layer perturbation, `alpha=0` identity, `DEV-S` tie-breaking/guardrails, and deterministic chunk resume in `tests/test_phase5_d3_rescue_gpu.py`.
3. **Wave 2 (`d3_score.py`, `d3_checkpoint.py`, CPU):** Generalize norm-match checks over `len(layers)`, compute `P5_D3_SCORE_*` and `P5_D3_CHECKPOINT`, and test all three verdict branches (`causal_rescue_pass`, `partial_rescue`, `no_go_or_downstream_locked`) in `tests/test_phase5_d3_score.py`.

## 4. Completed D2 handoff

| Receipt | Path | SHA-256 |
|---|---|---|
| `P5_D2_CHECKPOINT` | `phase5/track_d/plans/d2_checkpoint/20261202T030913Z-1f0aa725b47e4ba8b4935d1484af01fd/_COMPLETE.json` | `2701854d9817f8b555ce283db80ad03722c74fed1f98433f29b76c13ef89a5f5` |

Use the locked depth sets of Qwen `[36, 27, 18]`, Gemma `[34, 26, 17]`, and Aya `[32, 24, 16, 8]`. Each model can begin its FIT smoke as soon as its CPU rescue spec is ready. CPU scoring can start as soon as that model's GPU release prints. Run the coordinator after all three CPU scores.

The GPU schedule has 37 DEV-S recipes each for Qwen and Gemma and 47 for Aya. With the maximum 5,376 jobs per recipe, the DEV-S bounds are 198,912, 198,912, and 252,672 forwards respectively, plus at most 25,536 SCREEN forwards per model when the lock advances. The earlier 60–90 minute estimate is superseded. Use the first completed DEV-S chunk to estimate runtime. Saved chunks and the DEV-S lock are reused under the same model and configuration.

Per-layer random targets use the realized norms from the corresponding treated pass. In a multi-layer random pass, earlier random hooks can change later hidden states, so the treated norms must come from the saved rescue rows. Partial rescue remains descriptive pending a separate D4 lock. This coordinator records eligibility for D4 planning and keeps CONFIRM closed.

## 5. Replan after C1 + D2 verdict (3 December 2026)

- **Scope trim to `target_depth = L` only:** Because `C1` already evaluated `L/2` (showing downstream blocks overwrite `L/2` edits in Qwen and Gemma) and `D2-A` proved visual truth peaks at the final decoder block **`L`** (**Qwen `36`: `0.949`**, **Gemma `34`: `0.945`**, **Aya `32`: `0.907`**) with zero downstream blocks remaining before `final_norm + lm_head`, restrict D3's `DEV-S` recipe sweep to **`layers = [target_depth]` (`[L]`) only**.
- **Updated compute budget:** **11 `DEV-S` recipes/model** (`baseline`, `cue_ablate_r{1,4}`, `truth_steer(1,2,4,8)`, `combined(1,2,4,8)` at `L`) = **`<= 59,136` `DEV-S` forwards/model** (down from `198,912–252,672`, a ~4× reduction) + **`<= 25,536` `SCREEN` forwards/model** when locked.
- **Unchanged specs:** `d3_rescue_spec` still authenticates and saves all `D2` `candidate_depths` on CPU (~1 min) so `3L/4` remains available if needed later without rerunning CPU spec. Update `d3_shared.recipes` (or pass `[target_depth]` to `recipes`) before launching `run_p5_d3_rescue_gpu.ipynb`.
- **Implemented handoff:** The GPU, scorer, and coordinator require `sweep_scope = "final_layer_v1"`. Use the existing FIT specs and begin with a fresh FIT smoke at the final layer. The earlier sweep has a separate run identity. Resumes within the final-layer run verify and reuse its completed chunks. All three updated notebooks pin `phase5-d3-final-layer-f0a70e6d50d6.zip` in the `phase1` Drive root.

## 6. D3 scoring handoff

| Receipt | Path | SHA-256 |
|---|---|---|
| `P5_D3_RESCUE_RELEASE_AYA` | `phase5/track_d/plans/d3_release/aya/c2247d992dbdeb463be5e6dbf29d29a6db5cbd19d2a7461bc047b9385bb47221/20261205T034006Z-a58dafda73284c07b862c745cf46449a/_COMPLETE.json` | `003229a89836535e379c96a0c697970214a4eb5c06a6b82cd65825affd9b593c` |
| `P5_D3_SCORE_QWEN` | `phase5/track_d/results/d3_rescue/qwen/20261204T210329Z-4194985d5d0a4b41a41c1595143934ff/_COMPLETE.json` | `343abc5e4f367aa927dba77e3eb0c74a1a08b1f334b7cae7249828ffeb067f10` |
| `P5_D3_SCORE_GEMMA` | `phase5/track_d/results/d3_rescue/gemma/20261204T211127Z-f2d3e5eeba9645daa15e4147d9150340/_COMPLETE.json` | `4e433e7e2d394825ec5f288250eb564ba96d0aceeddaf9c12c91a94541b69753` |
| `P5_D3_SCORE_AYA` | `phase5/track_d/results/d3_rescue/aya/20261205T040437Z-3fa0471f51d24909982b54230e974a10/_COMPLETE.json` | `4e578e5a5ec5d00e68948bb47bff07a76d6838e7d7caa12a33d56f008e0b6086` |
